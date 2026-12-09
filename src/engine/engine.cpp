// src/engine/engine.cpp
#include <keel/array.h>
#include <keel/number.h>
#include <keel/algo.h>
#include <keel/exception.h>
#include <keel/core.h>
#include <keel/env.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/math.h>
#include <keel/time.h>
#include <keel/allocators.h>
#include <numkit/core/engine.hpp>
#include <numkit/value/error.hpp>
#include "compiler/compiler.hpp"
#include "vm/vm.hpp"
#include <numkit/core/plugin_loader.hpp>
#include <numkit/sys/env.hpp>
#include <numkit/sys/ops.hpp>
#include "engine/engine_internal.hpp"

namespace numkit {

// ============================================================
// Construction
// ============================================================
// No explicit allocator → recycle large transient buffers through a
// process-wide cache (see <keel/allocators.h>). Embedders that supply
// their own allocator are used as-is and never wrapped.
Engine::QuotaOwner::~QuotaOwner() noexcept
{
    if (ptr) {
        ptr->release_owner();
        ptr = nullptr;
    }
}

Engine::Engine() : Engine(keel::default_caching_allocator()) {}

Engine::Engine(keel::Allocator *mr)
    : quotaOwner_{keel::QuotaAllocator::create(mr ? mr : keel::default_caching_allocator())}
    , mr_(quotaOwner_.ptr->allocator())
    , funcReg_(keel::make_unique<FunctionRegistryState>())
    , classReg_(keel::make_unique<ClassRegistryState>())
    , mFileReg_(keel::make_unique<MFileResolverState>())
    , session_(keel::make_unique<SessionState>())
{
    numkit::installOomHandler();
    globalsEnv_ = keel::make_arc<Environment>();
    constantsEnv_ = keel::make_unique<Environment>(nullptr, globalsEnv_.get());
    workspaceEnv_ = keel::make_unique<Environment>(constantsEnv_.get(), globalsEnv_.get());
    compiler_ = keel::make_unique<Compiler>(*this);
    vm_ = keel::make_unique<VM>(*this);
    vm_->setCompiledFuncs(&compiler_->compiledFuncs(),
                          &compiler_->scriptLocalCompiledFuncs());
    pluginLoader_ = keel::make_unique<PluginLoader>(*this);

    reinstallConstants();
    registerVirtualFS(keel::make_unique<NativeFS>());

    // Pre-populate L0 elementwise operators; linalg::install adds matrix operators and GEMM fast paths.
    registerBinaryOpFn("+", &sys::plus);
    registerBinaryOpFn("-", &sys::minus);
    registerBinaryOpFn(".*", &sys::times);
    registerBinaryOpFn("./", &sys::rdivide);
    registerBinaryOpFn(".\\", &sys::ldivide);
    registerBinaryOpFn(".^", &sys::elementPower);
    registerBinaryOpFn("==", &sys::eq);
    registerBinaryOpFn("~=", &sys::ne);
    registerBinaryOpFn("<", &sys::lt);
    registerBinaryOpFn(">", &sys::gt);
    registerBinaryOpFn("<=", &sys::le);
    registerBinaryOpFn(">=", &sys::ge);
    registerBinaryOpFn("&", &sys::logical_and);
    registerBinaryOpFn("|", &sys::logical_or);
    registerUnaryOpFn("-", &sys::uminus);
    registerUnaryOpFn("+", &sys::uplus);
    registerUnaryOpFn("~", &sys::logical_not);
    registerUnaryOpFn("'", &sys::ctranspose);
    registerUnaryOpFn(".'", &sys::transposeNC);

    // Element-wise fusion default: on unless NUMKIT_FUSE=0 (kill switch). No
    // effect until the standard library registers rules (see fusionEnabled()).
    if (auto fe = keel::env_get("NUMKIT_FUSE"))
        session_->fusionEnabled = (fe->as_ref() != "0");

    keel::String nm = numkit::envGet("NUMKIT_MODE");
    if (nm.empty())
        nm = numkit::envGet("NUMKIT_NAMESPACE_MODE");
    if (nm.as_ref() == "isolated" || nm.as_ref() == "namespaced" || nm.as_ref() == "strict")
        funcReg_->namespaceMode = NamespaceMode::Isolated;
    // No library installs here — a bare Engine has the language runtime,
    // constants and primitive arithmetic, but no named functions. Call
    // numkit::installStandardLibrary(engine) to load the full set.
}

Engine::~Engine()
{
    // Flush any files the user left open — best-effort, swallow any
    // backend errors because we're already tearing down.
    closeAllFiles();
    // Clear workspace and persistent containers first, then deterministically
    // finalize & break all remaining handle cycles while VM/TW/classDefs are
    // still alive so user `delete(obj)` destructors can execute cleanly.
    if (workspaceEnv_)
        workspaceEnv_->clearAll();
    if (funcReg_)
        clearAllPersistent();
    teardownAllHandleStates_();

    vm_.reset();
    compiler_.reset();
    debugController_.reset();
    debugObserver_.reset();
    workspaceEnv_.reset();
    constantsEnv_.reset();
    globalsEnv_.reset();
    if (session_) {
        session_->userConstants.clear();
        session_->fusionRules.clear();
    }
    if (funcReg_) {
        funcReg_->scriptLocalUserFuncs.clear();
        funcReg_->savedScriptLocalUserFuncs.clear();
        funcReg_->userFuncs.clear();
        funcReg_->callbackBuiltins.clear();
        funcReg_->externalFuncs.clear();
        funcReg_->shortNameIndex.clear();
    }
    if (classReg_) {
        classReg_->classDefAst.clear();
        classReg_->classDefs.clear();
        classReg_->classes.clear();
    }
    binaryOps_.clear();
    unaryOps_.clear();
    session_.reset();
    mFileReg_.reset();
    classReg_.reset();
    funcReg_.reset();
    pluginLoader_.reset();
    attachments_.clear();
}

namespace {

keel::Array<Engine::StandardLibraryHook> &standardLibraryHooks()
{
    static keel::Array<Engine::StandardLibraryHook> hooks;
    return hooks;
}

} // namespace

void Engine::registerStandardLibraryHook(StandardLibraryHook hook)
{
    if (!hook) return;
    auto &hooks = standardLibraryHooks();
    for (auto existing : hooks)
        if (existing == hook) return;
    hooks.push_back(hook);
}

void Engine::runStandardLibraryHooks(Engine &engine)
{
    for (auto hook : standardLibraryHooks())
        hook(engine);
}

EngineAttachment *Engine::findAttachment(keel::StringRef key) noexcept
{
    if (auto *p = attachments_.get(key))
        return p->get();
    return nullptr;
}

const EngineAttachment *Engine::findAttachment(keel::StringRef key) const noexcept
{
    if (const auto *p = attachments_.get(key))
        return p->get();
    return nullptr;
}

EngineAttachment &Engine::setAttachment(keel::StringRef key, keel::UniquePtr<EngineAttachment> att)
{
    EngineAttachment *raw = att.get();
    attachments_.get_or_insert(keel::String::from(key)) = keel::move(att);
    return *raw;
}

void Engine::notifyAttachmentsClearAll()
{
    for (auto kv : attachments_) {
        if (kv.value) kv.value->onClearAll();
    }
}

bool Engine::queryAttachmentHasProperty(const Value &obj, keel::StringRef propName, bool &handledOut) const
{
    handledOut = false;
    for (auto kv : attachments_) {
        if (!kv.value) continue;
        bool h = false;
        bool res = kv.value->hasObjectProperty(obj, propName, h);
        if (h) {
            handledOut = true;
            return res;
        }
    }
    return false;
}

bool Engine::notifyAttachmentsDeleteObject(const Value &obj)
{
    for (auto kv : attachments_) {
        if (kv.value && kv.value->deleteObjectHandles(obj))
            return true;
    }
    return false;
}

void Engine::setNamespaceMode(NamespaceMode mode) noexcept
{
    funcReg_->namespaceMode = mode;
    bumpCallCacheEpoch();
}

NamespaceMode Engine::namespaceMode() const noexcept
{
    return funcReg_->namespaceMode;
}

const keel::Array<keel::String> &Engine::namespaces() const
{
    return funcReg_->namespaceOrder;
}

const keel::HashMap<keel::String, keel::SmallArray<keel::String, 2>> &Engine::shortNameIndex() const
{
    return funcReg_->shortNameIndex;
}

bool Engine::hasDirectExternalFunction(keel::StringRef name) const
{
    return funcReg_->externalFuncs.contains(name);
}

void Engine::putUserFunction(keel::String key, keel::Arc<UserFunction> uf)
{
    funcReg_->userFuncs.put(keel::move(key), keel::move(uf));
}

void Engine::putScriptLocalUserFunction(keel::String key, keel::Arc<UserFunction> uf)
{
    funcReg_->scriptLocalUserFuncs.put(keel::move(key), keel::move(uf));
}

bool Engine::inScriptScope() const
{
    return !funcReg_->savedScriptLocalUserFuncs.empty();
}

const keel::Arc<keel::HashMap<keel::String, Value>> &Engine::persistentBucketPtr(keel::StringRef funcName)
{
    if (auto *existing = funcReg_->persistentStore.get(funcName)) {
        if (!*existing)
            *existing = keel::make_arc<keel::HashMap<keel::String, Value>>();
        return *existing;
    }
    auto res = funcReg_->persistentStore.try_insert(
        keel::String::from(funcName),
        keel::make_arc<keel::HashMap<keel::String, Value>>());
    return *res.value;
}

keel::HashMap<keel::String, Value> &Engine::persistentBucket(keel::StringRef funcName)
{
    return *persistentBucketPtr(funcName);
}

void Engine::clearAllPersistent()
{
    for (auto [k, b] : funcReg_->persistentStore)
        if (b)
            b->clear();
}

const keel::Array<CallStackFrame> &Engine::lastErrorStack() const
{
    return session_->lastErrorStack;
}

void Engine::setLastErrorStack(keel::Array<CallStackFrame> stack)
{
    session_->lastErrorStack = keel::move(stack);
}

keel::Array<CallStackFrame> Engine::takeLastErrorStack()
{
    return keel::exchange(session_->lastErrorStack, {});
}

void Engine::clearLastErrorStack()
{
    session_->lastErrorStack.clear();
}

void Engine::resetLastError()
{
    session_->lastErrorStruct = Value();
}

void Engine::addFusionRule(FusionRule rule)
{
    session_->fusionRules.push_back(keel::move(rule));
}

const keel::Array<FusionRule> &Engine::fusionRules() const
{
    return session_->fusionRules;
}

void Engine::setFusion(bool on)
{
    session_->fusionEnabled = on;
}

bool Engine::fusionEnabled() const
{
    return session_->fusionEnabled && !session_->fusionRules.empty();
}

void Engine::noteFusionHit()
{
    ++session_->fusionHits;
}

keel::usize Engine::fusionHits() const
{
    return session_->fusionHits;
}

void Engine::resetFusionHits()
{
    session_->fusionHits = 0;
}

void Engine::setTicTimer(TimePoint tp)
{
    session_->ticBase = tp;
    session_->ticCalled = true;
}

TimePoint Engine::ticTimer() const
{
    return session_->ticBase;
}

bool Engine::ticWasCalled() const
{
    return session_->ticCalled;
}

void Engine::setMaxMemoryBytes(keel::usize maxBytes) noexcept
{
    if (quotaOwner_.ptr)
        quotaOwner_.ptr->set_max_bytes(maxBytes);
}

keel::usize Engine::maxMemoryBytes() const noexcept
{
    return quotaOwner_.ptr ? quotaOwner_.ptr->max_bytes() : 0;
}

keel::usize Engine::memoryUsageBytes() const noexcept
{
    return quotaOwner_.ptr ? quotaOwner_.ptr->used_bytes() : 0;
}

bool Engine::pauseEnabled() const noexcept
{
    return session_ ? session_->pauseEnabled : true;
}

void Engine::setPauseEnabled(bool on) noexcept
{
    if (session_)
        session_->pauseEnabled = on;
}

bool Engine::isCancelRequested() const noexcept
{
    if (cancelRequested_.load(keel::MemoryOrder::Acquire))
        return true;
    if (deadlineNs_ != 0 && ((++timeoutCheckTick_ & 63u) == 0u))
        return keel::monotonic_ns() >= deadlineNs_;
    return false;
}

void Engine::checkCancelled() const
{
    if (cancelRequested_.load(keel::MemoryOrder::Acquire)) [[unlikely]]
        throw Error("Execution interrupted", 0, 0, "", "", "numkit:interrupted");
    if (deadlineNs_ != 0 && ((++timeoutCheckTick_ & 63u) == 0u)) [[unlikely]] {
        if (keel::monotonic_ns() >= deadlineNs_) {
            throw Error("Execution timed out.", 0, 0, "", "",
                        "numkit:ExecutionTimeout", keel::ErrorCode::TimedOut);
        }
    }
}

void Engine::checkCancelledNow() const
{
    if (cancelRequested_.load(keel::MemoryOrder::Acquire)) [[unlikely]]
        throw Error("Execution interrupted", 0, 0, "", "", "numkit:interrupted");
    if (deadlineNs_ != 0 && keel::monotonic_ns() >= deadlineNs_) [[unlikely]] {
        throw Error("Execution timed out.", 0, 0, "", "",
                    "numkit:ExecutionTimeout", keel::ErrorCode::TimedOut);
    }
}

void Engine::setLastWarn(keel::StringRef msg, keel::StringRef id)
{
    session_->lastWarnMsg.assign(msg);
    session_->lastWarnId.assign(id);
}

const keel::String &Engine::lastWarnMsg() const noexcept
{
    return session_->lastWarnMsg;
}

const keel::String &Engine::lastWarnId() const noexcept
{
    return session_->lastWarnId;
}

void Engine::setEnvVar(keel::StringRef name, keel::StringRef val)
{
    session_->envOverlay.put(keel::String::from(name), keel::String::from(val));
}

void Engine::markClearAll()
{
    session_->clearAllCalled = true;
}

void Engine::resetClearAllFlag()
{
    session_->clearAllCalled = false;
}

const keel::Array<keel::String> &Engine::path() const
{
    return mFileReg_->mPath;
}

void Engine::pushPropAccessor(keel::StringRef accessorName)
{
    classReg_->activePropAccessors.push_back(keel::String::from(accessorName));
}

void Engine::popPropAccessor()
{
    if (!classReg_->activePropAccessors.empty())
        classReg_->activePropAccessors.pop_back();
}

void Engine::setCwd(keel::StringRef p)
{
    const bool changed = (fsCtx_.cwd() != p);
    fsCtx_.setCwd(p);
    if (changed) {
        rehashMFiles();
    } else {
        mFileReg_->mFileMissCache.clear();
        bumpCallCacheEpoch();
    }
}

bool Engine::closeFile(keel::i32 fid)
{
    mFileReg_->mFileMissCache.clear();
    bumpCallCacheEpoch();
    return fsCtx_.closeFile(fid);
}

void Engine::closeAllFiles()
{
    if (mFileReg_)
        mFileReg_->mFileMissCache.clear();
    bumpCallCacheEpoch();
    fsCtx_.closeAllFiles();
}

void Engine::reinstallConstants()
{
    constantsEnv_->set("pi", Value::scalar(keel::kPi, mr_));
    // `nan` / `NaN` / `inf` / `Inf` are built-in functions in the reference
    // engine, not constants. Bare `nan` calls nan() → scalar NaN; `nan(M, N)`
    // calls nan(M, N) → MxN matrix of NaN; `nan(M, N, 'single')` returns
    // single-precision. Registration lives in the builtin library (`nan` /
    // `inf`). Same pattern as true/false (BUGS.md #30).
    // `true` and `false` are built-in functions in the reference engine, not
    // constants. Bare `true` calls true() → scalar logical 1; `true(M, N)`
    // calls true(M, N) → MxN logical array. Registration lives in the
    // builtin library (`true` / `false`). See BUGS.md #30.
    constantsEnv_->set("i", Value::complexScalar(0.0, 1.0, mr_));
    constantsEnv_->set("j", Value::complexScalar(0.0, 1.0, mr_));

    // Re-install host-registered constants so they survive `clear all`.
    for (auto [name, val] : session_->userConstants)
        constantsEnv_->set(name, val);
}

void Engine::registerConstant(keel::StringRef name, Value val)
{
    session_->userConstants.put(keel::String::from(name), val);
    constantsEnv_->set(name, keel::move(val));
}

bool Engine::isReservedName(keel::StringRef name) const
{
    return isBuiltinName(name) || session_->userConstants.contains(name);
}

// ============================================================
// Registration & accessors
// ============================================================
void Engine::registerBinaryOp(keel::StringRef op, BinaryOpFunc func)
{
    binaryOps_.put(keel::String::from(op), keel::move(func));
}
void Engine::registerUnaryOp(keel::StringRef op, UnaryOpFunc func)
{
    unaryOps_.put(keel::String::from(op), keel::move(func));
}
void Engine::registerBinaryOpFn(keel::StringRef op, BinaryOpFn fn)
{
    if (!fn)
        return;
    keel::Allocator *alloc = mr_;
    binaryOps_.put(keel::String::from(op),
                   [fn, alloc](const Value &a, const Value &b) { return fn(a, b, alloc); });
}
void Engine::registerUnaryOpFn(keel::StringRef op, UnaryOpFn fn)
{
    if (!fn)
        return;
    keel::Allocator *alloc = mr_;
    unaryOps_.put(keel::String::from(op),
                  [fn, alloc](const Value &a) { return fn(a, alloc); });
}
void Engine::registerGemmFastPaths(MtimesTransposedFn transFn, MtimesAccumulateFn accFn)
{
    mtimesTransposedFn_ = transFn;
    mtimesAccumulateFn_ = accFn;
}
Value Engine::callMtimesTransposed(const Value &a, keel::u8 trA, const Value &b, keel::u8 trB,
                                   keel::Allocator *mr) const
{
    if (!mtimesTransposedFn_)
        throw numkit::Error("Matrix multiplication fast path unavailable: linalg module is not installed",
                            0, 0, "mtimes", "", "numkit:mtimes:notInstalled");
    return mtimesTransposedFn_(a, trA, b, trB, mr);
}
Value Engine::callMtimesAccumulate(Value &acc, bool isAdd, const Value &a, keel::u8 trA,
                                   const Value &b, keel::u8 trB, keel::Allocator *mr) const
{
    if (!mtimesAccumulateFn_)
        throw numkit::Error("Matrix multiply-accumulate fast path unavailable: linalg module is not installed",
                            0, 0, "mtimes", "", "numkit:mtimes:notInstalled");
    return mtimesAccumulateFn_(acc, isAdd, a, trA, b, trB, mr);
}
// Internal helper — implements the actual registration logic shared
// by both registerFunction overloads. Maintains the auxiliary indices
// (funcReg_->shortNameIndex, funcReg_->namespaceOrder) and enforces uniqueness of the
// full name in the primary funcReg_->externalFuncs map.
bool Engine::registerFunctionImpl_(keel::StringRef fullName,
                                   keel::StringRef leafName,
                                   ExternalFunc func,
                                   bool ignoreDuplicate)
{
    if (funcReg_->externalFuncs.contains(fullName)) {
        if (ignoreDuplicate)
            return false;
        // Common cause for `compat.<name>` collisions: a stale `noop`
        // placeholder was left in a library's install() while the real
        // implementation was registered elsewhere. Each `reg(<sub>,
        // <name>, …)` helper auto-registers `compat.<name>` once, so
        // two such calls with the same `<name>` (even from different
        // sub-namespaces) crash here. Hint the user where to look.
        keel::String hint;
        if (fullName.starts_with("compat.")) {
            hint = keel::format(
                " (look for a stale `reg(<sub>, \"{}\", noop)` or two real implementations sharing this"
                " name across sub-namespaces)",
                leafName);
        }
        auto msg = keel::format("duplicate function registration: {}{}", fullName, hint);
        throw numkit::Error(msg.c_str());
    }
    funcReg_->externalFuncs.put(keel::String::from(fullName),
                       keel::make_arc<ExternalFunc>(keel::move(func)));
    funcReg_->shortNameIndex.get_or_insert(keel::String::from(leafName),
                                  keel::SmallArray<keel::String, 2>{})
        .push_back(keel::String::from(fullName));
    bumpCallCacheEpoch();

    // Track top-level namespace (everything before the first '.').
    // Core registrations (no '.') do not introduce a namespace.
    const keel::usize dot = fullName.find('.');
    if (dot != keel::kInvalidIndex) {
        keel::StringRef topNs = fullName.substr(0, dot);
        if (funcReg_->namespaceSet.insert(keel::String::from(topNs))) {
            funcReg_->namespaceOrder.push_back(keel::String::from(topNs));
        }
    }
    return true;
}

void Engine::registerFunction(keel::StringRef name, BuiltinFn fn)
{
    registerFunctionImpl_(name, name, ExternalFunc(fn), false);
}

bool Engine::registerFunctionIfAbsent(keel::StringRef name, BuiltinFn fn)
{
    return registerFunctionImpl_(name, name, ExternalFunc(fn), true);
}

void Engine::registerDynamicFunction(keel::StringRef name, ExternalFunc func)
{
    // 1-arg form: equivalent to namespace = "" (core). full name == leaf name.
    registerFunctionImpl_(name, name, keel::move(func), false);
}

bool Engine::registerDynamicFunctionIfAbsent(keel::StringRef name, ExternalFunc func)
{
    return registerFunctionImpl_(name, name, keel::move(func), true);
}

void Engine::registerCallbackBuiltin(keel::StringRef name, keel::Arc<CallbackBuiltin> cb)
{
    funcReg_->callbackBuiltins.put(keel::String::from(name), keel::move(cb));
    bumpCallCacheEpoch();
}

CallbackBuiltin *Engine::callbackBuiltin(keel::StringRef name) const
{
    const auto *p = funcReg_->callbackBuiltins.get(name);
    return p ? p->get() : nullptr;
}

void Engine::registerHelpTopic(keel::StringRef category, keel::StringRef title,
                               bool isToolbox, keel::ArrayRef<HelpItem> items)
{
    keel::String lowerCat = keel::String::from(category);
    lowerCat.to_ascii_lower_in_place();
    for (auto &existing : session_->dynamicHelpTopics) {
        keel::String el = existing.category.clone();
        el.to_ascii_lower_in_place();
        if (el == lowerCat) {
            if (!title.empty())
                existing.title.assign(title);
            existing.isToolbox = isToolbox;
            for (const auto &it : items) {
                existing.items.push_back(DynamicHelpItem{
                    keel::String::from(it.name ? it.name : ""),
                    keel::String::from(it.signature ? it.signature : ""),
                    keel::String::from(it.summary ? it.summary : ""),
                });
            }
            return;
        }
    }
    DynamicHelpTopic topic;
    topic.category = keel::String::from(category);
    topic.title = keel::String::from(title);
    topic.isToolbox = isToolbox;
    topic.items.reserve(items.size());
    for (const auto &it : items) {
        topic.items.push_back(DynamicHelpItem{
            keel::String::from(it.name ? it.name : ""),
            keel::String::from(it.signature ? it.signature : ""),
            keel::String::from(it.summary ? it.summary : ""),
        });
    }
    session_->dynamicHelpTopics.push_back(keel::move(topic));
}

void Engine::clearPersistentForFunc(keel::StringRef funcName)
{
    if (auto *bp = funcReg_->persistentStore.get(funcName); bp && *bp)
        (*bp)->clear();
    const keel::String prefix = keel::format("{}>", funcName);
    for (auto [key, bucket] : funcReg_->persistentStore) {
        if (bucket && key.starts_with(prefix))
            bucket->clear();
    }
}

keel::String Engine::getEnvVar(keel::StringRef name) const
{
    if (const auto *v = session_->envOverlay.get(name))
        return v->clone();
    return numkit::envGet(name);
}

void Engine::clearUserFunctions()
{
    funcReg_->userFuncs.clear();
    clearAllPersistent();
    if (compiler_)
        compiler_->clearCompiledFuncs();
    bumpCallCacheEpoch();
}

void Engine::setDebugObserver(keel::Arc<DebugObserver> observer)
{
    debugObserver_ = keel::move(observer);
    if (debugObserver_)
        debugController_ = keel::make_unique<DebugController>(debugObserver_.get(), &breakpointManager_);
    else
        debugController_.reset();
}

// ============================================================
// REPL helpers
// ============================================================
keel::Array<keel::String> Engine::workspaceVarNames() const
{
    // `localNames()` only returns variables that were written into the base
    // workspace — built-in constants live in `constantsEnv_` (a parent env)
    // and don't appear here unless the user has explicitly shadowed them,
    // which matches the reference engine's `who`/`whos` behaviour.
    auto names = workspaceEnv_->localNames();
    keel::sort(names.begin(), names.end());
    return names;
}

// ============================================================
// Virtual filesystem registry + path resolver
//
// State + logic live in FsContext (fs/, L0). Engine HAS-A FsContext and
// forwards; resolvePath normalizes fs-layer exceptions into numkit::Error
// so the user-visible error type is consistent for in-engine callers.
// ============================================================

void Engine::registerVirtualFS(keel::UniquePtr<VirtualFS> fs)
{
    fsCtx_.registerVirtualFS(keel::move(fs));
    bumpCallCacheEpoch();
}

VirtualFS *Engine::findVirtualFS(keel::StringRef name) const
{
    return fsCtx_.findVirtualFS(name);
}

void Engine::pushScriptOrigin(keel::StringRef fsName)
{
    fsCtx_.pushScriptOrigin(fsName);
}

void Engine::pushScriptOrigin(keel::StringRef fsName, keel::StringRef scriptDir)
{
    fsCtx_.pushScriptOrigin(fsName, scriptDir);
}

void Engine::pushScriptOrigin(keel::StringRef fsName, keel::StringRef scriptDir,
                              keel::StringRef scriptFile)
{
    fsCtx_.pushScriptOrigin(fsName, scriptDir, scriptFile);
}

void Engine::popScriptOrigin()
{
    fsCtx_.popScriptOrigin();
}

const keel::String *Engine::currentScriptOrigin() const
{
    return fsCtx_.currentScriptOrigin();
}

const keel::String *Engine::currentScriptDir() const
{
    return fsCtx_.currentScriptDir();
}

const keel::String *Engine::currentScriptFile() const
{
    return fsCtx_.currentScriptFile();
}

Engine::ResolvedPath Engine::resolvePath(keel::StringRef userPath) const
{
    // FsContext throws numkit::Error / keel::Exception for unknown/unavailable
    // filesystems; normalize to numkit::Error for in-engine callers.
    try {
        ResolvedPath rp = fsCtx_.resolvePath(userPath);
        if ((!rp.fs || !rp.fs->exists(rp.path)) &&
            !userPath.empty() &&
            !hasPathSepOrColon(userPath)) {
            if (rp.fs && rp.fs->exists(userPath)) {
                rp.path = keel::String::from(userPath);
                return rp;
            }
            for (const auto &dir : mFileReg_->mPath) {
                if (dir.empty()) continue;
                keel::String candPath = dir.clone();
                if (candPath.back() != '/' && candPath.back() != '\\')
                    candPath.push_back('/');
                candPath.append(userPath);
                ResolvedPath cand = fsCtx_.resolvePath(candPath);
                if (cand.fs && cand.fs->exists(cand.path))
                    return cand;
                if (rp.fs && rp.fs->exists(candPath)) {
                    rp.path = keel::move(candPath);
                    return rp;
                }
            }
        }
        return rp;
    } catch (const keel::Exception &e) {
        throw Error(e.what());
    }
}
} // namespace numkit
