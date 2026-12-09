// src/engine/engine_call.cpp
// Script parsing, function handle dispatch, frame/scope sync, and script-scope nesting.

#include <keel/core.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include "compiler/compiler.hpp"
#include "engine/engine_internal.hpp"
#include "engine/environment.hpp"
#include "vm/vm.hpp"
#include <numkit/core/engine.hpp>
#include <numkit/core/lexer.hpp>
#include <numkit/core/parser.hpp>
#include <numkit/value/error.hpp>

namespace numkit {

keel::UniquePtr<ASTNode> Engine::parseCode_(keel::StringRef code)
{
    try {
        Lexer lexer(code);
        auto tokens = lexer.tokenize();
        Parser parser(keel::move(tokens));
        return parser.parse();
    } catch (const Error &e) {
        keel::StringRef id = e.identifier().empty()
                                 ? keel::StringRef("numkit:syntaxError")
                                 : e.identifier().as_ref();
        recordLastError(e.what(), id, {});
        throw;
    } catch (const keel::Exception &e) {
        recordLastError(e.what(), "numkit:syntaxError", {});
        throw;
    }
}

bool Engine::isUserCodeHandle(const Value &handle) const
{
    if (!handle.isFuncHandle())
        return false;
    const keel::StringRef fn = handle.funcHandleNameRef();
    return lookupUserFunctionLocal(fn) != nullptr
           || (compiler_ && compiler_->findCompiled(fn) != nullptr);
}

Value Engine::callFunctionHandle(const Value &handle,
                                  keel::ArrayRef<Value> args,
                                  Environment *env)
{
    auto results = callFunctionHandleMulti(handle, args, 1, env);
    return results.empty() ? Value() : results[0];
}

keel::Array<Value> Engine::callFunctionHandleMulti(const Value &handle,
                                                   keel::ArrayRef<Value> args,
                                                   keel::usize nout,
                                                   Environment *env)
{
    checkCancelled();
    if (!handle.isFuncHandle())
        throw numkit::Error("callFunctionHandleMulti: argument is not a function handle");
    Environment *e = env ? env : workspaceEnv_.get();

    if (!vm_)
        throw numkit::Error("callFunctionHandleMulti: VM backend is unavailable");

    keel::Array<Value> withCaptures;
    if (handle.funcHandleCaptureCount() > 0) {
        const keel::usize ncaps = handle.funcHandleCaptureCount();
        withCaptures.reserve(args.size() + ncaps);
        for (const auto &a : args)
            withCaptures.push_back(a);
        for (keel::usize i = 0; i < ncaps; ++i)
            withCaptures.push_back(handle.funcHandleCapture(i));
        args = keel::ArrayRef<Value>(withCaptures.data(), withCaptures.size());
    }
    const keel::StringRef name = handle.funcHandleNameRef();
    const BytecodeChunk *curChunk = vm_ ? vm_->currentFrameView().chunk : nullptr;
    const auto res = resolveFuncHandle(
        name, e,
        (curChunk && curChunk->fileSubfuncs) ? curChunk->fileSubfuncs.get() : nullptr,
        /*includeCompiled=*/compiler_ != nullptr);

    switch (res.kind) {
    case ResolvedHandle::Kind::CompiledChunk:
        return vm_->callReentrant(*res.chunk, args, nout);
    case ResolvedHandle::Kind::UserFunc:
        return invokeUserFunction_(*res.userFunc, args, nout);
    case ResolvedHandle::Kind::External: {
        keel::Array<Value> out(nout);
        CallContext ctx{this, e};
        (*res.extFunc)(args, nout, keel::MutArrayRef<Value>(out.data(), out.size()), ctx);
        return out;
    }
    case ResolvedHandle::Kind::ClassCtor: {
        keel::Array<Value> out(nout);
        CallContext ctx{this, e};
        Value obj = res.builtinClass->construct(args, ctx);
        if (nout > 0)
            out[0] = keel::move(obj);
        return out;
    }
    case ResolvedHandle::Kind::None:
        break;
    }

    auto msg = keel::format("Undefined function in handle: @{}", name);
    throw numkit::Error(msg.c_str());
}

void Engine::writeThroughScopeVar_(Environment *env, keel::StringRef name, const Value &val)
{
    if (vm_)
        vm_->writeToFrameMatchingEnv(env, name, val);
}

void Engine::syncScopeClearAll_(Environment *env)
{
    if (vm_)
        vm_->syncEnvRemovalsToFrame(env);
}

bool Engine::isInsideFunctionCall() const
{
    return vm_ && vm_->callDepth() > 0;
}

keel::i32 Engine::callerDepth() const
{
    return vm_ ? vm_->callDepth() : 0;
}

Environment *Engine::callerEnv(keel::usize depth) const noexcept
{
    return vm_ ? vm_->callerEnvAtDepth(keel::as<keel::i32>(depth)) : workspaceEnv_.get();
}

void Engine::assignToCaller(keel::i32 n, keel::StringRef name, Value val)
{
    Environment *env = callerEnv(n > 0 ? keel::as<keel::usize>(n) : 0u);
    if (!env) env = workspaceEnv_.get();
    if (vm_)
        vm_->assignInCallerFrame(n, name, val);
    env->set(name, keel::move(val));
}

void Engine::assignInBase(keel::StringRef name, Value val)
{
    writeThroughScopeVar_(workspaceEnv_.get(), name, val);
    workspaceEnv_->set(name, keel::move(val));
}

void Engine::syncFrameToEnv(Environment *env)
{
    if (vm_)
        vm_->syncFrameToEnv(env);
}

void Engine::syncEnvRemovalsToFrame(Environment *env)
{
    syncScopeClearAll_(env);
}

void Engine::syncEnv(Environment *env)
{
    syncFrameToEnv(env ? env : workspaceEnv_.get());
}

void Engine::forEachEnvVar(Environment *env,
                           keel::FunctionRef<void(keel::StringRef, const Value &)> fn) const
{
    const Environment *target = env ? env : workspaceEnv_.get();
    if (!target)
        return;
    target->forEachLocal([&fn](const keel::String &name, const Value &val) {
        fn(name.as_ref(), val);
    });
}

const Value *Engine::getEnvVar(Environment *env, keel::StringRef name) const
{
    Environment *target = env ? env : workspaceEnv_.get();
    return target ? target->get(name) : nullptr;
}

void Engine::setEnvVar(Environment *env, keel::StringRef name, Value val)
{
    Environment *target = env ? env : workspaceEnv_.get();
    if (!target)
        return;
    writeThroughScopeVar_(target, name, val);
    target->set(name, keel::move(val));
}

keel::String Engine::inputName(keel::i32 k)
{
    if (k < 1)
        throw numkit::Error("inputname: argument index must be >= 1");
    if (callerDepth() < 1)
        throw numkit::Error("inputname: must be called from within a function");

    const auto names = vm_ ? vm_->currentFrameCallerArgNames()
                           : keel::ArrayRef<keel::String>{};
    if (k > keel::as<keel::i32>(names.size()))
        return {};
    return names[k - 1].clone();
}

keel::i64 Engine::currentFunctionNargin() const
{
    return vm_ ? vm_->currentFunctionNargin() : -1;
}

keel::i64 Engine::currentFunctionNargout() const
{
    return vm_ ? vm_->currentFunctionNargout() : -1;
}

void Engine::beginScript(const ASTNode *ast, keel::Arc<const keel::String> sourceCode)
{
    funcReg_->savedScriptLocalUserFuncs.push_back(keel::move(funcReg_->scriptLocalUserFuncs));
    funcReg_->scriptLocalUserFuncs.clear();
    if (compiler_)
        compiler_->beginScriptScope();
    bumpCallCacheEpoch();
    if (!ast)
        return;
    auto adoptLocal = [&](const ASTNode *f) {
        if (!f || f->type != NodeType::FUNCTION_DEF || f->children.empty())
            return;
        if (compiler_) {
            try {
                compiler_->registerFunction(f, sourceCode);
                return;
            } catch (const keel::Exception &) {
            }
        }
        UserFunction uf;
        uf.name = f->strValue.clone();
        uf.params = f->paramNames.clone();
        uf.returns = f->returnNames.clone();
        uf.body = keel::Arc<const ASTNode>(cloneNode(f->children[0].get()));
        uf.closureEnv = nullptr;
        keel::String key = uf.name.clone();
        funcReg_->scriptLocalUserFuncs.put(keel::move(key), keel::make_arc<UserFunction>(keel::move(uf)));
    };
    if (ast->type == NodeType::BLOCK) {
        for (const auto &c : ast->children)
            adoptLocal(c.get());
    } else {
        adoptLocal(ast);
    }
}

void Engine::endScript()
{
    if (compiler_)
        compiler_->endScriptScope();
    bumpCallCacheEpoch();
    if (funcReg_->savedScriptLocalUserFuncs.empty()) {
        funcReg_->scriptLocalUserFuncs.clear();
        return;
    }
    funcReg_->scriptLocalUserFuncs = keel::move(funcReg_->savedScriptLocalUserFuncs.back());
    funcReg_->savedScriptLocalUserFuncs.pop_back();
}

void Engine::promoteScriptLocalsToWorkspace()
{
    for (auto [k, v] : funcReg_->scriptLocalUserFuncs)
        funcReg_->userFuncs.put(k.clone(), keel::move(v));
    funcReg_->scriptLocalUserFuncs.clear();
    if (compiler_)
        compiler_->promoteScriptLocalsToWorkspace();
    bumpCallCacheEpoch();
}

} // namespace numkit
