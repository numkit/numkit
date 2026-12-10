// src/engine/engine_eval.cpp
// Script eval/evalSafe execution, scope sync, and debug resume.
#include <keel/array.h>
#include <keel/number.h>
#include <keel/algo.h>
#include <keel/exception.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/time.h>
#include <numkit/core/engine.hpp>
#include <numkit/value/error.hpp>
#include "engine/script_batcher.hpp"
#include "compiler/compiler.hpp"
#include "debug/debugger.hpp"
#include "engine/engine_internal.hpp"
#include "engine/environment.hpp"
#include <numkit/core/lexer.hpp>
#include <numkit/core/parser.hpp>
#include "vm/vm.hpp"

namespace numkit {

// ============================================================
// eval
// ============================================================

// Compile one AST subtree into a chunk and run it on the VM, syncing
// modified registers to workspaceEnv before returning. Used by eval() when
// executing a single statement (or a whole single-expression chunk).
Value Engine::runOneChunk(const ASTNode *ast, keel::Arc<const keel::String> src)
{
    session_->clearAllCalled = false;
    vm_->clearLastVarMap();

    auto chunk = compiler_->compile(ast, src);
    vm_->setCompiledFuncs(&compiler_->compiledFuncs(),
                          &compiler_->scriptLocalCompiledFuncs());

    // Register this chunk's OWN `global X` declarations (NOT the inherited
    // globalNames seed — iterating that would resurrect a global cleared
    // earlier in the same chunk, e.g. `clear global g`) as base-workspace
    // membership (workspaceEnv_->globals_, the single source of truth) so the
    // next chunk's compile can see them and reads/writes route through
    // globalsEnv_. A freshly declared global with no value yet IS [] (matches
    // the reference engine: visible to who/exist, reads
    // as an empty matrix). Idempotent.
    auto updateTopLevelGlobals = [&]() {
        for (auto &g : chunk.ownGlobalDecls) {
            workspaceEnv_->declareGlobal(g);
            if (!globalsEnv_->get(g))
                globalsEnv_->set(g, Value::Empty);
        }
    };

    try {
        Value result = vm_->execute(chunk);
        syncVMToWorkspace();
        updateTopLevelGlobals();
        return result;
    } catch (const DebugStopException &) {
        syncVMToWorkspace();
        updateTopLevelGlobals();
        throw;
    } catch (...) {
        syncVMToWorkspace();
        updateTopLevelGlobals();
        throw;
    }
}

// When the eval-builtin's caller captures the result (`r = eval(...)`),
// the reference engine suppresses any "ans = ..." or lhs-display the inner code would
// otherwise emit. We honour that by flipping `suppressOutput=true` on
// each top-level statement before the VM gets to it — the VM
// already gates DISPLAY emission on that flag, so this single hook
// covers ASSIGN, EXPR_STMT, FIELD_ASSIGN, CELL_ASSIGN, etc. Side-effect
// prints inside called functions (disp, fprintf, ...) are unaffected:
// those originate inside CALL nodes whose own statement-level suppress
// flag we don't touch.
static void markTopLevelSuppressed(ASTNode *ast)
{
    if (!ast) return;
    if (ast->type == NodeType::BLOCK) {
        ASTNode *lastExec = nullptr;
        for (auto &c : ast->children) {
            if (!c) continue;
            c->suppressOutput = true;
            if (c->type != NodeType::FUNCTION_DEF)
                lastExec = c.get();
        }
        if (lastExec)
            lastExec->captureResult = true;
    } else {
        ast->suppressOutput = true;
        ast->captureResult = true;
    }
}

// Reference engine (probed R2025b): a statement like `N-1` / `x -1` / `a/2` —
// IDENT, glued - or /, operand — lexes as a COMMAND_CALL (the `which -all`
// idiom), but when the head names a WORKSPACE VARIABLE the statement is the
// binary subtraction/division (x=5; x -1 -> 4). The parser cannot see
// variables, so rewrite such top-level nodes into real BINARY_OP ASTs here,
// BEFORE compiling — both backends then run the plain expression path with
// correct statement-value/ans semantics. (bugs: eval-family sibling found
// it via eval('N/2').)
void Engine::rewriteVarHeadedCommands(ASTNode *root)
{
    if (!root) return;
    keel::Array<ASTNode *> stmts;
    if (root->type == NodeType::BLOCK) {
        for (auto &c : root->children)
            if (c) stmts.push_back(c.get());
    } else {
        stmts.push_back(root);
    }
    for (ASTNode *node : stmts) {
        if (!node || node->type != NodeType::COMMAND_CALL)
            continue;
        if (node->children.size() != 1
            || node->children[0]->type != NodeType::STRING_LITERAL)
            continue;
        const keel::String &name = node->strValue;
        const keel::String &arg = node->children[0]->strValue;
        if (arg.size() < 2 || (arg[0] != '-' && arg[0] != '/'))
            continue;
        if (!keel::is_ascii_alnum(arg[1]) && arg[1] != '.')
            continue;
        if (!getVariable(name) && !isReservedName(name))
            continue;
        const keel::StringRef tail = arg.substr(1);
        keel::f64 parsedNum = 0.0;
        bool isNum = false;
        if (!tail.empty() && tail != ".") {
            auto parsed = keel::parse_f64(tail);
            if (parsed.is_ok()) {
                parsedNum = parsed.value();
                isNum = true;
            }
        }
        bool isIdent = !tail.empty()
                       && (keel::is_ascii_alpha(tail[0])
                           || tail[0] == '_');
        if (isIdent)
            for (char c : tail)
                if (!(keel::is_ascii_alnum(c) || c == '_'))
                    { isIdent = false; break; }
        if (!isNum && !isIdent) continue;
        const keel::i32 ln = node->line, cl = node->col;
        const bool suppress = node->suppressOutput;
        const bool capture = node->captureResult;
        auto ident = keel::make_unique<ASTNode>(NodeType::IDENTIFIER);
        ident->strValue = name.clone();
        ident->line = ln; ident->col = cl;
        ASTNodePtr operand;
        if (isNum) {
            operand = keel::make_unique<ASTNode>(NodeType::NUMBER_LITERAL);
            operand->numValue = parsedNum;
        } else {
            operand = keel::make_unique<ASTNode>(NodeType::IDENTIFIER);
            operand->strValue = keel::String::from(tail);
        }
        operand->line = ln; operand->col = cl;
        // Replicate parseExpressionStatement's shape: the statement
        // becomes EXPR_STMT(BINARY_OP) so the expr-statement compiler
        // binds/displays/returns the value like any expression
        // statement (a bare BINARY_OP statement skips that path and
        // yields an empty chunk result).
        auto bin = keel::make_unique<ASTNode>(NodeType::BINARY_OP);
        bin->strValue.assign((arg[0] == '-') ? "-" : "/");
        bin->line = ln; bin->col = cl;
        bin->children.push_back(keel::move(ident));
        bin->children.push_back(keel::move(operand));
        node->type = NodeType::EXPR_STMT;
        node->strValue.clear();
        node->children.clear();
        node->children.push_back(keel::move(bin));
        node->suppressOutput = suppress;
        node->captureResult = capture;
    }
}
Value Engine::eval(keel::StringRef code, bool suppressTopLevelDisplay)
{
    struct EvalTimeoutGuard {
        Engine &e;
        bool topLevel;
        explicit EvalTimeoutGuard(Engine &eng) noexcept
            : e(eng), topLevel(eng.evalEntryDepth_ == 0)
        {
            ++e.evalEntryDepth_;
            if (topLevel) {
                const keel::u64 ms = e.timeoutMs_.load(keel::MemoryOrder::Acquire);
                if (ms > 0) {
                    const keel::u64 now = keel::monotonic_ns();
                    const keel::u64 delta = (ms > (keel::Limits<keel::u64>::kMax / 1000000ULL))
                                                ? keel::Limits<keel::u64>::kMax
                                                : (ms * 1000000ULL);
                    e.deadlineNs_ = (now > keel::Limits<keel::u64>::kMax - delta)
                                        ? keel::Limits<keel::u64>::kMax
                                        : (now + delta);
                    e.timeoutCheckTick_ = 0;
                } else {
                    e.deadlineNs_ = 0;
                }
            }
        }
        ~EvalTimeoutGuard()
        {
            --e.evalEntryDepth_;
            if (topLevel) {
                e.deadlineNs_ = 0;
                if (e.hasPendingFinalizers())
                    e.drainUnreferencedFinalizers();
            }
        }
    } _timeoutGuard{*this};

    checkCancelledNow();
    auto src = keel::make_arc<const keel::String>(keel::String::from(code));
    if (callerDepth() == 0)
        session_->lastErrorStack.clear();
    refreshStaleMFiles();
    if (vm_)
        vm_->flushWorkspaceFrame();

    auto ast = parseCode_(*src);
    if (suppressTopLevelDisplay)
        markTopLevelSuppressed(ast.get());

    bool hasFunc = false, hasStmt = false;
    if (ast && ast->type == NodeType::BLOCK) {
        for (auto &c : ast->children) {
            if (!c) continue;
            if (c->type == NodeType::FUNCTION_DEF) hasFunc = true;
            else hasStmt = true;
        }
    }
    const bool isScript = hasFunc && hasStmt;
    if (isScript)
        beginScript(ast.get(), src);
    struct ScriptEndGuard {
        Engine &e;
        bool armed;
        ~ScriptEndGuard() {
            if (armed) {
                e.promoteScriptLocalsToWorkspace();
                e.endScript();
            }
        }
    } _scriptGuard{*this, isScript};

    const bool splittable = (!debug_ || !debug_->observer) && ast
                            && ast->type == NodeType::BLOCK
                            && ast->children.size() > 1;
    if (splittable) {
        if (!isScript) {
            for (auto &c : ast->children) {
                if (c && c->type == NodeType::FUNCTION_DEF)
                    compiler_->registerFunction(c.get(), src);
            }
        }
        return executeBatchedTopLevelBlock(*this, *ast, src, callerDepth() == 0);
    }

    rewriteVarHeadedCommands(ast.get());
    return runOneChunk(ast.get(), src);
}

Value Engine::evalStatement(ASTNode *stmt,
                            keel::Arc<const keel::String> src)
{
    if (!stmt)
        return Value();
    rewriteVarHeadedCommands(stmt);
    return runOneChunk(stmt, keel::move(src));
}

// ============================================================
// Unified exception struct & call stack introspection
// ============================================================
Value makeExceptionStruct(keel::StringRef message,
                          keel::StringRef identifier,
                          keel::ArrayRef<CallStackFrame> stack,
                          keel::Allocator *mr)
{
    Value err = Value::structure(mr);
    err.field("identifier") = Value::fromString(identifier, mr);
    err.field("message") = Value::fromString(message, mr);
    Value st = Value::structArray(stack.size(), 1, mr);
    for (keel::usize i = 0; i < stack.size(); ++i) {
        st.setField(i, "file", Value::fromString(stack[i].file, mr));
        st.setField(i, "name", Value::fromString(stack[i].name, mr));
        st.setField(i, "line", Value::scalar(keel::as<keel::f64>(stack[i].line), mr));
    }
    err.field("stack") = keel::move(st);
    err.field("cause") = Value::cell(0, 1, mr);
    return err;
}

keel::Array<CallStackFrame> Engine::captureCallStack() const
{
    return vm_ ? vm_->captureCallStack() : keel::Array<CallStackFrame>{};
}

void Engine::recordLastError(keel::StringRef msg, keel::StringRef id,
                             keel::ArrayRef<CallStackFrame> stack)
{
    session_->lastErrorStruct = makeExceptionStruct(msg, id, stack, keel::default_allocator());
}

void Engine::setLastError(const Value &errStruct)
{
    session_->lastErrorStruct = errStruct;
}

Value Engine::lastError() const
{
    if (session_->lastErrorStruct.isStruct())
        return session_->lastErrorStruct;
    return makeExceptionStruct("", "", {}, keel::default_allocator());
}

// ============================================================
// evalSafe
// ============================================================
Engine::EvalResult Engine::evalSafe(keel::StringRef code)
{
    EvalResult r;
    try {
        r.value = eval(code);
    } catch (const DebugStopException &) {
        r.ok = false;
        r.debugStop = true;
    } catch (const Error &e) {
        r.ok = false;
        r.errorMessage.assign(e.what());
        r.errorId = keel::String::from(e.identifier().as_ref());
        r.errorLine = e.line();
        r.errorCol = e.col();
        r.errorFunc = keel::String::from(e.funcName().as_ref());
        r.errorContext = keel::String::from(e.context().as_ref());
        r.errorStack = takeLastErrorStack();
        if (!r.errorStack.empty() && !r.errorStack[0].file.empty()) {
            r.errorFile = r.errorStack[0].file.clone();
        } else if (const keel::String *sf = currentScriptFile(); sf && !sf->empty()) {
            r.errorFile = sf->clone();
        }
    } catch (const keel::Exception &e) {
        r.ok = false;
        r.errorMessage.assign(e.what());
        r.errorStack = takeLastErrorStack();
        if (!r.errorStack.empty() && !r.errorStack[0].file.empty()) {
            r.errorFile = r.errorStack[0].file.clone();
        } else if (const keel::String *sf = currentScriptFile(); sf && !sf->empty()) {
            r.errorFile = sf->clone();
        }
    } catch (...) {
        r.ok = false;
        r.errorMessage.assign("Unknown exception");
        r.errorStack = takeLastErrorStack();
        if (!r.errorStack.empty() && !r.errorStack[0].file.empty()) {
            r.errorFile = r.errorStack[0].file.clone();
        } else if (const keel::String *sf = currentScriptFile(); sf && !sf->empty()) {
            r.errorFile = sf->clone();
        }
    }
    return r;
}

// ============================================================
// VM → workspaceEnv sync
// ============================================================
ExecStatus Engine::debugResume(DebugAction action)
{
    if (!vm_)
        throw Error("debugger requires the VM backend", 0, 0, "",
                    "", "numkit:debug:requiresVM");
    if (!vm_->isPaused())
        return ExecStatus::Completed;

    if (debug_->controller)
        debug_->controller->setResumeAction(action, vm_->callDepth());

    ExecStatus status = vm_->resumeExecution();

    if (status == ExecStatus::Completed)
        syncVMToWorkspace();

    return status;
}

void Engine::syncVMToWorkspace()
{
    if (session_->clearAllCalled) {
        workspaceEnv_->clearAll();
        syncScopeClearAll_(workspaceEnv_.get());
        session_->clearAllCalled = false;
    }
    for (const auto &[name, val] : vm_->lastVarMap()) {
        if (val.isUnset() || val.isDeleted()) {
            workspaceEnv_->remove(name);
            writeThroughScopeVar_(workspaceEnv_.get(), name, val);
        } else {
            Value *gsVal = workspaceEnv_->isGlobal(name) ? globalsEnv_->get(name) : nullptr;
            const Value &finalVal = gsVal ? *gsVal : val;
            workspaceEnv_->set(name, finalVal);
            writeThroughScopeVar_(workspaceEnv_.get(), name, finalVal);
        }
    }
}

void Engine::syncVMToScope(Environment *scope)
{
    if (!scope || scope == workspaceEnv_.get()) {
        syncVMToWorkspace();
        return;
    }
    if (session_->clearAllCalled) {
        scope->clearAll();
        syncScopeClearAll_(scope);
        session_->clearAllCalled = false;
    }
    for (const auto &[name, val] : vm_->lastVarMap()) {
        if (val.isUnset() || val.isDeleted()) {
            scope->remove(name);
            writeThroughScopeVar_(scope, name, val);
            continue;
        }
        scope->set(name, val);
        writeThroughScopeVar_(scope, name, val);
    }
}

Value Engine::eval(keel::StringRef code, Environment *scope,
                   bool suppressTopLevelDisplay)
{
    checkCancelled();
    if (!scope || scope == workspaceEnv_.get())
        return eval(code, suppressTopLevelDisplay);

    // Scoped re-entrant eval: inner script's imports go to scope, and
    // its top-level variable assignments are pushed back into scope on
    // exit (with VM register write-through where applicable). Used by
    // evalin, and by eval/run when called from inside a user function
    // (so script-defined vars stay scoped to the caller's frame).
    auto ast = parseCode_(code);
    auto src = keel::make_arc<const keel::String>(keel::String::from(code));
    if (suppressTopLevelDisplay)
        markTopLevelSuppressed(ast.get());

    // Pre-populate inner top-level's dynVars with caller's variables
    // (registers + existing overlay + env-resident vars) so
    // ASSERT_DEF fallback resolves bare identifiers that live in the
    // caller's scope. Map lives on this C++ stack frame — must
    // outlive vm_->execute(chunk).
    // NOTE: snapshot BEFORE updating inheritedScope_ so frames_[0] (the
    // outer script frame) is not mistaken for `scope` when `scope` belongs
    // to a user-function frame.
    auto callerSnapshot = vm_->snapshotFrameVars(scope);
    // Also include vars set in scope.env directly (e.g. by assignin
    // when the name wasn't in the caller's static varMap). Env values
    // lose to register values when both exist (registers are more
    // up-to-date for static caller writes).
    scope->forEachLocal([&](const keel::String &n, const Value &v) {
        if (v.isUnset() || v.isDeleted()) return;
        callerSnapshot.try_insert(n.clone(), v);
    });
    vm_->setNextFrameDynVars(callerSnapshot.empty() ? nullptr : &callerSnapshot);

    Environment *prevInherited = vm_->inheritedScope_;
    bool prevClearAll = session_->clearAllCalled;
    struct ScopedEvalGuard {
        Engine *eng;
        VM *vm;
        Environment *prevInherited;
        bool prevClearAll;
        ~ScopedEvalGuard() {
            if (vm) {
                vm->setNextFrameDynVars(nullptr);
                vm->inheritedScope_ = prevInherited;
            }
            eng->session_->clearAllCalled = prevClearAll;
        }
    } guard{this, vm_.get(), prevInherited, prevClearAll};

    vm_->inheritedScope_ = scope;
    session_->clearAllCalled = false;
    vm_->clearLastVarMap();

    auto chunk = compiler_->compile(ast.get(), src);
    vm_->setCompiledFuncs(&compiler_->compiledFuncs(),
                          &compiler_->scriptLocalCompiledFuncs());

    Value result;
    try {
        result = vm_->execute(chunk);
        vm_->setNextFrameDynVars(nullptr);
        vm_->inheritedScope_ = prevInherited;
        syncVMToScope(scope);
    } catch (...) {
        vm_->setNextFrameDynVars(nullptr);
        vm_->inheritedScope_ = prevInherited;
        syncVMToScope(scope);
        throw;
    }

    return result;
}
} // namespace numkit
