// src/core/vm_frame.cpp
// VM execution lifecycle, re-entrancy, call-frame management, variable sync, and introspection.
#include <keel/array.h>
#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/core/engine.hpp>
#include "vm/vm.hpp"
#include <numkit/value/error.hpp>
#include <numkit/value/index.hpp>
#include "vm/vm_internal.hpp"


namespace numkit {

VM::VM(Engine &engine)
    : engine_(engine)
{
    regStack_.resize(kInitialRegStackSize);
}

void VM::ensureRegStackCapacity(keel::usize needed)
{
    if (needed <= regStack_.size())
        return;
    keel::usize newCap = keel::max(regStack_.size(), kInitialRegStackSize);
    while (newCap < needed)
        newCap *= 2;
    regStack_.resize(newCap);
    for (auto &f : frames_)
        f.R = regStack_.data() + f.regBase;
    R_ = frames_.empty() ? regStack_.data() : frames_.back().R;
    if (auto *ctl = debugCtl()) {
        auto &stack = ctl->callStack();
        const keel::usize n = keel::min(stack.size(), frames_.size());
        for (keel::usize i = 0; i < n; ++i)
            stack[i].registers = frames_[i].R;
    }
}

keel::i32 VM::callDepth() const
{
    keel::i32 d = 0;
    for (const auto &f : frames_) {
        if (!f.isScriptFrame)
            ++d;
    }
    for (const PausedState *ps : activePausedStates_) {
        if (!ps) continue;
        for (const auto &f : ps->frames) {
            if (!f.isScriptFrame)
                ++d;
        }
    }
    return d;
}

bool VM::hasActiveFrameNamed(keel::StringRef funcName) const
{
    for (const auto &f : frames_) {
        if (f.chunk && f.chunk->name == funcName)
            return true;
    }
    for (const PausedState *ps : activePausedStates_) {
        if (!ps) continue;
        for (const auto &f : ps->frames) {
            if (f.chunk && f.chunk->name == funcName)
                return true;
        }
    }
    return false;
}

// ============================================================
// Public API
// ============================================================

Value VM::execute(const BytecodeChunk &chunk, const Value *args, keel::usize nargs)
{
    // Re-entrancy: a builtin invoked during dispatch (e.g. the `run`
    // builtin or any future eval-from-handler) may call back into
    // engine.eval(), which lands here while the outer chunk is mid-
    // execution. Snapshot the running VM state, run the inner chunk
    // through the normal startExecution / dispatch path, then restore
    // so the outer dispatch loop resumes seamlessly.
    const bool reentrant = !frames_.empty();
    keel::UniquePtr<PausedState> outerState;
    if (reentrant)
        outerState = savePausedState();

    // RAII: cleanup abandoned inner frames (including truncating leaked
    // scriptOriginStack_ entries) and restore any outer PausedState on EVERY
    // exit path (success, exception, interrupt, or debug stop).
    struct ExecuteGuard
    {
        VM &vm;
        bool reentrant = false;
        keel::UniquePtr<PausedState> outerState;
        bool committed = false;

        ExecuteGuard(VM &v, bool r, keel::UniquePtr<PausedState> st)
            : vm(v), reentrant(r), outerState(keel::move(st))
        {}

        void cleanupCurrentFrames(bool exportVars)
        {
            if (!vm.frames_.empty()) {
                if (exportVars)
                    vm.exportTopLevelVariables();
                vm.engine_.truncateScriptOrigins(vm.frames_.front().originDepth);
            }
            vm.frames_.clear();
            vm.forStack_.clear();
            vm.tryStack_.clear();
            vm.regStackTop_ = 0;
            vm.R_ = nullptr;
        }

        void finish(bool exportVars)
        {
            if (committed)
                return;
            committed = true;
            cleanupCurrentFrames(exportVars);
            if (reentrant && outerState)
                vm.restorePausedState(keel::move(outerState));
        }

        ~ExecuteGuard()
        {
            finish(/*exportVars=*/!reentrant);
        }
        ExecuteGuard(const ExecuteGuard &) = delete;
        ExecuteGuard &operator=(const ExecuteGuard &) = delete;
    } guard(*this, reentrant, keel::move(outerState));

    ExecStatus status = startExecution(chunk, args, nargs);

    if (status == ExecStatus::Paused) {
        // Legacy API: convert pause to exception. Clean inner frames and
        // restore outer state before unwinding.
        guard.finish(/*exportVars=*/!reentrant);
        throw DebugStopException();
    }

    Value result = keel::move(lastResult_);
    guard.finish(/*exportVars=*/true);
    return result;
}

keel::Array<Value> VM::callReentrant(const BytecodeChunk &chunk, keel::ArrayRef<Value> args,
                                     keel::usize nargout, keel::StringRef ownerClass,
                                     bool isCtor, const Value *ctorSeed)
{
    // Save the outer VM state and run `chunk` as a fresh top-level frame, then
    // restore. Mirrors execute()'s re-entrancy (which is why it is safe: the
    // outer dispatch loop's frame/register references survive — savePausedState
    // parks the frames_ buffer and restorePausedState move-assigns it back, so
    // the buffer address is preserved). Unlike execute() we do NOT reset the
    // debug controller, so the callee's frames nest on the live debug stack.
    const bool reentrant = !frames_.empty();
    keel::UniquePtr<PausedState> outerState;
    if (reentrant)
        outerState = savePausedState(); // frames_ now empty; outer buffer parked

    // popCallFrame's top-level (frames_.size()==1) branch repopulates
    // lastVarMap_ from the callee's locals; snapshot+restore so the outer's
    // pending workspace export is not clobbered by this nested run.
    keel::Array<keel::Pair<keel::String, Value>> savedVarMap = keel::move(lastVarMap_);

    struct Restorer
    {
        VM &vm;
        bool reentrant = false;
        keel::UniquePtr<PausedState> st;
        keel::Array<keel::Pair<keel::String, Value>> vm_savedVarMap;
        bool done = false;

        Restorer(VM &v, bool r, keel::UniquePtr<PausedState> s,
                 keel::Array<keel::Pair<keel::String, Value>> svm)
            : vm(v), reentrant(r), st(keel::move(s)), vm_savedVarMap(keel::move(svm))
        {}

        void run()
        {
            if (done)
                return;
            done = true;
            // Clean up any abandoned inner frames (exception / interrupt /
            // debug-stop unwind) so scriptOriginStack_ and frames_ never leak.
            if (!vm.frames_.empty()) {
                vm.engine_.truncateScriptOrigins(vm.frames_.front().originDepth);
                vm.frames_.clear();
                vm.forStack_.clear();
                vm.tryStack_.clear();
                vm.regStackTop_ = 0;
                vm.R_ = nullptr;
            }
            vm.lastVarMap_ = keel::move(vm_savedVarMap);
            if (reentrant && st)
                vm.restorePausedState(keel::move(st));
        }
        ~Restorer() { run(); }
        Restorer(const Restorer &) = delete;
        Restorer &operator=(const Restorer &) = delete;
    } restorer(*this, reentrant, keel::move(outerState), keel::move(savedVarMap));

    const keel::usize nout = keel::max<keel::usize>(nargout, 1);
    const bool multi = nout > 1;
    keel::Array<Value> argbuf(args);

    returnBuf_.clear();
    lastResult_ = Value();
    pushCallFrame(chunk, argbuf.empty() ? nullptr : argbuf.data(),
                  argbuf.size(), /*destReg=*/0, nout,
                  /*isMulti=*/multi, /*outBase=*/0, /*nout=*/keel::as<keel::u16>(nout),
                  ownerClass, isCtor, ctorSeed);

    ExecStatus status = dispatchLoop();
    if (status == ExecStatus::Paused) {
        // A debugger pause cannot suspend across the C++ re-entry boundary.
        restorer.run(); // restore the outer before unwinding
        throw DebugStopException();
    }

    keel::Array<Value> results;
    if (!returnBuf_.empty()) {
        results = keel::move(returnBuf_);
        returnBuf_.clear();
    } else if (!lastResult_.isUnset()) {
        results.push_back(keel::move(lastResult_));
    }
    lastResult_ = Value();
    return results; // restorer dtor restores the outer state
}

// ── Paused state save/restore (for debug eval) ────────────

keel::UniquePtr<VM::PausedState> VM::savePausedState()
{
    for (keel::usize fi = 0; fi < frames_.size(); ++fi) {
        const auto &f = frames_[fi];
        if (!f.chunk) continue;
        exportChunkGlobalsAndPersistents(engine_, *engine_.globalsEnv_, *f.chunk, f.R, f.nregs,
                                         f.isScriptFrame);
    }
    auto s = keel::make_unique<PausedState>();
    // Move (not copy) — CallFrame holds a UniquePtr<Environment>. The
    // inner re-entrant execution will clear frames_ in startExecution()
    // anyway, so move semantics drop nothing we need.
    s->frames = keel::move(frames_);
    s->forStack = keel::move(forStack_);
    s->tryStack = keel::move(tryStack_);
    s->lvalDetaches = keel::move(lvalDetaches_);
    s->regStackTop = regStackTop_;
    s->lastResult = keel::move(lastResult_);
    // BUG #3: rescue chunkCallCache_ before startExecution clears it.
    // The outer dispatch loop holds a reference into one of the map's
    // value arrays; HashMap move preserves table buffer addresses, so
    // taking custody here keeps the outer's reference valid.
    s->chunkCallCache = keel::move(chunkCallCache_);
    // Snapshot only the used portion of the register stack
    s->regSnapshot.assign(keel::ArrayRef<Value>(regStack_.data(), regStackTop_));
    s->wasReentrantEval = inReentrantEval_;
    inReentrantEval_ = true;
    activePausedStates_.push_back(s.get());
    return s;
}

void VM::restorePausedState(keel::UniquePtr<PausedState> s)
{
    if (!s) return;
    for (keel::usize i = activePausedStates_.size(); i-- > 0;) {
        if (activePausedStates_[i] == s.get()) {
            activePausedStates_.remove_at(i);
            break;
        }
    }
    // The frames being replaced belong to an inner, abandoned run — drop
    // their origin pushes before the outer's frames (whose pushes are still
    // on the stack) become current again.
    if (!frames_.empty())
        engine_.truncateScriptOrigins(frames_.front().originDepth);
    inReentrantEval_ = s->wasReentrantEval;
    frames_ = keel::move(s->frames);
    forStack_ = keel::move(s->forStack);
    tryStack_ = keel::move(s->tryStack);
    lvalDetaches_ = keel::move(s->lvalDetaches);
    regStackTop_ = s->regStackTop;
    lastResult_ = keel::move(s->lastResult);
    // BUG #3: restore the outer's call-target cache. The inner's
    // cache (built up during re-entry) is destroyed by this move-assign;
    // outer's table buffers reclaim their original addresses, so the dispatch
    // loop's captured `resolvedFuncs` reference becomes live again.
    chunkCallCache_ = keel::move(s->chunkCallCache);
    // Restore registers (grow regStack_ first if needed)
    ensureRegStackCapacity(keel::max(s->regSnapshot.size(), s->regStackTop));
    keel::copy(s->regSnapshot.begin(), s->regSnapshot.end(), regStack_.begin());
    // Fix R pointers in frames (they pointed into regStack_)
    R_ = regStack_.data();
    for (keel::usize fi = 0; fi < frames_.size(); ++fi) {
        auto &f = frames_[fi];
        f.R = &regStack_[f.regBase];
        if (f.chunk) {
            importChunkGlobalsAndPersistents(engine_, *engine_.globalsEnv_, *f.chunk, f.R, f.nregs,
                                             f.isScriptFrame, /*seedMissing=*/false);
        }
    }
    // Fix ForState data pointers (they point into ForState::range).
    // Lazy ranges (FOR_INIT_RANGE) don't have a backing range Value —
    // the iteration value is recomputed from lazyStart/lazyStep each
    // step — so skip the pointer fixup. Calling doubleData() on a
    // default-constructed empty Value would throw because empty
    // MValues hold the emptyTag() sentinel rather than nullptr.
    for (auto &fs : forStack_) {
        if (fs.lazy)
            continue;
        if (fs.rangeType == ValueType::DOUBLE && fs.range.doubleData())
            fs.data = fs.range.doubleData();
        else
            fs.rawData = fs.range.rawData();
    }
}

// ── Debug-aware execution API ───────────────────────────────

ExecStatus VM::startExecution(const BytecodeChunk &chunk, const Value *args, keel::usize nargs,
                              DebugAction initialAction)
{
    chunkCallCache_.clear();
    if (!frames_.empty()) {
        engine_.truncateScriptOrigins(frames_.front().originDepth);
    }
    frames_.clear();
    forStack_.clear();
    tryStack_.clear();
    lvalDetaches_.clear();
    regStackTop_ = 0;
    returnBuf_.clear();
    lastResult_ = Value();
    atErrorPause_ = false;
    pausedError_ = nullptr;

    keel::u32 nregs = chunk.numRegisters;
    keel::usize pc = args ? keel::min(nargs, keel::as<keel::usize>(chunk.numParams)) : 0;
    keel::Array<Value> argsCopy(pc);
    for (keel::usize i = 0; i < pc; ++i)
        argsCopy[i] = args[i];

    ensureRegStackCapacity(nregs);
    R_ = regStack_.data();

    for (keel::u32 i = 0; i < nregs; ++i)
        R_[i] = Value();

    for (keel::usize i = 0; i < pc; ++i)
        R_[i] = keel::move(argsCopy[i]);

    regStackTop_ = nregs;

    // Push initial call frame
    CallFrame cf;
    cf.chunk = &chunk;
    cf.ip = chunk.code.data();
    cf.R = R_;
    cf.regBase = 0;
    cf.nregs = nregs;
    cf.forStackBase = 0;
    cf.tryStackBase = 0;
    cf.isScriptFrame = true;
    cf.originDepth = engine_.scriptOriginDepth();
    if (chunk.originKnown) {
        cf.scriptFile = chunk.originFile.clone();
    } else if (const keel::String *sf = engine_.currentScriptFile()) {
        cf.scriptFile = sf->clone();
    }
    // Scoped-eval read-side: caller's variable snapshot was attached
    // via setNextFrameDynVars before this startExecution call. Plug it
    // in so this top-level frame's ASSERT_DEF fallback resolves bare
    // identifiers from the caller's scope.
    if (nextFrameDynVars_) {
        cf.dynVars = nextFrameDynVars_;
        nextFrameDynVars_ = nullptr;  // single-shot
    }
    frames_.push_back(keel::move(cf));

    // Debug: push top-level debug frame
    if (auto *ctl = debugCtl()) {
        ctl->reset(initialAction);
        StackFrame sf;
        sf.file = frames_.back().scriptFile.clone();
        sf.functionName = chunk.name.clone();
        sf.chunk = &chunk;
        sf.registers = R_;
        ctl->pushFrame(keel::move(sf));
    }

    return dispatchLoop();
}

ExecStatus VM::resumeExecution()
{
    if (frames_.empty())
        return ExecStatus::Completed;

    // Resuming from a dbstop-if-error pause: the error was deferred, not
    // handled — let it propagate now (the debug session ends with the error).
    // Clean up the parked frames first, mirroring execute()'s guard.
    if (atErrorPause_) {
        atErrorPause_ = false;
        std::exception_ptr ep = pausedError_;
        pausedError_ = nullptr;
        if (!frames_.empty())
            engine_.truncateScriptOrigins(frames_.front().originDepth);
        frames_.clear();
        forStack_.clear();
        tryStack_.clear();
        regStackTop_ = 0;
        R_ = nullptr;
        if (ep)
            std::rethrow_exception(ep);
    }

    return dispatchLoop();
}


// Exception helpers (dispatchTryCatch, describeInstruction, enrichError,
// enrichAndThrow, captureCallStack) live in src/vm/vm_error.cpp.
// Variable sync, frame env materialization, and continuations live in src/vm/vm_closure_oop.cpp.

// ============================================================
// Debugger helpers
// ============================================================

DebugController *VM::debugCtl()
{
    return engine_.debugController_.get();
}

// ============================================================
// Frame management — non-recursive call/return
// ============================================================

void VM::pushCallFrame(const BytecodeChunk &funcChunk, const Value *args, keel::usize nargs,
                       keel::u16 destReg, keel::usize nargout,
                       bool isMulti, keel::u16 outBase, keel::u16 nout,
                       keel::StringRef ownerClass, bool isCtor,
                       const Value *ctorSeed)
{
    engine_.checkCancelled();
    const keel::i32 maxRec = engine_.maxRecursionDepth();
    if (callDepth() >= maxRec)
        throw numkit::Error(
            keel::format("Maximum recursion depth ({}) exceeded", maxRec).c_str(),
            0, 0, "", "", "numkit:recursionLimit");

    const keel::usize nUpvals = funcChunk.upvalueParamRegs.size();
    const keel::usize userNargs = (nargs >= nUpvals) ? (nargs - nUpvals) : nargs;

    // varargin: the LAST declared parameter absorbs extras (1xN cell,
    // empty 0x0 when none) — same semantics as TreeWalker.
    const bool va = !funcChunk.paramNames.empty()
                    && funcChunk.paramNames.back() == "varargin";
    if (!va && userNargs > keel::as<keel::usize>(funcChunk.numParams))
        throw numkit::Error(
            keel::format("Too many input arguments for function '{}'", funcChunk.name).c_str());

    keel::u32 nregs = funcChunk.numRegisters;
    keel::usize pc = keel::min(userNargs, keel::as<keel::usize>(funcChunk.numParams));

    // Copy args, upvalue boxes, varargin, and ctorSeed BEFORE ensureRegStackCapacity,
    // since `args` or `ctorSeed` may point into caller registers inside regStack_.
    // Use stack buffers for common arities to avoid heap allocation per call.
    Value smallArgs[16];
    keel::Array<Value> bigArgs;
    Value *argsPtr = (pc <= 16) ? smallArgs : (bigArgs.resize(pc), bigArgs.data());
    for (keel::usize i = 0; i < pc; ++i)
        argsPtr[i] = args[i];

    // Tiered Native JIT fast-path: intercept pure user functions & file-private
    // subfunctions when a TieredJitHook is attached and no debugger is active.
    if (engine_.tieredJitHook() && !frames_.empty() && debugCtl() == nullptr
        && funcChunk.sourceCode && !funcChunk.sourceCode->empty()
        && ownerClass.empty() && !isCtor && ctorSeed == nullptr
        && !va && nUpvals == 0 && userNargs == keel::as<keel::usize>(funcChunk.numParams)
        && funcChunk.globalNames.empty() && funcChunk.persistentNames.empty()
        && !funcChunk.mayUseInputname
        && (!isMulti || funcChunk.returnNames.size() >= keel::as<keel::usize>(nout))) {
        const keel::usize reqOuts = isMulti ? keel::as<keel::usize>(nout) : keel::usize{1};
        Value             smallOuts[8];
        keel::Array<Value> bigOuts;
        Value *outsPtr = (reqOuts <= 8) ? smallOuts : (bigOuts.resize(reqOuts), bigOuts.data());
        if (engine_.tieredJitHook()(engine_, funcChunk.name, funcChunk.sourceCode->as_ref(),
                                    keel::ArrayRef<Value>(argsPtr, pc),
                                    isMulti ? keel::as<keel::usize>(nout) : nargout,
                                    keel::MutArrayRef<Value>(outsPtr, reqOuts))) {
            CallFrame &caller = frames_.back();
            R_                = caller.R;
            if (isMulti) {
                for (keel::usize i = 0; i < reqOuts; ++i)
                    caller.R[outBase + i] = keel::move(outsPtr[i]);
            } else {
                caller.R[destReg] = keel::move(outsPtr[0]);
            }
            returnBuf_.clear();
            return;
        }
    }

    Value smallUpvals[8];
    keel::Array<Value> bigUpvals;
    Value *upvalsPtr = (nUpvals <= 8) ? smallUpvals : (bigUpvals.resize(nUpvals), bigUpvals.data());
    if (nUpvals > 0 && nargs >= nUpvals) {
        for (keel::usize i = 0; i < nUpvals; ++i)
            upvalsPtr[i] = args[userNargs + i];
    }

    Value vaCell;
    if (va) {
        const keel::usize required = funcChunk.numParams - 1;
        vaCell = userNargs > required
                     ? Value::cell(1, userNargs - required, engine_.mr_)
                     : Value::cell(0, 0, engine_.mr_);
        for (keel::usize i = required; i < userNargs; ++i)
            vaCell.cellAt(i - required) = args[i];
    }

    Value seedCopy;
    const bool hasSeed = (ctorSeed != nullptr && !funcChunk.returnNames.empty());
    if (hasSeed)
        seedCopy = *ctorSeed;

    ensureRegStackCapacity(regStackTop_ + nregs);

    // Allocate registers
    Value *newR = regStack_.data() + regStackTop_;
    for (keel::u32 i = 0; i < nregs; ++i)
        newR[i] = Value();

    for (keel::usize i = 0; i < nUpvals; ++i) {
        keel::u16 uvReg = funcChunk.upvalueParamRegs[i];
        if (uvReg < nregs)
            newR[uvReg] = keel::move(upvalsPtr[i]);
    }

    for (keel::usize i = 0; i < pc; ++i)
        newR[i] = keel::move(argsPtr[i]);

    if (va) {
        if (funcChunk.vararginReg < nregs) {
            newR[funcChunk.vararginReg] = keel::move(vaCell);
        } else {
            for (const auto &[vname, reg] : funcChunk.varMap)
                if (vname == "varargin" && reg < nregs) {
                    newR[reg] = keel::move(vaCell);
                    break;
                }
        }
    }

    // Inject nargin/nargout into function scope in O(1)
    if (funcChunk.narginReg < nregs)
        newR[funcChunk.narginReg] = Value::scalar(keel::as<keel::f64>(userNargs), nullptr);
    if (funcChunk.nargoutReg < nregs)
        newR[funcChunk.nargoutReg] = Value::scalar(keel::as<keel::f64>(nargout), nullptr);
    if (funcChunk.narginReg == kInvalidReg && funcChunk.nargoutReg == kInvalidReg) {
        for (const auto &[vname, reg] : funcChunk.varMap) {
            if (vname == "nargin" && reg < nregs)
                newR[reg] = Value::scalar(keel::as<keel::f64>(userNargs), nullptr);
            else if (vname == "nargout" && reg < nregs)
                newR[reg] = Value::scalar(keel::as<keel::f64>(nargout), nullptr);
        }
    }

    if (hasSeed) {
        if (funcChunk.firstReturnReg < nregs) {
            newR[funcChunk.firstReturnReg] = keel::move(seedCopy);
        } else {
            const keel::String &rn = funcChunk.returnNames[0];
            for (const auto &[vname, reg] : funcChunk.varMap)
                if (vname == rn && reg < nregs) {
                    newR[reg] = keel::move(seedCopy);
                    break;
                }
        }
    }

    // Sync caller's live global/persistent registers before importing into callee
    if (!frames_.empty()) {
        const auto &cf0 = frames_.back();
        if (cf0.chunk && (!cf0.chunk->globalNames.empty() || !cf0.chunk->persistentNames.empty())) {
            exportChunkGlobalsAndPersistents(engine_, *engine_.globalsEnv_, *cf0.chunk, cf0.R,
                                             cf0.nregs, cf0.isScriptFrame);
        }
    }

    // Import global and persistent variables (seed [] if uninitialized)
    if (!funcChunk.globalNames.empty() || !funcChunk.persistentNames.empty()) {
        importChunkGlobalsAndPersistents(engine_, *engine_.globalsEnv_, funcChunk, newR, nregs,
                                         /*isTopLevel=*/false, /*seedMissing=*/true);
    }

    // Pre-compute caller's CALL-site arg names only when callee may inspect inputname(k).
    keel::Array<keel::String> callerArgNames;
    if (funcChunk.mayUseInputname && !frames_.empty()) {
        const auto &callerFrame = frames_.back();
        if (callerFrame.chunk && callerFrame.ip
            && callerFrame.ip > callerFrame.chunk->code.data()) {
            keel::usize callIdx = keel::as<keel::usize>(
                (callerFrame.ip - 1) - callerFrame.chunk->code.data());
            if (const auto *argNames = callerFrame.chunk->callSiteArgNames.get(
                    keel::as<keel::u32>(callIdx)))
                callerArgNames = argNames->clone();
        }
    }

    // m-file provenance: entering the body pushes the function's own
    // origin so mfilename()/sibling lookup see ITS file. A KNOWN-but-empty
    // origin (command-window-born function) masks the caller's file.
    // originDepth is captured before the push; every removal path
    // truncates back to it.
    const keel::usize originDepth = engine_.scriptOriginDepth();
    if (funcChunk.originKnown)
        engine_.pushScriptOrigin(funcChunk.originFs, funcChunk.originDir,
                                 funcChunk.originFile);

    // Push call frame
    CallFrame cf;
    cf.chunkOwner = findCompiledFuncArc(funcChunk.name);
    if (cf.chunkOwner.get() != &funcChunk)
        cf.chunkOwner = {};
    cf.chunk = &funcChunk;
    cf.ip = funcChunk.code.data();
    cf.R = newR;
    cf.regBase = regStackTop_;
    cf.nregs = nregs;
    cf.forStackBase = forStack_.size();
    cf.tryStackBase = tryStack_.size();
    cf.destReg = destReg;
    cf.nargin = userNargs;
    cf.nargout = nargout;
    cf.isMultiReturn = isMulti;
    cf.outBase = outBase;
    cf.nout = nout;
    cf.ownerClass = keel::String::from(ownerClass);
    cf.isCtor = isCtor;
    cf.originDepth = originDepth;
    if (funcChunk.originKnown) {
        cf.scriptFile = funcChunk.originFile.clone();
    } else if (const keel::String *sf = engine_.currentScriptFile()) {
        cf.scriptFile = sf->clone();
    }
    cf.callerArgNames = keel::move(callerArgNames);
    frames_.push_back(keel::move(cf));

    regStackTop_ += nregs;
    R_ = newR;

    // Push debug frame
    if (auto *ctl = debugCtl()) {
        StackFrame sf;
        sf.file = frames_.back().scriptFile.clone();
        sf.functionName = funcChunk.name.clone();
        sf.chunk = &funcChunk;
        sf.registers = newR;
        ctl->pushFrame(keel::move(sf));
    }
}

void VM::popCallFrame(Value retVal)
{
    CallFrame &frame = frames_.back();

    // State-machine callback: detach the continuation so we can route this
    // frame's result into it (instead of a caller register) after the frame's
    // bookkeeping is unwound below.
    keel::Arc<VmContinuation> cont = keel::move(frame.cont);
    // Captured before pop_back invalidates the reference.
    const keel::usize originDepth = frame.originDepth;

    // Update parent frame's registers BEFORE popFrame —
    // so onFunctionExit sees correct parent variables.
    if (auto *ctl = debugCtl()) {
        auto &stack = ctl->callStack();
        if (stack.size() >= 2 && frames_.size() >= 2)
            stack[stack.size() - 2].registers = frames_[frames_.size() - 2].R;
        ctl->popFrame();
    }

    bool isScriptFrame = frame.isScriptFrame;
    const bool isMultiReturn = frame.isMultiReturn;
    const keel::u16 outBase = frame.outBase;
    const keel::u16 nout = frame.nout;
    const keel::u16 destReg = frame.destReg;

    if (frame.chunk && (!frame.chunk->globalNames.empty() || !frame.chunk->persistentNames.empty())) {
        exportChunkGlobalsAndPersistents(engine_, *engine_.globalsEnv_, *frame.chunk, frame.R,
                                         frame.nregs, isScriptFrame);
    }

    if (isScriptFrame && frame.chunk)
        rebuildLocalVarMap(lastVarMap_, *frame.chunk, frame.R, frame.nregs);

    // Cleanup: release heap objects in frame
    for (keel::u32 i = 0; i < frame.nregs; ++i) {
        if (!frame.R[i].isDoubleScalar() && !frame.R[i].isEmpty())
            frame.R[i] = Value();
    }

    if (frame.env && !isScriptFrame && envPool_.size() < 32) {
        frame.env->reset(nullptr, nullptr);
        envPool_.push_back(keel::move(frame.env));
    }

    // Restore stack pointers
    regStackTop_ = frame.regBase;
    forStack_.resize(keel::min(forStack_.size(), frame.forStackBase));
    tryStack_.resize(keel::min(tryStack_.size(), frame.tryStackBase));

    frames_.pop_back();
    engine_.truncateScriptOrigins(originDepth);

    if (cont) {
        R_ = frames_.empty() ? nullptr : frames_.back().R;
        cont->step(*this, &retVal, cont);
        return;
    }

    if (!frames_.empty()) {
        CallFrame &caller = frames_.back();
        R_ = caller.R;
        if (caller.chunk && (!caller.chunk->globalNames.empty() || !caller.chunk->persistentNames.empty())) {
            importChunkGlobalsAndPersistents(engine_, *engine_.globalsEnv_, *caller.chunk, caller.R,
                                             caller.nregs, caller.isScriptFrame,
                                             /*seedMissing=*/false);
        }

        if (isMultiReturn) {
            keel::usize produced = !returnBuf_.empty()
                                   ? returnBuf_.size()
                                   : (retVal.isUnset() ? 0u : 1u);
            if (produced < nout) {
                returnBuf_.clear();
                throw numkit::Error("Too many output arguments.");
            }
            if (!returnBuf_.empty()) {
                for (keel::usize i = 0; i < nout && i < returnBuf_.size(); ++i)
                    caller.R[outBase + i] = keel::move(returnBuf_[i]);
                returnBuf_.clear();
            } else {
                caller.R[outBase] = keel::move(retVal);
                for (keel::usize i = 1; i < nout; ++i)
                    caller.R[outBase + i] = Value();
            }
        } else {
            caller.R[destReg] = keel::move(retVal);
            returnBuf_.clear();
        }
    } else {
        R_ = nullptr;
        lastResult_ = keel::move(retVal);
    }
    if (!isScriptFrame && engine_.hasPendingFinalizers())
        engine_.drainUnreferencedFinalizers();
}

void VM::forSetVar(Value &varReg, const ForState &fs)
{
    if (fs.lazy) {
        // Lazy colon range: compute scalar from start + index*step.
        // start/stop bounds are validated at FOR_INIT_RANGE time, so
        // here we just emit the value with no allocation.
        const keel::f64 v = fs.lazyStart + keel::as<keel::f64>(fs.index) * fs.lazyStep;
        if (varReg.isDoubleScalar())
            varReg.setScalarFast(v);
        else
            varReg.setScalarVal(v);
        return;
    }
    if (fs.rows == 0) {
        // Scalar range — only one iteration, use safe path
        if (varReg.isDoubleScalar())
            varReg.setScalarFast(fs.range.scalarVal());
        else
            varReg.setScalarVal(fs.range.scalarVal());
        return;
    }

    // Fast double row-vector / matrix path
    if (fs.rangeType == ValueType::DOUBLE && fs.data != nullptr) {
        if (fs.rows == 1) {
            if (varReg.isDoubleScalar())
                varReg.setScalarFast(fs.data[fs.index]);
            else
                varReg.setScalarVal(fs.data[fs.index]);
            return;
        }
        keel::usize rows = fs.rows;
        auto col = Value::matrix(rows, 1, ValueType::DOUBLE, engine_.mr_);
        keel::f64 *dst = col.doubleDataMut();
        const keel::f64 *src = fs.data + fs.index * rows;
        for (keel::usize r = 0; r < rows; ++r)
            dst[r] = src[r];
        varReg = keel::move(col);
        return;
    }

    // Unified path for all other ValueTypes (SINGLE, INT8..UINT64, COMPLEX,
    // LOGICAL, CHAR, CELL, STRING, STRUCT, OBJECT) and N-D arrays.
    if (fs.rows == 1) {
        varReg = fs.range.elemAt(fs.index, engine_.mr_);
        return;
    }
    keel::usize colIdx = fs.index;
    varReg = fs.range.indexGet2D(nullptr, fs.rows, &colIdx, 1, engine_.mr_);
}

} // namespace numkit
