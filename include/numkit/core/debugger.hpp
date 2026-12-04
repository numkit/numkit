// include/debugger.hpp
//
// Debugger infrastructure for M interpreter.
//
// Design principles:
//   - Zero overhead when no observer is attached
//   - Unified interface for both VM and TreeWalker backends
//   - Read-only DebugContext (no mutation through debug API)
//   - No coupling to UI — observer is abstract
//   - No heap allocation for debug frames
//   - Shared step logic — no duplication between backends
//
#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/exception.h>
#include <keel/hash_map.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/value.hpp>

namespace numkit {

class Environment;
struct BytecodeChunk;

// ============================================================
// DebugAction — returned by observer to control execution
// ============================================================
enum class DebugAction : keel::u8 {
    Continue, // run until next breakpoint
    StepOver, // next line in current scope (skip function calls)
    StepInto, // step into function call (break on very next line)
    StepOut,  // run until current function returns
    Stop      // abort execution
};

// Result of a dispatch loop iteration — Completed or Paused (for debugger)
enum class ExecStatus : keel::u8 { Completed, Paused };

// ============================================================
// StackFrame — one entry in the call stack
//
// All data inline — no heap allocation, no void*.
// VM sets chunk + registers, TW sets env. Unused fields are null.
// ============================================================
struct StackFrame
{
    keel::String file;         // source file path when known
    keel::String functionName; // "<script>" for top-level
    keel::u16 line = 0;
    keel::u16 col = 0;

    // VM backend: variable access via registers
    const BytecodeChunk *chunk = nullptr;
    const Value *registers = nullptr;

    // TW backend: variable access via Environment
    Environment *env = nullptr;

    // Variable inspection (works for both backends)
    struct VarEntry
    {
        keel::String name;
        const Value *value;
    };
    keel::Array<VarEntry> variables() const;

    StackFrame clone(keel::Allocator *alloc = nullptr) const
    {
        StackFrame cp;
        cp.file = file.clone(alloc);
        cp.functionName = functionName.clone(alloc);
        cp.line = line;
        cp.col = col;
        cp.chunk = chunk;
        cp.registers = registers;
        cp.env = env;
        return cp;
    }
};

// ============================================================
// DebugContext — read-only view of execution state
//
// Passed to observer callbacks. callStack back() = current frame.
// ============================================================
struct DebugContext
{
    keel::u16 line = 0;
    keel::u16 col = 0;
    const keel::String *functionName = nullptr;

    // Source code text for display. Available in VM backend (from BytecodeChunk).
    // Null in TreeWalker backend (TW operates on AST, not compiled chunks).
    const keel::String *sourceCode = nullptr;

    // Call stack: front() = top-level, back() = current frame
    const keel::Array<StackFrame> *callStack = nullptr;

    const StackFrame *currentFrame() const
    {
        return (callStack && !callStack->empty()) ? &callStack->back() : nullptr;
    }

    const Value *getVariable(keel::StringRef name) const;
    keel::Array<keel::String> variableNames() const;
};

// ============================================================
// DebugObserver — abstract interface implemented by UI/CLI
// ============================================================
class DebugObserver
{
public:
    virtual ~DebugObserver() = default;
    virtual DebugAction onLine(const DebugContext &ctx) = 0;
    virtual DebugAction onBreakpoint(const DebugContext &ctx) = 0;
    virtual void onError(const DebugContext &ctx, keel::StringRef msg) = 0;
    virtual void onFunctionEntry(const DebugContext &ctx) = 0;
    virtual void onFunctionExit(const DebugContext &ctx) = 0;
};

// ============================================================
// BreakpointManager — tracks line breakpoints
// ============================================================
class BreakpointManager
{
public:
    struct Breakpoint
    {
        keel::i32 id = 0;
        keel::u16 line = 0;
        bool enabled = true;
        keel::String condition; // empty = unconditional; else a boolean expr
    };

    keel::i32 addBreakpoint(keel::u16 line);
    keel::i32 addBreakpoint(keel::u16 line, keel::StringRef condition);
    void removeBreakpoint(keel::i32 id);
    void enableBreakpoint(keel::i32 id, bool enabled);
    void clearAll();
    bool shouldBreak(keel::u16 line) const;
    // Condition text of the enabled breakpoint at `line` (empty if none or
    // unconditional). The manager only stores it; the debugger evaluates it.
    keel::String conditionForLine(keel::u16 line) const;
    const keel::Array<Breakpoint> &breakpoints() const { return breakpoints_; }

private:
    keel::Array<Breakpoint> breakpoints_;
    keel::i32 nextId_ = 1;
    mutable keel::HashMap<keel::u16, keel::usize> lineIndex_;
    mutable bool indexDirty_ = true;
    void rebuildIndex() const;
};

// ============================================================
// DebugController — shared step/breakpoint logic
//
// Both VM and TW call checkLine() on line change.
// Owns the call stack and step state.
// No backend-specific code.
//
// Lifetime: observer and bpm must outlive the controller.
// Do not call Engine::setDebugObserver() during execution.
// ============================================================
class DebugController
{
public:
    explicit DebugController(DebugObserver *observer, BreakpointManager *bpm)
        : observer_(observer)
        , bpm_(bpm)
    {}

    // Reset for new execution.
    // Default StepInto: observer's onLine() fires on the first source line,
    // giving it a chance to choose the execution mode (Continue, StepOver, etc).
    // Pass Continue to skip the initial stop (breakpoints still work).
    void reset(DebugAction initialAction = DebugAction::StepInto);

    // Called by backend on source line change.
    // Returns false if Stop requested.
    bool checkLine(keel::u16 line, keel::u16 col, keel::i32 callDepth);

    // Call stack management
    void pushFrame(StackFrame frame);
    void popFrame();

    // RAII guard: pushes frame on construction, pops on destruction (even on exception).
    // Movable (for keel::Optional), not copyable.
    class FrameGuard
    {
    public:
        FrameGuard(DebugController &ctl, StackFrame frame)
            : ctl_(&ctl)
        {
            ctl_->pushFrame(keel::move(frame));
        }
        ~FrameGuard()
        {
            if (ctl_)
                ctl_->popFrame();
        }
        FrameGuard(FrameGuard &&o) noexcept
            : ctl_(o.ctl_)
        {
            o.ctl_ = nullptr;
        }
        FrameGuard &operator=(FrameGuard &&) = delete;
        FrameGuard(const FrameGuard &) = delete;
        FrameGuard &operator=(const FrameGuard &) = delete;

    private:
        DebugController *ctl_;
    };

    keel::Array<StackFrame> &callStack() { return callStack_; }
    const keel::Array<StackFrame> &callStack() const { return callStack_; }
    StackFrame *currentFrame() { return callStack_.empty() ? nullptr : &callStack_.back(); }

    DebugContext makeContext(keel::u16 line, keel::u16 col) const;
    DebugContext makeContext() const;

    // Set action for resume after pause (called before re-entering dispatch loop)
    void setResumeAction(DebugAction action, keel::i32 callDepth);

    // Restore lastLine_ (used after debug eval to avoid re-triggering on the same line)
    void setLastLine(keel::u16 line) { lastLine_ = line; }

private:
    DebugObserver *observer_;
    BreakpointManager *bpm_;
    keel::Array<StackFrame> callStack_;
    DebugAction stepAction_ = DebugAction::Continue;
    keel::i32 stepDepth_ = 0;
    keel::u16 lastLine_ = 0;

    void applyAction(DebugAction action, keel::i32 callDepth);
};

// ============================================================
// DebugStopException
// ============================================================
class DebugStopException : public keel::Exception
{
public:
    DebugStopException()
        : keel::Exception("Execution stopped by debugger", keel::Error{keel::ErrorCode::Unknown, 0})
    {}
};

} // namespace numkit
