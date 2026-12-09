// src/vm/vm_exec_ops.cpp
// Extracted VM opcode execution helpers for dispatchLoop():
// colon/for-range init, slow/ND indexing, index deletion, struct/upvalue ops,
// superclass calls, indirect flatten calls, dynamic var lookup/clear/exist, throw.
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/optional.h>
#include <keel/small_array.h>
#include <keel/string.h>
#include "vm/vm.hpp"
#include <numkit/value/error.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/index.hpp>
#include "vm/vm_internal.hpp"

namespace numkit {

namespace {

keel::f64 colonScalar(const Value &v, keel::Allocator *alloc)
{
    if (v.numel() > 1 && v.isNumeric()) {
        if (v.type() == ValueType::DOUBLE)
            return v.doubleData()[0];
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        return v.viewDouble(scratch)[0];
    }
    return v.toScalar();
}

} // namespace

void VM::execLoadEnd(const Instruction &I, Value *R)
{
    // a=dst, b=arrReg, c=dim (0-based), d=ndims
    const Value &arr = R[I.b];
    keel::i32 ndims = I.d;
    if (arr.isObject()) {
        const BuiltinClass *cls = engine_.findClass(arr.objectClassNameRef());
        if (cls) {
            if (const auto *endFn = cls->methods.get("__end")) {
                Value self = arr;
                Value eargs[2] = {
                    Value::scalar(keel::as<keel::f64>(I.c), engine_.mr_),
                    Value::scalar(keel::as<keel::f64>(ndims), engine_.mr_)};
                Value out[1];
                CallContext ctx{&engine_, currentCallEnv()};
                (*endFn)(self, keel::ArrayRef<Value>(eargs, 2), 1,
                         keel::MutArrayRef<Value>(out, 1), ctx);
                R[I.a] = keel::move(out[0]);
                return;
            }
        }
    }
    keel::usize sz;
    if (ndims <= 1) {
        // Linear indexing: end = numel
        sz = arr.numel();
    } else if (I.c == ndims - 1 && arr.dims().ndim() > keel::as<keel::i32>(ndims)) {
        keel::usize prod = 1;
        for (keel::i32 d = keel::as<keel::i32>(I.c); d < arr.dims().ndim(); ++d)
            prod *= arr.dims().dimSize(d);
        sz = prod;
    } else {
        // Dimensional indexing: end = size along dimension c
        sz = arr.dims().dimSize(I.c);
    }
    R[I.a] = Value::scalar(keel::as<keel::f64>(sz), engine_.mr_);
}

void VM::execMulAddSubSlow(const Instruction &I, Value *R)
{
    const bool isAdd = (I.op == OpCode::MULADD);
    const keel::u8 trA = keel::as<keel::u8>(keel::as<keel::u32>(I.d) & 3u);
    const keel::u8 trB = keel::as<keel::u8>((keel::as<keel::u32>(I.d) >> 2u) & 3u);
    const bool plainAcc = R[I.b].isNumeric() || R[I.b].isLogical() || R[I.b].isChar();
    const bool plainA   = R[I.c].isNumeric() || R[I.c].isLogical() || R[I.c].isChar();
    const bool plainB   = R[I.e].isNumeric() || R[I.e].isLogical() || R[I.e].isChar();
    if (plainAcc && plainA && plainB) {
        if (I.a == I.b) {
            R[I.a] = engine_.callMtimesAccumulate(R[I.a], isAdd, R[I.c], trA, R[I.e], trB, engine_.mr_);
        } else {
            Value prod = engine_.callMtimesTransposed(R[I.c], trA, R[I.e], trB, engine_.mr_);
            const char *opSym = isAdd ? "+" : "-";
            const auto *opFn = engine_.binaryOps_.get(opSym);
            if (!opFn)
                throw Error(keel::format("No binary operator '{}' registered", opSym).as_ref());
            R[I.a] = (*opFn)(R[I.b], prod);
        }
    } else {
        Value lhs = (trA == 1u) ? unarySlowPath(OpCode::TRANSPOSE, R[I.c])
                  : (trA == 2u) ? unarySlowPath(OpCode::CTRANSPOSE, R[I.c])
                                : R[I.c];
        Value rhs = (trB == 1u) ? unarySlowPath(OpCode::TRANSPOSE, R[I.e])
                  : (trB == 2u) ? unarySlowPath(OpCode::CTRANSPOSE, R[I.e])
                                : R[I.e];
        Value prod = binarySlowPath(OpCode::MUL, lhs, rhs);
        R[I.a] = binarySlowPath(isAdd ? OpCode::ADD : OpCode::SUB, R[I.b], prod);
    }
}

bool VM::execForInitRange(const Instruction &I, Value *R, const BytecodeChunk &chunk,
                          const Instruction *ip, DebugController *dbgCtl)
{
    // Fused `for v = start:stop` / `for v = start:step:stop`.
    // No COLON allocation when all operands are DOUBLE: start/step/count
    // live in the ForState, the loop var is recomputed as start + index*step
    // each iteration. Non-double or object operands materialize the typed
    // colon range so char/integer/custom-class loops match COLON semantics.
    const bool allDouble = (R[I.b].type() == ValueType::DOUBLE)
                           && (R[I.c].type() == ValueType::DOUBLE)
                           && (I.e == kInvalidReg || R[I.e].type() == ValueType::DOUBLE);
    if (!allDouble) {
        Value rangeVal;
        if (I.e == kInvalidReg) {
            if (R[I.b].isObject() || R[I.c].isObject()) {
                const Value &dom = R[I.b].isObject() ? R[I.b] : R[I.c];
                const BuiltinClass *cls = engine_.findClass(dom.objectClassNameRef());
                if (cls) {
                    if (const auto *colonOp = cls->ops.get("colon")) {
                        Value self = dom;
                        Value ops[2] = {R[I.b], R[I.c]};
                        Value out[1];
                        CallContext ctx{&engine_, currentCallEnv()};
                        (*colonOp)(self, keel::ArrayRef<Value>(ops, 2), 1,
                                   keel::MutArrayRef<Value>(out, 1), ctx);
                        rangeVal = keel::move(out[0]);
                    }
                }
            }
            if (rangeVal.isUnset()) {
                ValueType ta = R[I.b].type(), tb = R[I.c].type();
                ValueType t = (ta != ValueType::DOUBLE) ? ta
                            : (tb != ValueType::DOUBLE) ? tb
                            : ValueType::DOUBLE;
                if (ta != ValueType::DOUBLE && tb != ValueType::DOUBLE && ta != tb)
                    throw numkit::Error(
                        "Colon operands must be all the same type, "
                        "or mixed with real scalar doubles");
                if (R[I.b].isEmpty() || R[I.c].isEmpty())
                    rangeVal = Value::matrix(1, 0, t, engine_.mr_);
                else
                    rangeVal = Value::colonRangeTyped(colonScalar(R[I.b], engine_.mr_),
                                                      colonScalar(R[I.c], engine_.mr_), t,
                                                      engine_.mr_);
            }
        } else {
            if (R[I.b].isObject() || R[I.e].isObject() || R[I.c].isObject()) {
                const Value &dom = R[I.b].isObject() ? R[I.b]
                                 : (R[I.c].isObject() ? R[I.c] : R[I.e]);
                const BuiltinClass *cls = engine_.findClass(dom.objectClassNameRef());
                if (cls) {
                    if (const auto *colonOp = cls->ops.get("colon")) {
                        Value self = dom;
                        Value ops[3] = {R[I.b], R[I.e], R[I.c]};
                        Value out[1];
                        CallContext ctx{&engine_, currentCallEnv()};
                        (*colonOp)(self, keel::ArrayRef<Value>(ops, 3), 1,
                                   keel::MutArrayRef<Value>(out, 1), ctx);
                        rangeVal = keel::move(out[0]);
                    }
                }
            }
            if (rangeVal.isUnset()) {
                ValueType ts[3] = {R[I.b].type(), R[I.e].type(), R[I.c].type()};
                ValueType t = ValueType::DOUBLE;
                bool found = false;
                for (ValueType ti : ts) {
                    if (ti == ValueType::DOUBLE) continue;
                    if (!found) { t = ti; found = true; }
                    else if (ti != t)
                        throw numkit::Error(
                            "Colon operands must be all the same type, "
                            "or mixed with real scalar doubles");
                }
                if (R[I.b].isEmpty() || R[I.e].isEmpty() || R[I.c].isEmpty())
                    rangeVal = Value::matrix(1, 0, t, engine_.mr_);
                else
                    rangeVal = Value::colonRangeTyped(
                        colonScalar(R[I.b], engine_.mr_), colonScalar(R[I.e], engine_.mr_),
                        colonScalar(R[I.c], engine_.mr_), t, engine_.mr_);
            }
        }
        ForState fs;
        fs.index = 0;
        if (!rangeVal.isEmpty()) {
            fs.range = keel::move(rangeVal);
            fs.rangeType = fs.range.type();
            const auto &dims = fs.range.dims();
            fs.rows = dims.rows();
            fs.count = (fs.rows > 0) ? (dims.numel() / fs.rows) : 0;
            if (fs.rangeType == ValueType::DOUBLE)
                fs.data = fs.range.doubleData();
        }
        if (fs.count == 0) {
            R[I.a] = Value::matrix(0, 0, ValueType::DOUBLE, engine_.mr_);
            return true;
        }
        forStack_.push_back(keel::move(fs));
        forSetVar(R[I.a], forStack_.back());
        return false;
    }
    if (R[I.b].isEmpty() || R[I.c].isEmpty()
        || (I.e != kInvalidReg && R[I.e].isEmpty())) {
        R[I.a] = Value::matrix(0, 0, ValueType::DOUBLE, engine_.mr_);
        return true;
    }
    const keel::f64 start = colonScalar(R[I.b], engine_.mr_);
    const keel::f64 stop  = colonScalar(R[I.c], engine_.mr_);
    const keel::f64 step  = (I.e == kInvalidReg) ? 1.0
                                              : colonScalar(R[I.e], engine_.mr_);
    const keel::usize count = Value::colonCount(start, step, stop);
    if (count == 0) {
        R[I.a] = Value::matrix(0, 0, ValueType::DOUBLE, engine_.mr_);
        return true;
    }
    if (!dbgCtl && count >= 8 && engine_.fusionEnabled()
        && tryExecTiledSliceLoop(chunk, ip, I, start, step, count, R)) {
        engine_.noteFusionHit();
        return true;
    }
    ForState fs;
    fs.index = 0;
    fs.count = count;
    fs.rows  = 1;
    fs.rangeType = ValueType::DOUBLE;
    fs.lazy = true;
    fs.lazyStart = start;
    fs.lazyStep  = step;
    forStack_.push_back(keel::move(fs));
    forSetVar(R[I.a], forStack_.back());
    return false;
}

void VM::execColonOp(const Instruction &I, Value *R)
{
    // Type rule (matches the reference engine + tree_walker.cpp:colonOutputType):
    //   * all double -> DOUBLE
    //   * one non-double type T (others double) -> T
    //   * two different non-double types -> throw
    if (I.op == OpCode::COLON) {
        if (R[I.b].isObject() || R[I.c].isObject()) {
            const Value &dom = R[I.b].isObject() ? R[I.b] : R[I.c];
            const BuiltinClass *cls = engine_.findClass(dom.objectClassNameRef());
            if (cls) {
                if (const auto *colonOp = cls->ops.get("colon")) {
                    Value self = dom;
                    Value ops[2] = {R[I.b], R[I.c]};
                    Value out[1];
                    CallContext ctx{&engine_, currentCallEnv()};
                    (*colonOp)(self, keel::ArrayRef<Value>(ops, 2), 1,
                               keel::MutArrayRef<Value>(out, 1), ctx);
                    R[I.a] = keel::move(out[0]);
                    return;
                }
            }
        }
        ValueType ta = R[I.b].type(), tb = R[I.c].type();
        ValueType t = (ta != ValueType::DOUBLE) ? ta
                    : (tb != ValueType::DOUBLE) ? tb
                    : ValueType::DOUBLE;
        if (ta != ValueType::DOUBLE && tb != ValueType::DOUBLE && ta != tb)
            throw numkit::Error(
                "Colon operands must be all the same type, "
                "or mixed with real scalar doubles");
        if (R[I.b].isEmpty() || R[I.c].isEmpty()) {
            R[I.a] = Value::matrix(1, 0, t, engine_.mr_);
            return;
        }
        keel::f64 start = colonScalar(R[I.b], engine_.mr_), stop = colonScalar(R[I.c], engine_.mr_);
        R[I.a] = Value::colonRangeTyped(start, stop, t, engine_.mr_);
        return;
    }

    if (R[I.b].isObject() || R[I.c].isObject() || R[I.e].isObject()) {
        const Value &dom = R[I.b].isObject() ? R[I.b]
                         : (R[I.e].isObject() ? R[I.e] : R[I.c]);
        const BuiltinClass *cls = engine_.findClass(dom.objectClassNameRef());
        if (cls) {
            if (const auto *colonOp = cls->ops.get("colon")) {
                Value self = dom;
                Value ops[3] = {R[I.b], R[I.c], R[I.e]};
                Value out[1];
                CallContext ctx{&engine_, currentCallEnv()};
                (*colonOp)(self, keel::ArrayRef<Value>(ops, 3), 1,
                           keel::MutArrayRef<Value>(out, 1), ctx);
                R[I.a] = keel::move(out[0]);
                return;
            }
        }
    }
    ValueType ta = R[I.b].type(), tb = R[I.c].type(), tc = R[I.e].type();
    ValueType t = ValueType::DOUBLE;
    ValueType nondefs[3] = {ta, tb, tc};
    for (keel::i32 k = 0; k < 3; ++k) {
        if (nondefs[k] == ValueType::DOUBLE) continue;
        if (t == ValueType::DOUBLE) t = nondefs[k];
        else if (t != nondefs[k])
            throw numkit::Error(
                "Colon operands must be all the same type, "
                "or mixed with real scalar doubles");
    }
    if (R[I.b].isEmpty() || R[I.c].isEmpty() || R[I.e].isEmpty()) {
        R[I.a] = Value::matrix(1, 0, t, engine_.mr_);
        return;
    }
    keel::f64 start = colonScalar(R[I.b], engine_.mr_), step = colonScalar(R[I.c], engine_.mr_),
           stop = colonScalar(R[I.e], engine_.mr_);
    R[I.a] = Value::colonRangeTyped(start, step, stop, t, engine_.mr_);
}

bool VM::execIndexGetSlow(const Instruction &I, Value *R,
                          CallFrame &frame, const Instruction *ip)
{
    const Value &mv = R[I.b];
    const Value &ix = R[I.c];
    if (mv.isFuncHandle()) {
        frame.ip = ip;
        return execCallIndirectSpan(mv, I.a, &R[I.c], 1, R, frame, ip);
    }
    // OBJECT: obj(i) dispatches to the class subsref overload.
    if (mv.isObject()) {
        Value idxArgs[1] = {ix};
        // classdef subsref -> same-stack VM frame (pausable, P4)
        if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idxArgs, 1), frame, ip))
            return true;
        Value out;
        if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idxArgs, 1), 1,
                                     out, currentCallEnv())) {
            R[I.a] = keel::move(out);
            return false;
        }
        // No custom subsref -> builtin object-array indexing.
        auto idxs = Value::resolveIndices(ix, mv.objectCount());
        R[I.a] = mv.objectSubArray(idxs, engine_.mr_);
        return false;
    }
    if (mv.isCell()) {
        // Cell () indexing always returns sub-cell
        auto indices = Value::resolveIndices(ix, mv.numel(), engine_.mr_);
        R[I.a] = mv.indexGet(indices.data(), indices.size(),
                             engine_.mr_);
    } else if (ix.isChar() && ix.numel() == 1 && ix.charData()[0] == ':') {
        if (mv.isScalar()) {
            R[I.a] = mv;
        } else if (mv.numel() == 0) {
            R[I.a] = Value::matrix(0, 1, mv.type(), engine_.mr_);
        } else {
            R[I.a] = numkit::narrowComplex(mv.reshape(mv.numel(), 1, engine_.mr_), engine_.mr_);
        }
    } else if (mv.isScalar() && ix.isDoubleScalar()) {
        checkedIndex(ix.scalarVal(), 1); // validate bounds
        R[I.a] = mv;
    } else if (ix.isDoubleScalar()) {
        keel::usize i = checkedIndex(ix.scalarVal(), mv.numel());
        R[I.a] = mv.elemAt(i, engine_.mr_);
    } else if (ix.isLogical()) {
        R[I.a] = mv.logicalIndex(ix.logicalData(), ix.numel(),
                                 engine_.mr_);
    } else if (ix.type() == ValueType::DOUBLE && ix.numel() > 1
               && (mv.type() == ValueType::DOUBLE || mv.type() == ValueType::COMPLEX
                   || mv.type() == ValueType::COMPLEX_SINGLE
                   || mv.type() == ValueType::SINGLE || mv.type() == ValueType::LOGICAL)) {
        R[I.a] = mv.indexGetByDouble(ix, engine_.mr_);
    } else {
        auto indices = Value::resolveIndices(ix, mv.numel(), engine_.mr_);
        Value res = mv.indexGet(indices.data(), indices.size(), engine_.mr_);
        const bool mvIsNonScalarVec = !mv.dims().is3D() && mv.dims().ndim() == 2
            && ((mv.dims().rows() == 1 && mv.dims().cols() > 1)
                || (mv.dims().cols() == 1 && mv.dims().rows() > 1));
        const bool ixIsVec = !ix.dims().is3D() && ix.dims().ndim() == 2
            && (ix.dims().rows() == 1 || ix.dims().cols() == 1);
        if (indices.size() > 1 && (!mvIsNonScalarVec || !ixIsVec)) {
            if (res.dims().rows() != ix.dims().rows() || res.dims().cols() != ix.dims().cols())
                res = res.reshape(ix.dims().rows(), ix.dims().cols(), engine_.mr_);
        }
        R[I.a] = keel::move(res);
    }
    return false;
}

bool VM::execIndexGet2DSlow(const Instruction &I, Value *R,
                            CallFrame &frame, const Instruction *ip)
{
    const Value &mv = R[I.b];
    if (mv.isFuncHandle()) {
        frame.ip = ip;
        Value args[2] = {R[I.c], R[I.e]};
        return execCallIndirectSpan(mv, I.a, args, 2, R, frame, ip);
    }
    // OBJECT: a custom subsref controls indexing; otherwise the
    // builtin 2-D path below (indexGet2D) handles object arrays.
    if (mv.isObject()) {
        Value idxArgs[2] = {R[I.c], R[I.e]};
        // classdef subsref -> same-stack VM frame (pausable, P4)
        if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idxArgs, 2), frame, ip))
            return true;
        Value out;
        if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idxArgs, 2), 1,
                                     out, currentCallEnv())) {
            R[I.a] = keel::move(out);
            return false;
        }
    }
    auto rowIds = ResolvedSubscript::resolve(R[I.c], mv.dims().rows(), engine_.mr_);
    keel::usize colDim = mv.dims().ndim() > 2
        ? (mv.dims().rows() > 0 ? mv.dims().numel() / mv.dims().rows() : mv.dims().cols())
        : mv.dims().cols();
    auto colIds = ResolvedSubscript::resolve(R[I.e], colDim, engine_.mr_);
    R[I.a] = mv.indexGet2D(rowIds.data(), rowIds.count,
                            colIds.data(), colIds.count,
                            engine_.mr_);
    return false;
}

bool VM::execRowGetSlow(const Instruction &I, Value *R,
                        CallFrame &frame, const Instruction *ip)
{
    const Value &mv = R[I.b];
    if (mv.isFuncHandle()) {
        frame.ip = ip;
        Value args[2] = {R[I.c], Value::fromString(":", engine_.mr_)};
        return execCallIndirectSpan(mv, I.a, args, 2, R, frame, ip);
    }
    if (mv.isObject()) {
        Value idxArgs[2] = {R[I.c], Value::fromString(":", engine_.mr_)};
        if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idxArgs, 2), frame, ip))
            return true;
        Value out;
        if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idxArgs, 2), 1,
                                     out, currentCallEnv())) {
            R[I.a] = keel::move(out);
            return false;
        }
    }
    auto rowIds = ResolvedSubscript::resolve(R[I.c], mv.dims().rows(), engine_.mr_);
    keel::usize colDim = mv.dims().ndim() > 2
        ? (mv.dims().rows() > 0 ? mv.dims().numel() / mv.dims().rows() : mv.dims().cols())
        : mv.dims().cols();
    R[I.a] = mv.indexGet2D(rowIds.data(), rowIds.count, nullptr, colDim, engine_.mr_);
    return false;
}

bool VM::execColGetSlow(const Instruction &I, Value *R,
                        CallFrame &frame, const Instruction *ip)
{
    const Value &mv = R[I.b];
    if ((mv.isHeapType(ValueType::COMPLEX) || mv.isHeapType(ValueType::COMPLEX_SINGLE)
         || mv.isHeapType(ValueType::SINGLE))
        && mv.heapDims().ndim() <= 2 && R[I.c].isDoubleScalar()) {
        const auto &hd = mv.heapDims();
        const keel::usize rows = hd.rows();
        const keel::usize cols = hd.cols();
        const keel::usize col  = Value::checkedScalarIndex(R[I.c].scalarVal());
        if (col >= cols)
            throw numkit::Error("Index exceeds array dimensions");
        R[I.a] = mv.makeSliceView(Dims(rows, 1u), col * rows, engine_.mr_);
        return false;
    }
    if (mv.isFuncHandle()) {
        frame.ip = ip;
        Value args[2] = {Value::fromString(":", engine_.mr_), R[I.c]};
        return execCallIndirectSpan(mv, I.a, args, 2, R, frame, ip);
    }
    if (mv.isObject()) {
        Value idxArgs[2] = {Value::fromString(":", engine_.mr_), R[I.c]};
        if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idxArgs, 2), frame, ip))
            return true;
        Value out;
        if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idxArgs, 2), 1,
                                     out, currentCallEnv())) {
            R[I.a] = keel::move(out);
            return false;
        }
    }
    keel::usize colDim = mv.dims().ndim() > 2
        ? (mv.dims().rows() > 0 ? mv.dims().numel() / mv.dims().rows() : mv.dims().cols())
        : mv.dims().cols();
    auto colIds = ResolvedSubscript::resolve(R[I.c], colDim, engine_.mr_);
    R[I.a] = mv.indexGet2D(nullptr, mv.dims().rows(), colIds.data(), colIds.count, engine_.mr_);
    return false;
}

bool VM::execIndexGetND(const Instruction &I, Value *R,
                        CallFrame &frame, const Instruction *ip)
{
    // a=dst, b=arr/cell, c=base, e=ndims
    keel::u16 base = I.c, ndims = I.e;
    const Value &mv = R[I.b];
    // OBJECT: a custom subsref controls indexing; otherwise the
    // builtin N-D path below (indexGet3D/indexGetND) handles it.
    if (mv.isObject()) {
        keel::Array<Value> idx(ndims);
        for (keel::u16 i = 0; i < ndims; ++i)
            idx[i] = R[base + i];
        // classdef subsref -> same-stack VM frame (pausable, P4)
        if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idx.data(), ndims),
                                  frame, ip))
            return true;
        Value out;
        if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idx.data(), ndims),
                                     1, out, currentCallEnv())) {
            R[I.a] = keel::move(out);
            return false;
        }
    }
    if (ndims == 3) {
        auto isColonSub = [](const Value &v) noexcept -> bool {
            return v.isChar() && v.numel() == 1u && v.charData()[0] == ':';
        };
        if (mv.hasHeap() && mv.heapDims().ndim() <= 3
            && !mv.isCell() && !mv.isStruct() && !mv.isString()
            && isColonSub(R[base]) && R[base + 2].isDoubleScalar()) {
            const auto &hd         = mv.heapDims();
            const keel::usize rows  = hd.rows();
            const keel::usize cols  = hd.cols();
            const keel::usize pages = hd.pages();
            const keel::usize page  = Value::checkedScalarIndex(R[base + 2].scalarVal());
            if (page >= pages)
                throw numkit::Error("Index exceeds array dimensions");
            if (R[base + 1].isDoubleScalar()) {
                const keel::usize col = Value::checkedScalarIndex(R[base + 1].scalarVal());
                if (col >= cols)
                    throw numkit::Error("Index exceeds array dimensions");
                R[I.a] = mv.makeSliceView(Dims(rows, 1u), hd.sub2ind(0u, col, page), engine_.mr_);
                return false;
            }
            if (isColonSub(R[base + 1])) {
                R[I.a] = mv.makeSliceView(Dims(rows, cols), hd.sub2ind(0u, 0u, page), engine_.mr_);
                return false;
            }
        }
        auto rowIds = ResolvedSubscript::resolve(R[base], mv.dims().rows(), engine_.mr_);
        auto colIds = ResolvedSubscript::resolve(R[base + 1], mv.dims().cols(), engine_.mr_);
        auto pageIds = ResolvedSubscript::resolve(R[base + 2], mv.dims().pages(), engine_.mr_);
        R[I.a] = mv.indexGet3D(rowIds.data(), rowIds.count,
                               colIds.data(), colIds.count,
                               pageIds.data(), pageIds.count,
                               engine_.mr_);
    } else {
        // ND read (>=4): pass nullptr for ':' axes via ResolvedSubscript.
        const keel::i32 nd = keel::as<keel::i32>(ndims);
        const keel::usize ndu = keel::as<keel::usize>(nd);
        keel::SmallArray<ResolvedSubscript, 8> subs(ndu, engine_.mr_);
        keel::SmallArray<const keel::usize *, 8> idxPtrs(ndu, engine_.mr_);
        keel::SmallArray<keel::usize, 8> idxCounts(ndu, engine_.mr_);
        for (keel::i32 i = 0; i < nd; ++i) {
            const keel::usize lim = (i < mv.dims().ndim()) ? mv.dims().dim(i) : 1;
            subs[keel::as<keel::usize>(i)] = ResolvedSubscript::resolve(R[base + i], lim, engine_.mr_);
            idxPtrs[keel::as<keel::usize>(i)] = subs[keel::as<keel::usize>(i)].data();
            idxCounts[keel::as<keel::usize>(i)] = subs[keel::as<keel::usize>(i)].count;
        }
        R[I.a] = mv.indexGetND(idxPtrs.data(), idxCounts.data(), nd,
                               engine_.mr_);
    }
    return false;
}

void VM::execIndexDeleteOp(const Instruction &I, Value *R)
{
    switch (I.op) {
    case OpCode::INDEX_DELETE: {
        // a=arr, b=idx
        auto indices = Value::resolveIndicesUnchecked(R[I.b]);
        R[I.a].indexDelete(indices.data(), indices.size(), engine_.mr_);
        break;
    }
    case OpCode::INDEX_DELETE_2D: {
        // a=arr, b=row, c=col
        keel::usize Rows = R[I.a].dims().rows(), Cols = R[I.a].dims().cols();
        auto rowIdx = Value::resolveIndices(R[I.b], Rows);
        auto colIdx = Value::resolveIndices(R[I.c], Cols);
        R[I.a].indexDelete2D(rowIdx.data(), rowIdx.size(),
                             colIdx.data(), colIdx.size(),
                             engine_.mr_);
        break;
    }
    case OpCode::INDEX_DELETE_ND: {
        // a=arr, b=base, c=ndims
        keel::u16 base = I.b, ndims = I.c;
        keel::Array<keel::Array<keel::usize>> perDim(ndims);
        keel::Array<const keel::usize *> perDimPtrs(ndims);
        keel::Array<keel::usize> perDimCount(ndims);
        const auto &srcDims = R[I.a].dims();
        const keel::i32 srcNd = srcDims.ndim();
        for (keel::u16 i = 0; i < ndims; ++i) {
            const keel::usize lim = (i < srcNd) ? srcDims.dim(i) : 1;
            perDim[i] = Value::resolveIndices(R[base + i], lim);
            perDimPtrs[i]  = perDim[i].data();
            perDimCount[i] = perDim[i].size();
        }
        R[I.a].indexDeleteND(perDimPtrs.data(), perDimCount.data(),
                             ndims, engine_.mr_);
        break;
    }
    default:
        break;
    }
}

void VM::execStructAndUpvalOp(const Instruction &I, Value *R,
                              CallFrame &frame, const BytecodeChunk &chunk)
{
    switch (I.op) {
    case OpCode::STRUCT_ELEM_FIELD_SET: {
        // a=obj (struct or object array, in/out), b=idxReg, c=valReg, d=nameIdx
        const keel::String &fname = chunk.strings[I.d];
        keel::usize idx = Value::checkedScalarIndex(R[I.b].toScalar());
        Value &obj = R[I.a];
        if (obj.isObject()) {
            engine_.objectElemPropSet(obj, idx, fname, R[I.c], currentCallEnv());
            break;
        }
        obj.growStructArrayTo(idx, engine_.allocator());
        obj.setField(idx, fname, R[I.c]);  // BUG #15
        break;
    }
    case OpCode::STRUCT_ELEM_GET_OR_CREATE: {
        // a=dst, b=obj (in/out), c=base, e=nargs — d(i...) as a 1x1
        // struct or object element (compound-lvalue container).
        Value &obj = R[I.b];
        const keel::i32 nargs = I.e;
        if (nargs <= 0 || nargs > Dims::kMaxRank)
            throw numkit::Error("Struct index rank exceeds maximum supported rank");
        keel::usize coords[Dims::kMaxRank];
        for (keel::i32 k = 0; k < nargs; ++k)
            coords[k] = Value::checkedScalarIndex(R[I.c + k].toScalar());
        if (obj.isObject()) {
            keel::usize linear = 0;
            if (nargs == 1) {
                linear = coords[0];
            } else {
                keel::usize stride = 1;
                for (keel::i32 k = 0; k < nargs; ++k) {
                    linear += coords[k] * stride;
                    stride *= obj.dims().dim(k);
                }
            }
            if (linear >= obj.objectCount())
                throw numkit::Error("Index exceeds object array bounds");
            R[I.a] = obj.objectSubArray(keel::ArrayRef<keel::usize>(&linear, 1), engine_.mr_);
            break;
        }
        if (obj.isUnset() || obj.isEmpty())
            obj = Value::structArray(0, 0, engine_.allocator());
        if (!obj.isStruct())
            throw numkit::Error("Indexed assignment on a non-struct value");
        keel::usize linear;
        if (nargs == 1) {
            linear = coords[0];
            obj.growStructArrayTo(linear, engine_.allocator());
        } else {
            linear = obj.growStructArrayND(coords, nargs, engine_.allocator());
        }
        R[I.a] = obj.elemAt(linear, engine_.mr_);  // 1x1 struct (empty if vacant)
        break;
    }
    case OpCode::STRUCT_ELEM_SET: {
        // a=obj (in/out), b=base, c=nargs, e=valReg — d(i...) = struct/object.
        Value &obj = R[I.a];
        const keel::i32 nargs = I.c;
        if (nargs <= 0 || nargs > Dims::kMaxRank)
            throw numkit::Error("Struct index rank exceeds maximum supported rank");
        keel::usize coords[Dims::kMaxRank];
        for (keel::i32 k = 0; k < nargs; ++k)
            coords[k] = Value::checkedScalarIndex(R[I.b + k].toScalar());
        if (obj.isObject()) {
            keel::usize linear = 0;
            if (nargs == 1) {
                linear = coords[0];
            } else {
                keel::usize stride = 1;
                for (keel::i32 k = 0; k < nargs; ++k) {
                    linear += coords[k] * stride;
                    stride *= obj.dims().dim(k);
                }
            }
            if (linear >= obj.objectCount())
                throw numkit::Error("Index exceeds object array bounds");
            if (!obj.objectIsHandle())
                obj.objectAssignLinear(keel::ArrayRef<keel::usize>(&linear, 1),
                                       R[I.e], R[I.e], engine_.mr_);
            break;
        }
        if (obj.isUnset() || obj.isEmpty())
            obj = Value::structArray(0, 0, engine_.allocator());
        if (!obj.isStruct())
            throw numkit::Error("Indexed assignment on a non-struct value");
        keel::usize linear;
        if (nargs == 1) {
            linear = coords[0];
            obj.growStructArrayTo(linear, engine_.allocator());
        } else {
            linear = obj.growStructArrayND(coords, nargs, engine_.allocator());
        }
        const Value &val = R[I.e];
        if (!val.isStruct())
            throw numkit::Error("Cannot assign a non-struct to a struct-array element");
        for (const auto &name : val.fieldNamesInOrder())
            obj.setField(linear, name, val.field(name));  // BUG #15 order
        break;
    }
    case OpCode::LVAL_UNSHARE_FIELD: {
        // a=childReg, b=objReg, c=isDyn(0/1), d=nameIdx, e=nameReg
        Value &obj = R[I.b];
        if (obj.isStruct() && !obj.isStructArray() && obj.heapRefCount() == 1
            && !R[I.a].isObject()) {
            keel::String fname = (I.c == 0) ? chunk.strings[I.d].clone() : R[I.e].toString();
            if (obj.hasField(fname)) {
                obj.field(fname) = Value();
                lvalDetaches_.push_back({frame.regBase + I.b, frame.regBase + I.a,
                                         LvalDetach::Kind::Field, keel::move(fname), 0});
            }
        }
        break;
    }
    case OpCode::LVAL_UNSHARE_CELL: {
        // a=childReg, b=cellReg, c=idxBase, e=nargs
        Value &cell = R[I.b];
        if (cell.isCell() && cell.heapRefCount() == 1 && !R[I.a].isObject()) {
            const keel::i32 nargs = I.e;
            if (nargs > 0 && nargs <= Dims::kMaxRank) {
                keel::usize linear = 0;
                if (nargs == 1) {
                    linear = Value::checkedScalarIndex(R[I.c].toScalar());
                } else {
                    const auto &d = cell.dims();
                    keel::usize stride = 1;
                    for (keel::i32 k = 0; k < nargs; ++k) {
                        keel::usize ck = Value::checkedScalarIndex(R[I.c + k].toScalar());
                        linear += ck * stride;
                        stride *= d.dim(k);
                    }
                }
                if (linear < cell.numel()) {
                    cell.cellAt(linear) = Value();
                    lvalDetaches_.push_back({frame.regBase + I.b, frame.regBase + I.a,
                                             LvalDetach::Kind::Cell, {}, linear});
                }
            }
        }
        break;
    }
    case OpCode::CLOSURE_MAKE: {
        keel::u16 base = I.b, count = I.c;
        Value fh = R[base];
        if (count > 1)
            fh.setFuncHandleCaptures(&R[base + 1], count - 1);
        R[I.a] = keel::move(fh);
        break;
    }
    case OpCode::UPVAL_NEW: {
        Value initVal = (I.b != kInvalidReg) ? R[I.b] : Value();
        Value boxVal = makeUpvalueBox(keel::move(initVal), engine_.mr_);
        if (!chunk.globalNames.empty() || !chunk.persistentNames.empty()) {
            if (UpvaluePayload *box = asUpvalueBox(boxVal)) {
                for (const auto &gname : chunk.globalNames) {
                    const keel::u16 *uv = chunk.upvalueBoxRegs.get(gname);
                    if (uv && *uv == I.a) {
                        box->globalEnv = engine_.globalsEnv_;
                        box->backingName = gname.clone();
                        if (!box->value.isUnset() && !box->value.isDeleted())
                            engine_.globalsEnv_->set(gname, box->value);
                        break;
                    }
                }
                if (!box->globalEnv) {
                    for (const auto &pname : chunk.persistentNames) {
                        const keel::u16 *uv = chunk.upvalueBoxRegs.get(pname);
                        if (uv && *uv == I.a) {
                            box->persistentBucket = engine_.persistentBucketPtr(chunk.name);
                            box->backingName = pname.clone();
                            if (!box->value.isUnset() && !box->value.isDeleted())
                                box->persistentBucket->put(pname.clone(), box->value);
                            break;
                        }
                    }
                }
            }
        }
        R[I.a] = keel::move(boxVal);
        break;
    }
    case OpCode::UPVAL_LOAD: {
        UpvaluePayload *box = asUpvalueBox(R[I.b]);
        Value v = box ? box->read() : Value();
        if (I.c == 0 && (v.isUnset() || v.isDeleted())) {
            throw numkit::Error(
                keel::format("Undefined function or variable '{}'", chunk.strings[I.d])
                    .c_str());
        }
        R[I.a] = keel::move(v);
        break;
    }
    case OpCode::UPVAL_STORE: {
        if (UpvaluePayload *box = asUpvalueBox(R[I.a]))
            box->write(R[I.b]);
        break;
    }
    default:
        break;
    }
}

void VM::execCallSuperCtor(const Instruction &I, Value *R, const BytecodeChunk &chunk)
{
    // obj = obj@Base(args): a=dst, b=objReg(seed), c=argBase,
    // d=baseNameIdx, e=nargs.
    const keel::String &base = chunk.strings[I.d];
    SplatArgs splat = splatCallArgs(R, I.c, I.e);
    const Value *argPtr = splat.data();
    keel::usize argN = splat.size();
    R[I.a] = engine_.superConstruct(base, R[I.b],
                                    keel::ArrayRef<Value>(argPtr, argN));
}

void VM::execCallSuperMethod(const Instruction &I, Value *R, const BytecodeChunk &chunk)
{
    // [outs] = method@Base(obj, args): a=outBase, b=argBase
    // (obj at [0]), c=nargs, d=idx of "Base>method", e=nout.
    // The receiver at [0] is an object (never a CSL), so the
    // splat below can only expand the trailing args
    // (bugs/closed/core/super-call-no-csl-splat).
    const keel::String &qual = chunk.strings[I.d];
    keel::usize gt = qual.find('>');
    keel::StringRef base = qual.substr(0, gt);
    keel::StringRef method = (gt == keel::kInvalidIndex) ? keel::StringRef{} : qual.substr(gt + 1);
    keel::u16 outBase = I.a, argBase = I.b, nout = I.e;
    SplatArgs splat = splatCallArgs(R, argBase, I.c);
    const Value *argPtr = splat.data();
    keel::usize argN = splat.size();
    auto results = engine_.superMethod(
        base, method, keel::ArrayRef<Value>(argPtr, argN),
        keel::max<keel::usize>(nout, 1));
    for (keel::u16 i = 0; i < nout; ++i)
        R[outBase + i] = (i < results.size()) ? keel::move(results[i]) : Value();
}

bool VM::execCallIndirectFlatten(const Instruction &I, Value *R,
                                 CallFrame &frame, const Instruction *ip)
{
    // f(c{:}) with a variable callee: flatten any CSL arg,
    // then the CALL_INDIRECT(_MULTI) dispatch over the
    // flattened span (bugs/closed/lang/handle-call-csl-splat).
    const keel::u16 fhReg = I.b, fargBase = I.c, fna = I.d;
    const keel::u16 fnout = I.e;
    bool anyCsl = false;
    for (keel::u16 i = 0; i < fna; ++i)
        if (R[fargBase + i].isCsl()) { anyCsl = true; break; }
    if (!anyCsl && fnout <= 1) {
        return execCallIndirectSpan(R[fhReg], I.a,
                                    fna ? &R[fargBase] : nullptr, fna,
                                    R, frame, ip);
    }
    if (!anyCsl) {
        return execCallIndirectMulti(I, R, frame, ip);
    }
    SplatArgs splat = splatCallArgs(R, fargBase, fna);
    const Value *ABf = splat.data();
    keel::usize nflat = splat.size();
    if (fnout <= 1) {
        return execCallIndirectSpan(R[fhReg], I.a, ABf, nflat, R, frame, ip);
    }
    // Multi-output flattened handle call: resolve + push a
    // MULTI frame over the flattened args (captures appended).
    if (!R[fhReg].isFuncHandle()) {
        throw numkit::Error(
            "VM: multi-output call of a value that is not a "
            "function handle");
    }
    return dispatchFuncHandle_(R[fhReg], ABf, nflat, I.a, fnout,
                               /*isMulti=*/true, R, frame, ip);
}

bool VM::execAssertDef(const Instruction &I, Value *&R, CallFrame &frame,
                       const Instruction *ip, const BytecodeChunk &chunk)
{
    const keel::String &nn = chunk.strings[I.d];
    if (!inReentrantEval_ && (nn == "nargin" || nn == "nargout"))
        throw numkit::Error(
            "You can only call nargin/nargout from within a function.");
    // When I.c == 0, R[I.a] may be deleted (explicitly cleared in this frame):
    // ASSERT_DEF for cleared vars still falls back to functions below.
    if (auto dynVal = lookupDynamicVar(chunk, frame, /*R=*/nullptr, nn, /*checkParentFunc=*/true)) {
        R[I.a] = keel::move(*dynVal);
        return false;
    }
    const keel::usize nout = I.e;
    auto resolved = engine_.resolveCallable(nn, currentCallEnv(),
                                            chunk.fileSubfuncs.get());
    if (resolved.kind == Engine::ResolvedCallable::Kind::UserFunc) {
        const BytecodeChunk *found = findCompiledFunc(resolved.userFunc->name);
        if (!found)
            found = engine_.ensureClassMethodChunk(*resolved.userFunc);
        frame.ip = ip + 1;
        pushCallFrame(*found, nullptr, 0, I.a, nout);
        return true;
    }
    if (resolved.kind == Engine::ResolvedCallable::Kind::External) {
        Value ob[1];
        keel::MutArrayRef<Value> os(ob, 1);
        CallContext ctx{&engine_, currentCallEnv()};
        (*resolved.extFunc)(keel::ArrayRef<Value>(nullptr, 0), nout, os, ctx);
        R = frames_.back().R;
        R[I.a] = keel::move(ob[0]);
        return false;
    }
    if (resolved.kind == Engine::ResolvedCallable::Kind::ClassCtor) {
        CallContext ctx{&engine_, currentCallEnv()};
        R[I.a] = engine_.constructChecked(resolved.builtinClass,
                                          keel::ArrayRef<Value>(nullptr, 0), ctx);
        R = frames_.back().R;
        return false;
    }
    throw numkit::Error(
        keel::format("Undefined function or variable '{}'", nn).c_str());
}

void VM::execClearDyn(const Instruction &I, Value *R,
                      CallFrame &frame, const BytecodeChunk &chunk)
{
    auto clearOneVar = [&](keel::StringRef varName) {
        for (const auto &[vn, reg] : chunk.varMap) {
            if (vn == varName && reg < chunk.numRegisters) {
                writeChunkVar(chunk, R, chunk.numRegisters, vn, reg, Value::deleted());
                break;
            }
        }
        if (frame.dynVars)
            frame.dynVars->remove(varName);
        if (frame.env)
            frame.env->remove(varName);
    };
    if (R[I.a].isCsl()) {
        const keel::usize n = R[I.a].cslCount();
        if (n == 0 && I.b <= 1) {
            for (const auto &[vn, reg] : chunk.varMap) {
                if (reg < chunk.numRegisters && engine_.isReservedName(vn) == 0)
                    writeChunkVar(chunk, R, chunk.numRegisters, vn, reg, Value::deleted());
            }
            if (frame.dynVars)
                frame.dynVars->clear();
            if (frame.env)
                frame.env->clearAll(/*keepImports=*/true);
        } else {
            for (keel::usize k = 0; k < n; ++k)
                clearOneVar(R[I.a].cslAt(k).toString());
        }
        return;
    }
    clearOneVar(R[I.a].toString());
}

void VM::execExistVar(const Instruction &I, Value *R,
                      CallFrame &frame, const BytecodeChunk &chunk)
{
    // a=dst, b=nameReg, c=filterReg (0 = no filter)
    const keel::StringRef varName = R[I.b].asStringRef();
    keel::StringRef filter;
    if (I.c != 0 && !R[I.c].isEmpty())
        filter = R[I.c].asStringRef();

    keel::f64 code = 0;

    auto hasLocalVar = [&]() -> bool {
        for (const auto &[vn, reg] : chunk.varMap) {
            if (vn == varName && reg < chunk.numRegisters) {
                Value rv = readChunkVar(chunk, R, chunk.numRegisters, vn, reg);
                if (!rv.isUnset() && !rv.isDeleted())
                    return true;
                if (rv.isDeleted())
                    return false;
                break;
            }
        }
        if (frame.dynVars) {
            if (const Value *dv = frame.dynVars->get(varName);
                dv && !dv->isUnset() && !dv->isDeleted())
                return true;
        }
        if (frame.env) {
            if (const Value *lv = frame.env->getLocal(varName);
                lv && !lv->isUnset() && !lv->isDeleted())
                return true;
        }
        return false;
    };

    auto delegateToExternal = [&]() -> bool {
        const ExternalFunc *fn =
            engine_.findExternal("exist", currentCallEnv());
        if (!fn)
            return false;
        Value argv[2] = {Value::fromString(varName, engine_.mr_),
                         Value::fromString(filter, engine_.mr_)};
        keel::ArrayRef<Value> as(argv, filter.empty() ? 1u : 2u);
        Value ob[1];
        CallContext ctx{&engine_, currentCallEnv()};
        (*fn)(as, 1, keel::MutArrayRef<Value>(ob, 1), ctx);
        if (ob[0].isScalar())
            code = ob[0].toScalar();
        return true;
    };

    if (filter.empty()) {
        if (hasLocalVar())
            code = 1;
        else if (engine_.findClass(varName) != nullptr)
            code = 8;
        else if (engine_.hasFunction(varName))
            code = 5;
        if (code == 0)
            delegateToExternal();
    } else if (filter == "var") {
        if (hasLocalVar())
            code = 1;
    } else if (filter == "builtin") {
        if (engine_.hasExternalFunction(varName))
            code = 5;
    } else if (filter == "class") {
        if (engine_.findClass(varName) != nullptr)
            code = 8;
        else
            delegateToExternal();
    } else if (filter == "file" || filter == "dir") {
        delegateToExternal();
    }

    R[I.a] = Value::scalar(code, engine_.mr_);
}

[[noreturn]] void VM::execThrowOp(const Instruction &I, const Value *R)
{
    // a = register containing error message (string or struct)
    if (R[I.a].isText())
        throw Error(R[I.a].asStringRef());
    if (R[I.a].isStruct()) {
        const keel::StringRef msg = R[I.a].hasField("message")
                                        ? R[I.a].field("message").asStringRef()
                                        : keel::StringRef("User error");
        const keel::StringRef id = R[I.a].hasField("identifier")
                                       ? R[I.a].field("identifier").asStringRef()
                                       : keel::StringRef{};
        throw Error(msg, 0, 0, "", "", id);
    }
    throw Error("User error");
}

} // namespace numkit
