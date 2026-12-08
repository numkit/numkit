// src/core/vm_helpers.cpp
// Extracted cold-path VM dispatch helpers: slow-path operators, object
// subsref/subsasgn frame pushers, named & indirect call dispatch, indirect
// indexing, and display/who/whos formatting.
#include <keel/array.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/math.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include "core/vm/vm.hpp"
#include <numkit/value/error.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/index.hpp>
#include <numkit/value/shape_ops.hpp>
#include "core/engine/engine_internal.hpp"
#include "core/vm/vm_internal.hpp"


namespace numkit {

namespace {

// Resolve one assignment subscript to 0-based indices for an object-array
// slice store: ':' expands to the whole current dimension; everything else
// (scalar / range / vector / logical) is grow-friendly (unchecked).
keel::Array<keel::usize> resolveStoreSubscript(const Value &s, keel::usize curDim)
{
    if (isColonChar(s)) {
        keel::Array<keel::usize> out;
        out.resize_uninit(curDim);
        keel::iota(out.begin(), out.end(), keel::usize{0});
        return out;
    }
    return Value::resolveIndicesUnchecked(s);
}

struct RegDestContinuation : VmContinuation
{
    keel::Arc<VmContinuation> inner;
    keel::Arc<Value> outBox;
    keel::usize targetRegOffset = 0;

    RegDestContinuation(keel::Arc<VmContinuation> in,
                        keel::Arc<Value> box,
                        keel::usize offset)
        : inner(keel::move(in))
        , outBox(keel::move(box))
        , targetRegOffset(offset)
    {}

    bool step(VM &vm, Value *prevResult,
              const keel::Arc<VmContinuation> &self) override
    {
        if (inner->step(vm, prevResult, self))
            return true;
        vm.writeRegAtOffset(targetRegOffset, keel::move(*outBox));
        return false;
    }
};

} // namespace

// ============================================================
// Extracted dispatch helpers
// ============================================================

// Opcode → reference-engine operator token (the form Engine's operator tables key on).
// Shared by the slow paths and the object-operator frame-push helpers so the
// mapping has a single source of truth.
static const char *binaryOpString(OpCode op)
{
    switch (op) {
    case OpCode::ADD:   return "+";
    case OpCode::SUB:   return "-";
    case OpCode::MUL:   return "*";
    case OpCode::RDIV:  return "/";
    case OpCode::LDIV:  return "\\";
    case OpCode::POW:   return "^";
    case OpCode::EMUL:  return ".*";
    case OpCode::ERDIV: return "./";
    case OpCode::ELDIV: return ".\\";
    case OpCode::EPOW:  return ".^";
    case OpCode::EQ:    return "==";
    case OpCode::NE:    return "~=";
    case OpCode::LT:    return "<";
    case OpCode::GT:    return ">";
    case OpCode::LE:    return "<=";
    case OpCode::GE:    return ">=";
    case OpCode::AND:   return "&";
    case OpCode::OR:    return "|";
    default:            return nullptr;
    }
}

static const char *unaryOpString(OpCode op)
{
    switch (op) {
    case OpCode::NEG:        return "-";
    case OpCode::NOT:        return "~";
    case OpCode::CTRANSPOSE: return "'";
    case OpCode::TRANSPOSE:  return ".'";
    default:                 return nullptr;
    }
}

Value VM::binarySlowPath(OpCode op, const Value &lhs, const Value &rhs)
{
    const char *opStr = binaryOpString(op);
    // OBJECT operator overloading: dispatch to the dominant object's class
    // `ops` before the numeric builtin path (throws if no overload).
    if (opStr && (lhs.isObject() || rhs.isObject())) {
        Value out;
        if (engine_.tryObjectBinaryOp(opStr, lhs, rhs, currentCallEnv(), out))
            return out;
    }
    if (opStr) {
        if (const auto *fn = engine_.binaryOps_.get(opStr))
            return (*fn)(lhs, rhs);
    }
    throw numkit::Error("VM: unsupported binary op");
}

Value VM::unarySlowPath(OpCode op, const Value &operand)
{
    const char *opStr = unaryOpString(op);
    // OBJECT unary operator overloading — before the numeric builtin path.
    if (opStr && operand.isObject()) {
        Value out;
        if (engine_.tryObjectUnaryOp(opStr, operand, currentCallEnv(), out))
            return out;
    }
    if (opStr) {
        if (const auto *fn = engine_.unaryOps_.get(opStr))
            return (*fn)(operand);
    }
    throw numkit::Error("VM: unsupported unary op");
}

bool VM::tryBinaryOpFrame(keel::u16 dst, OpCode op, keel::u16 lhsReg, keel::u16 rhsReg,
                          CallFrame &frame, const Instruction *ip)
{
    Value *R = frame.R;
    if (!R[lhsReg].isObject() && !R[rhsReg].isObject())
        return false; // numeric fast path — no object operand
    const char *opStr = binaryOpString(op);
    if (!opStr)
        return false;
    keel::String ownerClass;
    const BytecodeChunk *cc =
        engine_.resolveBinaryOpChunk(opStr, R[lhsReg], R[rhsReg], ownerClass);
    if (!cc)
        return false; // no user overload / uncompilable → caller's slow path
    Value argbuf[2] = {R[lhsReg], R[rhsReg]}; // operator params ARE the operands
    frame.ip = ip + 1;
    pushCallFrame(*cc, argbuf, 2, dst, 1, false, 0, 0, ownerClass, /*isCtor=*/false);
    return true;
}

bool VM::tryUnaryOpFrame(keel::u16 dst, OpCode op, keel::u16 operandReg,
                         CallFrame &frame, const Instruction *ip)
{
    Value *R = frame.R;
    if (!R[operandReg].isObject())
        return false;
    const char *opStr = unaryOpString(op);
    if (!opStr)
        return false;
    keel::String ownerClass;
    const BytecodeChunk *cc = engine_.resolveUnaryOpChunk(opStr, R[operandReg], ownerClass);
    if (!cc)
        return false;
    Value argbuf[1] = {R[operandReg]};
    frame.ip = ip + 1;
    pushCallFrame(*cc, argbuf, 1, dst, 1, false, 0, 0, ownerClass, /*isCtor=*/false);
    return true;
}

bool VM::tryObjectSubsrefFrame(keel::u16 dst, keel::u16 selfReg, keel::ArrayRef<Value> idx,
                               CallFrame &frame, const Instruction *ip)
{
    Value *R = frame.R;
    if (!R[selfReg].isObject())
        return false;
    return tryObjectSubsrefFrameObj(R[selfReg], dst, idx, frame, ip);
}

bool VM::tryObjectSubsrefFrameObj(const Value &self, keel::u16 dst, keel::ArrayRef<Value> idx,
                                  CallFrame &frame, const Instruction *ip)
{
    if (!self.isObject())
        return false;
    keel::String ownerClass;
    keel::Array<Value> args;
    const BytecodeChunk *cc = engine_.resolveSubsrefChunk(self, idx, ownerClass, args);
    if (!cc)
        return false;
    frame.ip = ip + 1;
    pushCallFrame(*cc, args.data(), args.size(), dst, 1, false, 0, 0,
                  ownerClass, /*isCtor=*/false);
    return true;
}

bool VM::tryObjectSubsasgnFrame(keel::u16 objReg, keel::ArrayRef<Value> idxAndVal,
                                CallFrame &frame, const Instruction *ip)
{
    Value *R = frame.R;
    if (!R[objReg].isObject())
        return false;
    keel::String ownerClass;
    keel::Array<Value> args;
    const BytecodeChunk *cc = engine_.resolveSubsasgnChunk(R[objReg], idxAndVal, ownerClass, args);
    if (!cc)
        return false;
    // subsasgn returns the modified object → write back into the object register
    // (value class); a handle mutates shared state and returns itself.
    frame.ip = ip + 1;
    pushCallFrame(*cc, args.data(), args.size(), objReg, 1, false, 0, 0,
                  ownerClass, /*isCtor=*/false);
    return true;
}

bool VM::execIndexSet1DSlow(const Instruction &I, Value *R,
                            CallFrame &frame, const Instruction *ip)
{
    const Value &ix = R[I.b];
    if (ix.isObject()) {
        Value out;
        if (engine_.tryObjectSubscriptAssign(keel::ArrayRef<Value>(&ix, 1),
                                             R[I.c], currentCallEnv(), out)) {
            R[I.a] = keel::move(out);
            return false;
        }
    }
    if (R[I.a].isObject()) {
        Value sargs[2] = {ix, R[I.c]};
        if (tryObjectSubsasgnFrame(I.a, keel::ArrayRef<Value>(sargs, 2), frame, ip))
            return true;
        if (engine_.tryObjectSubsasgn(R[I.a], keel::ArrayRef<Value>(sargs, 2), currentCallEnv()))
            return false;
    }
    if (engine_.prepareObjectArrayStore(R[I.a], R[I.c])) {
        Value &dst = R[I.a];
        keel::Array<keel::usize> pos = resolveStoreSubscript(ix, dst.objectCount());
        engine_.objectStoreSlice(
            dst, keel::ArrayRef<keel::Array<keel::usize>>(&pos, 1),
            R[I.c], currentCallEnv());
        return false;
    }
    if (R[I.a].isObject())
        throw numkit::Error(
            keel::format("'()' assignment is not defined for class '{}'",
                         R[I.a].objectClassNameRef())
                .c_str());

    if (ix.isDoubleScalar()) {
        keel::usize i = Value::checkedScalarIndex(ix.scalarVal());
        Value &dst = R[I.a];
        const Value &rhs = R[I.c];
        if (rhs.isStruct() && (dst.isUnset() || dst.isEmpty() || dst.isStruct())) {
            if (dst.isUnset() || dst.isEmpty())
                dst = Value::structArray(0, 0, engine_.mr_);
            dst.growStructArrayTo(i, engine_.mr_);
            for (const auto &name : rhs.fieldNamesInOrder())
                dst.setField(i, name, rhs.field(name));
            return false;
        }
        if ((rhs.isDoubleScalar() || (rhs.isScalar() && rhs.isNumeric() && !rhs.isComplex()))
            && i == dst.numel()
            && dst.heapRefCount() == 1
            && (dst.isEmpty() || (dst.isHeapDouble() && dst.dims().rows() == 1))) {
            dst.appendScalar(rhs.toScalar(), engine_.mr_);
            return false;
        }
        if ((dst.isUnset() || dst.isDeleted()) && rhs.isCell())
            dst = Value::cell(0, 0, engine_.mr_);
        if (rhs.isScalar() && (dst.isEmpty() || dst.isScalar() || i >= dst.numel()))
            dst.ensureSize(i, engine_.mr_);
        dst.elemSet(i, rhs);
        return false;
    }

    if (isColonChar(ix)) {
        Value &dst = R[I.a];
        Value &rhs = R[I.c];
        const keel::usize n = dst.numel();
        const bool sameCount = (rhs.numel() == n);

        if (sameCount
            && dst.hasHeap() && rhs.hasHeap()
            && dst.heapRefCount() == 1 && rhs.heapRefCount() == 1
            && dst.type() == rhs.type()
            && (dst.type() == ValueType::DOUBLE || dst.type() == ValueType::COMPLEX
                || dst.type() == ValueType::SINGLE || dst.type() == ValueType::LOGICAL
                || dst.type() == ValueType::CHAR
                || dst.type() == ValueType::INT8 || dst.type() == ValueType::INT16
                || dst.type() == ValueType::INT32 || dst.type() == ValueType::INT64
                || dst.type() == ValueType::UINT8 || dst.type() == ValueType::UINT16
                || dst.type() == ValueType::UINT32 || dst.type() == ValueType::UINT64)
            && dst.isSingleComplex() == rhs.isSingleComplex()) {
            dst.swapHeapBufferUnchecked(rhs);
            return false;
        }
        dst.indexSet(nullptr, n, rhs);
        return false;
    }

    R[I.a].indexSet1D(ix, R[I.c], engine_.mr_);
    return false;
}

bool VM::execIndexSet2DSlow(const Instruction &I, Value *R,
                            CallFrame &frame, const Instruction *ip)
{
    return execIndexSet2DValues(I.a, R[I.b], R[I.c], R[I.e], R, frame, ip);
}

bool VM::execIndexSet2DValues(keel::u16 dstReg, const Value &ri, const Value &ci,
                              const Value &val, Value *R,
                              CallFrame &frame, const Instruction *ip)
{
    if (ri.isObject() || ci.isObject()) {
        Value idxArgs[2] = {ri, ci};
        Value out;
        if (engine_.tryObjectSubscriptAssign(keel::ArrayRef<Value>(idxArgs, 2),
                                             val, currentCallEnv(), out)) {
            R[dstReg] = keel::move(out);
            return false;
        }
    }
    if (R[dstReg].isObject()) {
        Value sargs[3] = {ri, ci, val};
        if (tryObjectSubsasgnFrame(dstReg, keel::ArrayRef<Value>(sargs, 3), frame, ip))
            return true;
        if (engine_.tryObjectSubsasgn(R[dstReg], keel::ArrayRef<Value>(sargs, 3), currentCallEnv()))
            return false;
    }
    if (engine_.prepareObjectArrayStore(R[dstReg], val)) {
        Value &dst = R[dstReg];
        const keel::usize rDim = (dst.isObject() && dst.objectCount() > 0)
                                ? dst.dims().rows() : val.dims().rows();
        const keel::usize cDim = (dst.isObject() && dst.objectCount() > 0)
                                ? dst.dims().cols() : val.numel();
        keel::Array<keel::usize> perDim[2] = {
            resolveStoreSubscript(ri, rDim),
            resolveStoreSubscript(ci, cDim)};
        engine_.objectStoreSlice(
            dst, keel::ArrayRef<keel::Array<keel::usize>>(perDim, 2),
            val, currentCallEnv());
        return false;
    }
    if (R[dstReg].isObject())
        throw numkit::Error(
            keel::format("'()' assignment is not defined for class '{}'",
                         R[dstReg].objectClassNameRef())
                .c_str());

    auto rowIds = ResolvedSubscript::resolveUnchecked(ri, engine_.mr_);
    auto colIds = ResolvedSubscript::resolveUnchecked(ci, engine_.mr_);
    bool riIsColon = rowIds.isColon;
    bool ciIsColon = colIds.isColon;

    const keel::usize curRows = R[dstReg].dims().rows();
    const keel::usize curColDim = R[dstReg].dims().ndim() > 2
        ? (curRows > 0 ? R[dstReg].dims().numel() / curRows : R[dstReg].dims().cols())
        : R[dstReg].dims().cols();

    keel::usize maxR = rowIds.maxPlusOne(curRows);
    keel::usize maxC = colIds.maxPlusOne(curColDim);
    if (R[dstReg].isEmpty()) {
        if (riIsColon && ciIsColon) {
            maxR = val.dims().rows();
            maxC = val.dims().cols();
        } else if (riIsColon) {
            maxR = (colIds.count == 1) ? val.numel() : val.dims().rows();
        } else if (ciIsColon) {
            maxC = (rowIds.count == 1) ? val.numel() : val.dims().cols();
        }
    }
    if (maxR > curRows || maxC > curColDim) {
        const keel::usize propR = keel::max(curRows, maxR);
        const keel::usize propC = keel::max(curColDim, maxC);
        const keel::usize targetCnt =
            (riIsColon ? propR : rowIds.count) * (ciIsColon ? propC : colIds.count);
        if (val.isScalar() || val.numel() == targetCnt) {
            if ((R[dstReg].isUnset() || R[dstReg].isDeleted()) && val.isCell())
                R[dstReg] = Value::cell(0, 0, engine_.mr_);
            R[dstReg].resize(maxR, maxC, engine_.mr_);
        }
    }

    const keel::usize finalRows = R[dstReg].dims().rows();
    const keel::usize finalColDim = R[dstReg].dims().ndim() > 2
        ? (finalRows > 0 ? R[dstReg].dims().numel() / finalRows : R[dstReg].dims().cols())
        : R[dstReg].dims().cols();

    R[dstReg].indexSet2D(rowIds.data(),
                         riIsColon ? finalRows : rowIds.count,
                         colIds.data(),
                         ciIsColon ? finalColDim : colIds.count, val);
    return false;
}

bool VM::execIndexSetND(const Instruction &I, Value *R,
                        CallFrame &frame, const Instruction *ip)
{
    keel::u16 base = I.b, ndims = I.c;
    {
        bool anyObj = false;
        for (keel::u16 i = 0; i < ndims; ++i) {
            if (R[base + i].isObject()) {
                anyObj = true;
                break;
            }
        }
        if (anyObj) {
            Value out;
            if (engine_.tryObjectSubscriptAssign(keel::ArrayRef<Value>(&R[base], ndims),
                                                 R[I.e], currentCallEnv(), out)) {
                R[I.a] = keel::move(out);
                return false;
            }
        }
    }
    if (R[I.a].isObject()) {
        keel::Array<Value> sargs;
        sargs.reserve(ndims + 1);
        for (keel::u16 i = 0; i < ndims; ++i)
            sargs.push_back(R[base + i]);
        sargs.push_back(R[I.e]);
        if (tryObjectSubsasgnFrame(I.a, sargs.as_ref(), frame, ip))
            return true;
        if (engine_.tryObjectSubsasgn(R[I.a], sargs.as_ref(), currentCallEnv()))
            return false;
    }
    if (engine_.prepareObjectArrayStore(R[I.a], R[I.e])) {
        Value &dst = R[I.a];
        const Value &val = R[I.e];
        keel::Array<keel::Array<keel::usize>> perDim;
        perDim.resize(ndims);
        for (keel::u16 i = 0; i < ndims; ++i) {
            keel::usize curDim =
                dst.isObject()
                    ? (i < dst.dims().ndim() ? dst.dims().dim(i) : 1)
                    : 0;
            perDim[i] = resolveStoreSubscript(R[base + i], curDim);
        }
        engine_.objectStoreSlice(dst, perDim, val, currentCallEnv());
        return false;
    }
    if (R[I.a].isObject())
        throw numkit::Error(
            keel::format("'()' assignment is not defined for class '{}'",
                         R[I.a].objectClassNameRef())
                .c_str());

    if (ndims == 3) {
        auto rowIds = ResolvedSubscript::resolveUnchecked(R[base], engine_.mr_);
        auto colIds = ResolvedSubscript::resolveUnchecked(R[base + 1], engine_.mr_);
        auto pageIds = ResolvedSubscript::resolveUnchecked(R[base + 2], engine_.mr_);
        bool riColon = rowIds.isColon;
        bool ciColon = colIds.isColon;
        bool piColon = pageIds.isColon;

        const Value &val = R[I.e];
        keel::usize need3[3] = {
            rowIds.maxPlusOne(R[I.a].dims().rows()),
            colIds.maxPlusOne(R[I.a].dims().cols()),
            pageIds.maxPlusOne(R[I.a].dims().pages())
        };
        const bool colons3[3] = {riColon, ciColon, piColon};
        const keel::usize counts3[3] = {rowIds.count, colIds.count, pageIds.count};
        inferEmptyColonDims(R[I.a].dims(), R[I.a].isEmpty(),
                            val.dims(), val.isScalar(), val.isEmpty(),
                            colons3, counts3, 3, need3);
        if (need3[0] > R[I.a].dims().rows() || need3[1] > R[I.a].dims().cols()
            || need3[2] > R[I.a].dims().pages()) {
            if ((R[I.a].isUnset() || R[I.a].isDeleted()) && val.isCell())
                R[I.a] = Value::cell(0, 0, engine_.mr_);
            R[I.a].resize3d(need3[0], need3[1], need3[2], engine_.mr_);
        }

        R[I.a].indexSet3D(rowIds.data(),
                          riColon ? R[I.a].dims().rows() : rowIds.count,
                          colIds.data(),
                          ciColon ? R[I.a].dims().cols() : colIds.count,
                          pageIds.data(),
                          piColon ? R[I.a].dims().pages() : pageIds.count,
                          val);
        return false;
    }

    const keel::i32 nd = keel::as<keel::i32>(ndims);
    const keel::usize ndu = keel::as<keel::usize>(nd);
    const Value &val = R[I.e];
    keel::SmallArray<ResolvedSubscript, 8> subs(ndu, engine_.mr_);
    keel::SmallArray<bool, 8> isColonAxis(ndu, false, engine_.mr_);
    keel::SmallArray<keel::usize, 8> nonColonCounts(ndu, keel::usize{0}, engine_.mr_);
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::usize ui = keel::as<keel::usize>(i);
        subs[ui] = ResolvedSubscript::resolveUnchecked(R[base + i], engine_.mr_);
        isColonAxis[ui] = subs[ui].isColon;
        nonColonCounts[ui] = subs[ui].count;
    }

    const keel::i32 curNd = R[I.a].dims().ndim();
    const keel::i32 newNd = keel::max(nd, curNd);
    keel::SmallArray<keel::usize, 8> need(keel::as<keel::usize>(newNd), keel::usize{1}, engine_.mr_);
    for (keel::i32 i = 0; i < newNd; ++i)
        need[keel::as<keel::usize>(i)] = (i < curNd) ? R[I.a].dims().dim(i) : 1;
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::usize ui = keel::as<keel::usize>(i);
        need[ui] = subs[ui].maxPlusOne(need[ui]);
    }
    inferEmptyColonDims(R[I.a].dims(), R[I.a].isEmpty(),
                        val.dims(), val.isScalar(), val.isEmpty(),
                        isColonAxis.data(), nonColonCounts.data(), nd, need.data());

    keel::usize targetCnt = 1;
    for (keel::i32 i = 0; i < nd; ++i) {
        const auto &s = subs[keel::as<keel::usize>(i)];
        targetCnt *= s.isColon ? need[keel::as<keel::usize>(i)] : s.count;
    }
    if (!val.isScalar() && val.numel() != targetCnt)
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");

    bool grow = (newNd > curNd);
    for (keel::i32 i = 0; i < curNd && !grow; ++i)
        if (need[keel::as<keel::usize>(i)] > R[I.a].dims().dim(i)) grow = true;
    if (grow) {
        if ((R[I.a].isUnset() || R[I.a].isDeleted()) && val.isCell())
            R[I.a] = Value::cell(0, 0, engine_.mr_);
        R[I.a].resizeND(need.data(), newNd, engine_.mr_);
    }

    keel::SmallArray<const keel::usize *, 8> idxPtrs(ndu, engine_.mr_);
    keel::SmallArray<keel::usize, 8> idxCounts(ndu, engine_.mr_);
    const keel::i32 finalNd = R[I.a].dims().ndim();
    for (keel::i32 i = 0; i < nd; ++i) {
        const auto &s = subs[keel::as<keel::usize>(i)];
        const keel::usize lim = (i < finalNd) ? R[I.a].dims().dim(i) : 1;
        idxPtrs[keel::as<keel::usize>(i)] = s.data();
        idxCounts[keel::as<keel::usize>(i)] = s.isColon ? lim : s.count;
    }
    R[I.a].indexSetND(idxPtrs.data(), idxCounts.data(), nd, val, engine_.mr_);
    return false;
}

bool VM::execFieldGet(keel::u16 dstReg, keel::u16 objReg, keel::StringRef fname,
                      Value *R, CallFrame &frame, const Instruction *ip)
{
    if (R[objReg].isObject()) {
        if (!isDeletedHandleAllowedMethod(fname))
            ensureValidHandleObject(R[objReg]);
        const keel::StringRef cn = R[objReg].objectClassNameRef();
        if (const UserFunction *g = engine_.classGetter(cn, fname)) {
            if (const BytecodeChunk *gc = engine_.ensureClassMethodChunk(*g)) {
                engine_.enforcePropGetAccess(cn, fname);
                Value selfBuf = R[objReg];
                frame.ip = ip + 1;
                pushCallFrame(*gc, &selfBuf, 1, dstReg, 1, false, 0, 0, cn, /*isCtor=*/false);
                return true;
            }
        }
        R[dstReg] = engine_.objectPropGet(R[objReg], fname, currentCallEnv());
        return false;
    }
    if (!R[objReg].isStruct())
        throw numkit::Error("Dot indexing requires a struct");
    if (R[objReg].isStructArray() || R[objReg].numel() == 0) {
        keel::usize n = R[objReg].numel();
        if (n == 0 && !R[objReg].hasField(fname))
            throw numkit::Error(
                keel::format("Reference to non-existent field '{}'", fname).c_str());
        Value csl = Value::csl(n, engine_.mr_);
        for (keel::usize i = 0; i < n; ++i) {
            const auto &m = R[objReg].structArrayElem(i);
            const Value *vp = m.get(fname);
            if (!vp)
                throw numkit::Error(
                    keel::format("Reference to non-existent field '{}'", fname).c_str());
            csl.cslAt(i) = *vp;
        }
        R[dstReg] = keel::move(csl);
        return false;
    }
    if (!R[objReg].hasField(fname))
        throw numkit::Error(
            keel::format("Reference to non-existent field '{}'", fname).c_str());
    R[dstReg] = R[objReg].field(fname);
    return false;
}

void VM::execFieldGetOrCreate(keel::u16 dstReg, keel::u16 objReg, keel::StringRef fname,
                              Value *R)
{
    if (R[objReg].isObject()) {
        const BuiltinClass *cls = engine_.findClass(R[objReg].objectClassNameRef());
        if (cls && cls->propGet) {
            CallContext ctx{&engine_, currentCallEnv()};
            Value out;
            if (cls->propGet(R[objReg], fname, out, ctx)) {
                R[dstReg] = keel::move(out);
                return;
            }
        }
        throw numkit::Error(
            keel::format("No appropriate property '{}' for class '{}'",
                         fname, R[objReg].objectClassNameRef())
                .c_str());
    }
    if (R[objReg].isEmpty())
        R[objReg] = Value::structure();
    if (!R[objReg].isStruct())
        throw numkit::Error("Dot indexing requires a struct");
    R[dstReg] = R[objReg].field(fname);
}

bool VM::execFieldSet(keel::u16 objReg, keel::u16 valReg, keel::StringRef fname,
                      Value *R, CallFrame &frame, const Instruction *ip)
{
    if (R[objReg].isObject()) {
        ensureValidHandleObject(R[objReg]);
        const keel::StringRef cn = R[objReg].objectClassNameRef();
        if (const UserFunction *s = engine_.classSetter(cn, fname)) {
            if (const BytecodeChunk *sc = engine_.ensureClassMethodChunk(*s)) {
                engine_.enforcePropSetAccess(cn, fname);
                Value argbuf[2] = {R[objReg], R[valReg]};
                if (!s->returns.empty()) {
                    frame.ip = ip + 1;
                    pushCallFrame(*sc, argbuf, 2, objReg, 1, false, 0, 0, cn, /*isCtor=*/false);
                    return true;
                }
                callReentrant(*sc, keel::ArrayRef<Value>(argbuf, 2), 1, cn, /*isCtor=*/false);
                return false;
            }
        }
        engine_.objectPropSet(R[objReg], fname, R[valReg], currentCallEnv());
        return false;
    }
    if (R[objReg].isEmpty())
        R[objReg] = Value::structure();
    if (!R[objReg].isStruct())
        throw numkit::Error("Dot indexing requires a struct");
    if (R[objReg].isStructArray()) {
        R[objReg].setFieldAll(fname, R[valReg]);
    } else if (!lvalDetaches_.empty()
               && lvalDetaches_.back().kind == LvalDetach::Kind::Field
               && lvalDetaches_.back().containerRegAbs == frame.regBase + objReg
               && lvalDetaches_.back().valRegAbs == frame.regBase + valReg
               && lvalDetaches_.back().fieldName == fname) {
        lvalDetaches_.pop_back();
        R[objReg].field(fname) = keel::move(R[valReg]);
    } else {
        R[objReg].field(fname) = R[valReg];
    }
    return false;
}

bool VM::execCallMethod(const Instruction &I, Value *R,
                        CallFrame &frame, const Instruction *ip)
{
    const BytecodeChunk &chunk = *frame.chunk;
    const keel::String &mname = chunk.strings[I.d];
    const Value &obj = R[I.b];
    SplatArgs splat = splatCallArgs(R, I.c, I.e);
    const Value *argPtr = splat.data();
    keel::usize argN = splat.size();
    if (obj.isObject()) {
        if (!isDeletedHandleAllowedMethod(mname))
            ensureValidHandleObject(obj);
        const BuiltinClass *cls = engine_.findClass(obj.objectClassNameRef());
        if (cls) {
            if (const auto *mfp = cls->methodFns.get(mname)) {
                const BytecodeChunk *mc = engine_.ensureClassMethodChunk(**mfp);
                if (mc) {
                    engine_.enforceMethodAccess(obj.objectClassNameRef(), mname);
                    keel::Array<Value> frameArgs;
                    frameArgs.reserve(argN + 1);
                    frameArgs.push_back(obj);
                    for (keel::usize k = 0; k < argN; ++k)
                        frameArgs.push_back(argPtr[k]);
                    frame.ip = ip + 1;
                    pushCallFrame(*mc, frameArgs.data(), frameArgs.size(), I.a, 1, false,
                                  0, 0, (*mfp)->ownerClass, false);
                    return true;
                }
            }
            if (const auto *mfn = cls->methods.get(mname)) {
                Value self = obj;
                keel::ArrayRef<Value> args(argPtr, argN);
                Value out[1];
                CallContext ctx{&engine_, currentCallEnv()};
                (*mfn)(self, args, 1, keel::MutArrayRef<Value>(out, 1), ctx);
                R[I.a] = keel::move(out[0]);
                return false;
            }
        }
        Value out;
        CallContext ctx{&engine_, currentCallEnv()};
        if (!cls || !cls->propGet || !cls->propGet(obj, mname, out, ctx))
            throw numkit::Error(
                keel::format("No appropriate property '{}' for class '{}'",
                             mname, obj.objectClassNameRef())
                    .c_str());
        return execCallIndirectSpan(out, I.a, argPtr, argN, R, frame, ip);
    }
    if (!obj.isStruct())
        throw numkit::Error("Dot indexing requires a struct");
    if (!obj.hasField(mname))
        throw numkit::Error(
            keel::format("Reference to non-existent field '{}'", mname).c_str());
    Value fv = obj.field(mname);
    return execCallIndirectSpan(fv, I.a, argPtr, argN, R, frame, ip);
}

bool VM::execCallMethodMulti(const Instruction &I, Value *R,
                             CallFrame &frame, const Instruction *ip)
{
    const BytecodeChunk &chunk = *frame.chunk;
    keel::u16 outBase = I.a, objReg = I.b, argBase = I.c;
    keel::u16 na = I.e;
    keel::u16 nout = I.f;
    const keel::String &mname = chunk.strings[I.d];
    Value &obj = R[objReg];
    if (!obj.isObject())
        throw numkit::Error(
            keel::format("Dot-indexing multi-output requires an object; '{}' is not a method of a {}",
                         mname, mtypeName(obj.type()))
                .c_str());
    if (!isDeletedHandleAllowedMethod(mname))
        ensureValidHandleObject(obj);
    SplatArgs splat = splatCallArgs(R, argBase, na);
    const Value *argPtr = splat.data();
    keel::usize argN = splat.size();
    const BuiltinClass *cls = engine_.findClass(obj.objectClassNameRef());
    if (cls) {
        if (const auto *mfp = cls->methodFns.get(mname)) {
            const BytecodeChunk *mc = engine_.ensureClassMethodChunk(**mfp);
            if (mc) {
                engine_.enforceMethodAccess(obj.objectClassNameRef(), mname);
                keel::Array<Value> frameArgs;
                frameArgs.reserve(argN + 1);
                frameArgs.push_back(obj);
                for (keel::usize k = 0; k < argN; ++k)
                    frameArgs.push_back(argPtr[k]);
                frame.ip = ip + 1;
                returnBuf_.clear();
                pushCallFrame(*mc, frameArgs.data(), frameArgs.size(), 0, nout, true,
                              outBase, nout, (*mfp)->ownerClass, false);
                return true;
            }
        }
    }
    const ObjectMethod *mfn = cls ? cls->methods.get(mname) : nullptr;
    if (!mfn)
        throw numkit::Error(
            keel::format("No appropriate method '{}' for class '{}'",
                         mname, obj.objectClassNameRef())
                .c_str());
    Value self = obj;
    keel::ArrayRef<Value> args(argPtr, argN);
    keel::Array<Value> outBuf(nout);
    CallContext ctx{&engine_, currentCallEnv()};
    (*mfn)(self, args, nout, keel::MutArrayRef<Value>(outBuf.data(), nout), ctx);
    for (keel::u16 i = 0; i < nout; ++i)
        if (outBuf[i].isUnset())
            throw numkit::Error("Too many output arguments.");
    for (keel::usize i = 0; i < nout; ++i)
        R[outBase + i] = keel::move(outBuf[i]);
    return false;
}


} // namespace numkit
