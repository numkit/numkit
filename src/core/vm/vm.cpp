// src/vm.cpp
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/thread_pool.h>
#include <keel/utf8.h>
#include "core/vm/vm.hpp"
#include <numkit/value/error.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/index.hpp>
#include <numkit/builtin/ops.hpp>

#include "core/vm/vm_internal.hpp"

namespace numkit {

static keel::f64 colonScalar(const Value &v, keel::Allocator *alloc)
{
    if (v.numel() > 1 && v.isNumeric()) {
        if (v.type() == ValueType::DOUBLE)
            return v.doubleData()[0];
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        return v.viewDouble(scratch)[0];
    }
    return v.toScalar();
}


ExecStatus VM::dispatchLoop()
{
enter_frame:
    if (frames_.empty())
        return ExecStatus::Completed;

    {
        CallFrame &frame = frames_.back();
        const Instruction *ip = frame.ip;
        const BytecodeChunk &chunk = *frame.chunk;
        const Instruction *end = chunk.code.data() + chunk.code.size();
        auto *R = frame.R;
        auto &resolvedFuncs = chunkCallCache_.get_or_insert(frame.chunk);

    try {
        auto *dbgCtl = debugCtl(); // hoist out of hot loop
        while (ip < end) {
            // ── Debug hook: check for line change, breakpoints ──
            if (dbgCtl) {
                keel::usize idx = keel::as<keel::usize>(ip - chunk.code.data());
                if (idx < chunk.sourceMap.size()) {
                    auto &loc = chunk.sourceMap[idx];
                    if (loc.line > 0) {
                        if (auto *f = dbgCtl->currentFrame())
                            f->registers = R;
                        if (!dbgCtl->checkLine(loc.line, loc.col, callDepth())) {
                            frame.ip = ip;
                            return ExecStatus::Paused;
                        }
                    }
                }
            }

            const Instruction &I = *ip;

            switch (I.op) {
            // ── Data movement ────────────────────────────────────
            case OpCode::LOAD_CONST: {
                const Value &cv = chunk.constants[I.d];
                if (cv.isDoubleScalar()) {
                    if (R[I.a].isDoubleScalar())
                        R[I.a].setScalarFast(cv.scalarVal());
                    else
                        R[I.a].setScalarVal(cv.scalarVal());
                } else {
                    R[I.a] = cv;
                }
                break;
            }
            case OpCode::LOAD_EMPTY:
                R[I.a] = Value::matrix(0, 0, ValueType::DOUBLE, engine_.mr_);
                break;
            case OpCode::LOAD_STRING:
                R[I.a] = Value::fromString(chunk.strings[I.d], engine_.mr_);
                break;
            case OpCode::MOVE:
                if (R[I.b].isDoubleScalar()) {
                    if (R[I.a].isDoubleScalar())
                        R[I.a].setScalarFast(R[I.b].scalarVal());
                    else
                        R[I.a].setScalarVal(R[I.b].scalarVal());
                } else {
                    R[I.a] = R[I.b];
                }
                break;
            case OpCode::COLLAPSE:
                // Collapse a CSL reaching a single-value sink (no-op on a non-CSL).
                // When I.c == 1 (statement-level sink to ans), bind the last CSL element
                // or defined value, leaving R[I.a] (`ans`) untouched when the statement
                // produced no output value (isUnset()/isDeleted()/0-element CSL).
                if (I.c == 1) {
                    if (R[I.b].isCsl()) {
                        keel::usize n = R[I.b].cslCount();
                        if (n > 0)
                            R[I.a] = R[I.b].cslAt(n - 1);
                    } else if (!R[I.b].isUnset() && !R[I.b].isDeleted()) {
                        if (I.a != I.b)
                            R[I.a] = R[I.b];
                    }
                    break;
                }
                R[I.a] = collapseCsl(keel::move(R[I.b]));
                break;
            case OpCode::COLON_ALL:
                R[I.a] = Value::fromString(":", engine_.mr_);
                break;
            case OpCode::LOAD_END: {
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
                            break;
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
                break;
            }

            // ── Scalar arithmetic ────────────────────────────────
            case OpCode::ADD:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setScalarFast(asScalar(R[I.b]) + asScalar(R[I.c]));
                } else if (!tryInPlaceBinaryOp(R[I.a], OpCode::ADD, R[I.b], R[I.c], engine_.mr_)) {
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                }
                break;
            case OpCode::SUB:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setScalarFast(asScalar(R[I.b]) - asScalar(R[I.c]));
                } else if (!tryInPlaceBinaryOp(R[I.a], OpCode::SUB, R[I.b], R[I.c], engine_.mr_)) {
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                }
                break;
            case OpCode::MUL:
                if (I.e != 0u) {
                    const keel::u8 trA = keel::as<keel::u8>(I.e & 3u);
                    const keel::u8 trB = keel::as<keel::u8>((I.e >> 2u) & 3u);
                    const Value &va = R[I.b];
                    const Value &vb = R[I.c];
                    const bool plainA = va.isNumeric() || va.isLogical() || va.isChar();
                    const bool plainB = vb.isNumeric() || vb.isLogical() || vb.isChar();
                    if (plainA && plainB) {
                        R[I.a] = builtin::mtimesTransposed(va, trA, vb, trB, engine_.mr_);
                    } else {
                        Value lhs = (trA == 1u) ? unarySlowPath(OpCode::TRANSPOSE, va)
                                  : (trA == 2u) ? unarySlowPath(OpCode::CTRANSPOSE, va)
                                                : va;
                        Value rhs = (trB == 1u) ? unarySlowPath(OpCode::TRANSPOSE, vb)
                                  : (trB == 2u) ? unarySlowPath(OpCode::CTRANSPOSE, vb)
                                                : vb;
                        R[I.a] = binarySlowPath(OpCode::MUL, lhs, rhs);
                    }
                    break;
                }
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setScalarFast(asScalar(R[I.b]) * asScalar(R[I.c]));
                } else if (!tryInPlaceBinaryOp(R[I.a], OpCode::MUL, R[I.b], R[I.c], engine_.mr_)) {
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                }
                break;
            case OpCode::EMUL:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setScalarFast(asScalar(R[I.b]) * asScalar(R[I.c]));
                } else if (!tryInPlaceBinaryOp(R[I.a], OpCode::EMUL, R[I.b], R[I.c], engine_.mr_)) {
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                }
                break;
            case OpCode::RDIV:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setScalarFast(asScalar(R[I.b]) / asScalar(R[I.c]));
                } else if (!tryInPlaceBinaryOp(R[I.a], OpCode::RDIV, R[I.b], R[I.c], engine_.mr_)) {
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                }
                break;
            case OpCode::ERDIV:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setScalarFast(asScalar(R[I.b]) / asScalar(R[I.c]));
                } else if (!tryInPlaceBinaryOp(R[I.a], OpCode::ERDIV, R[I.b], R[I.c], engine_.mr_)) {
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                }
                break;
            case OpCode::LDIV:
            case OpCode::ELDIV:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setScalarFast(asScalar(R[I.c]) / asScalar(R[I.b]));
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;
            case OpCode::POW:
            case OpCode::EPOW:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    keel::f64 base = asScalar(R[I.b]);
                    keel::f64 exp = asScalar(R[I.c]);
                    if (base < 0.0 && exp != keel::floor(exp)) {
                        // negative base ^ non-integer exp -> complex; defer to power().
                        R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]);
                    } else {
                        keel::f64 result;
                        if (exp == 2.0)
                            result = base * base;
                        else if (exp == 3.0)
                            result = base * base * base;
                        else if (exp == 0.5)
                            result = keel::sqrt(base);
                        else if (exp == -1.0)
                            result = 1.0 / base;
                        else
                            result = keel::pow(base, exp);
                        R[I.a].setScalarFast(result);
                    }
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;

            // ── Scalar-specialized arithmetic (no type checks) ────
            case OpCode::ADD_SS:
                R[I.a].setScalarFast(R[I.b].scalarVal() + R[I.c].scalarVal());
                break;
            case OpCode::SUB_SS:
                R[I.a].setScalarFast(R[I.b].scalarVal() - R[I.c].scalarVal());
                break;
            case OpCode::MUL_SS:
                R[I.a].setScalarFast(R[I.b].scalarVal() * R[I.c].scalarVal());
                break;
            case OpCode::RDIV_SS:
                R[I.a].setScalarFast(R[I.b].scalarVal() / R[I.c].scalarVal());
                break;
            case OpCode::POW_SS: {
                keel::f64 base = R[I.b].scalarVal();
                keel::f64 exp = R[I.c].scalarVal();
                if (base < 0.0 && exp != keel::floor(exp)) {
                    // negative base ^ non-integer exp -> complex; defer to power().
                    R[I.a] = binarySlowPath(OpCode::EPOW, R[I.b], R[I.c]);
                    break;
                }
                keel::f64 result;
                if (exp == 2.0)
                    result = base * base;
                else if (exp == 3.0)
                    result = base * base * base;
                else if (exp == 0.5)
                    result = keel::sqrt(base);
                else if (exp == -1.0)
                    result = 1.0 / base;
                else
                    result = keel::pow(base, exp);
                R[I.a].setScalarFast(result);
                break;
            }
            case OpCode::NEG_S:
                R[I.a].setScalarFast(-R[I.b].scalarVal());
                break;

            // ── Fused multiply-add/sub (loop opt #2) ──────────────
            // Fast path: all-scalar, two-step double (prod = c*e; a = b ± prod)
            // — bit-identical to the unfused MUL+ADD/SUB. Else fall back to the
            // matching product (matmul / elementwise) then sum/diff via the slow
            // path (handles arrays / complex / object operator overloads). The
            // product double is read before the dst write, so dst==src aliasing
            // is safe.
            case OpCode::MULADD:
            case OpCode::MULSUB: {
                const bool isAdd = (I.op == OpCode::MULADD);
                if (I.d == 0 && isArithScalar(R[I.b]) && isArithScalar(R[I.c]) && isArithScalar(R[I.e])) {
                    keel::f64 prod = asScalar(R[I.c]) * asScalar(R[I.e]);
                    R[I.a].setScalarFast(isAdd ? (asScalar(R[I.b]) + prod) : (asScalar(R[I.b]) - prod));
                } else if (I.d == 0 && tryVectorMulAddSub(R[I.a], isAdd, false, R[I.b], R[I.c], R[I.e], engine_.mr_)) {
                    // Handled by vector MulAdd fast path
                } else {
                    const keel::u8 trA = keel::as<keel::u8>(keel::as<keel::u32>(I.d) & 3u);
                    const keel::u8 trB = keel::as<keel::u8>((keel::as<keel::u32>(I.d) >> 2u) & 3u);
                    const bool plainAcc = R[I.b].isNumeric() || R[I.b].isLogical() || R[I.b].isChar();
                    const bool plainA   = R[I.c].isNumeric() || R[I.c].isLogical() || R[I.c].isChar();
                    const bool plainB   = R[I.e].isNumeric() || R[I.e].isLogical() || R[I.e].isChar();
                    if (plainAcc && plainA && plainB) {
                        if (I.a == I.b) {
                            R[I.a] = builtin::mtimesAccumulate(R[I.a], isAdd, R[I.c], trA, R[I.e], trB, engine_.mr_);
                        } else {
                            Value prod = builtin::mtimesTransposed(R[I.c], trA, R[I.e], trB, engine_.mr_);
                            R[I.a] = isAdd ? builtin::plus(R[I.b], prod, engine_.mr_)
                                           : builtin::minus(R[I.b], prod, engine_.mr_);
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
                break;
            }
            case OpCode::EMULADD:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c]) && isArithScalar(R[I.e])) {
                    keel::f64 prod = asScalar(R[I.c]) * asScalar(R[I.e]);
                    R[I.a].setScalarFast(asScalar(R[I.b]) + prod);
                } else if (!tryVectorMulAddSub(R[I.a], true, true, R[I.b], R[I.c], R[I.e], engine_.mr_)) {
                    Value prod = binarySlowPath(OpCode::EMUL, R[I.c], R[I.e]);
                    R[I.a] = binarySlowPath(OpCode::ADD, R[I.b], prod);
                }
                break;
            case OpCode::EMULSUB:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c]) && isArithScalar(R[I.e])) {
                    keel::f64 prod = asScalar(R[I.c]) * asScalar(R[I.e]);
                    R[I.a].setScalarFast(asScalar(R[I.b]) - prod);
                } else if (!tryVectorMulAddSub(R[I.a], false, true, R[I.b], R[I.c], R[I.e], engine_.mr_)) {
                    Value prod = binarySlowPath(OpCode::EMUL, R[I.c], R[I.e]);
                    R[I.a] = binarySlowPath(OpCode::SUB, R[I.b], prod);
                }
                break;

            // ── Comparison ───────────────────────────────────────
            case OpCode::EQ:
                if (I.e == 1u) {
                    const Value &va = R[I.b];
                    const Value &vb = R[I.c];
                    bool matched    = false;
                    if (va.isText() && vb.isText()) {
                        matched = (va.asStringRef() == vb.asStringRef());
                    } else {
                        const bool an = va.isNumeric() || va.isLogical() || va.isChar();
                        const bool bn = vb.isNumeric() || vb.isLogical() || vb.isChar();
                        if (an && bn && va.numel() == vb.numel()) {
                            if (va.isScalar() && vb.isScalar()) {
                                const keel::f64 da = va.isComplex() ? va.toComplexScalar().real() : va.toScalar();
                                const keel::f64 db = vb.isComplex() ? vb.toComplexScalar().real() : vb.toScalar();
                                matched = (da == db);
                            } else if (va.dims() == vb.dims()) {
                                keel::ArenaTemp scratch = keel::get_scratch(engine_.mr_);
                                const auto da = va.viewDouble(scratch);
                                const auto db = vb.viewDouble(scratch);
                                matched = true;
                                for (keel::usize k = 0u; k < va.numel(); ++k) {
                                    if (da[k] != db[k]) {
                                        matched = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    R[I.a].setLogicalFast(matched);
                    break;
                }
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setLogicalFast(asScalar(R[I.b]) == asScalar(R[I.c]));
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;
            case OpCode::NE:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setLogicalFast(asScalar(R[I.b]) != asScalar(R[I.c]));
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;
            case OpCode::LT:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setLogicalFast(asScalar(R[I.b]) < asScalar(R[I.c]));
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;
            case OpCode::GT:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setLogicalFast(asScalar(R[I.b]) > asScalar(R[I.c]));
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;
            case OpCode::LE:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setLogicalFast(asScalar(R[I.b]) <= asScalar(R[I.c]));
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;
            case OpCode::GE:
                if (isArithScalar(R[I.b]) && isArithScalar(R[I.c])) {
                    R[I.a].setLogicalFast(asScalar(R[I.b]) >= asScalar(R[I.c]));
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;
            case OpCode::AND:
                if (R[I.b].isDoubleScalar() && R[I.c].isDoubleScalar()) {
                    keel::f64 bv = R[I.b].scalarVal(), cv = R[I.c].scalarVal();
                    if (keel::is_nan(bv) || keel::is_nan(cv))
                        throw numkit::Error("NaN values cannot be converted to logicals.");
                    R[I.a].setLogicalFast(bv != 0.0 && cv != 0.0);
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;
            case OpCode::OR:
                if (R[I.b].isDoubleScalar() && R[I.c].isDoubleScalar()) {
                    keel::f64 bv = R[I.b].scalarVal(), cv = R[I.c].scalarVal();
                    if (keel::is_nan(bv) || keel::is_nan(cv))
                        throw numkit::Error("NaN values cannot be converted to logicals.");
                    R[I.a].setLogicalFast(bv != 0.0 || cv != 0.0);
                } else
                    { if (tryBinaryOpFrame(I.a, I.op, I.b, I.c, frame, ip)) goto enter_frame;
                          R[I.a] = binarySlowPath(I.op, R[I.b], R[I.c]); }
                break;

            // ── Unary ────────────────────────────────────────────
            case OpCode::NEG:
                if (R[I.b].isDoubleScalar()) {
                    R[I.a].setScalarFast(-R[I.b].scalarVal());
                } else
                    { if (tryUnaryOpFrame(I.a, I.op, I.b, frame, ip)) goto enter_frame;
                          R[I.a] = unarySlowPath(I.op, R[I.b]); }
                break;
            case OpCode::UPLUS:
                R[I.a] = R[I.b];
                break;
            case OpCode::NOT:
                if (R[I.b].isDoubleScalar()) {
                    keel::f64 bv = R[I.b].scalarVal();
                    if (keel::is_nan(bv))
                        throw numkit::Error("NaN values cannot be converted to logicals.");
                    R[I.a].setLogicalFast(bv == 0.0);
                } else
                    { if (tryUnaryOpFrame(I.a, I.op, I.b, frame, ip)) goto enter_frame;
                          R[I.a] = unarySlowPath(I.op, R[I.b]); }
                break;
            case OpCode::TO_LOGICAL_SCALAR: {
                const Value &src = R[I.b];
                if (!src.isScalar() || src.isEmpty() || src.isUnset()) {
                    throw numkit::Error(
                        "Operands to the logical AND (&&) and OR (||) operators must be convertible to logical scalar values.");
                }
                R[I.a].setLogicalFast(src.toBool());
                break;
            }
            case OpCode::CTRANSPOSE:
            case OpCode::TRANSPOSE:
                if (R[I.b].isDoubleScalar()) {
                    R[I.a] = R[I.b];
                } else
                    { if (tryUnaryOpFrame(I.a, I.op, I.b, frame, ip)) goto enter_frame;
                          R[I.a] = unarySlowPath(I.op, R[I.b]); }
                break;

            // ── Fused element-wise idiom ─────────────────────────
            case OpCode::FUSE_EWISE: {
                // Gather the contiguous operand register block and run the
                // kernel; on success write dst and skip the `e` fallback
                // instructions, else fall through to them (the normally
                // compiled idiom). The runtime gate lets setFusion(false)
                // disable fusion even for already-compiled bytecode.
                if (engine_.fusionEnabled()) {
                    const FusionRule &rule =
                        engine_.fusionRules()[keel::as<keel::usize>(I.d)];
                    Value fout;
                    bool canHint = R[I.a].hasHeap() && R[I.a].heapRefCount() == 1;
                    for (keel::usize k = 0; k < keel::as<keel::usize>(I.c) && canHint; ++k) {
                        if (&R[I.b + k] == &R[I.a]
                            || (R[I.b + k].hasHeap() && R[I.b + k].rawData() == R[I.a].rawData()))
                            canHint = false;
                    }
                    if (canHint)
                        fout = keel::move(R[I.a]);
                    if (rule.execute(&R[I.b], I.c, fout, engine_.mr_)) {
                        engine_.noteFusionHit();
                        R[I.a] = keel::move(fout);
                        ip += keel::as<keel::i32>(I.e) + 1;
                        continue;
                    }
                    if (canHint && fout.hasHeap())
                        R[I.a] = keel::move(fout);
                }
                break;  // disabled or declined → execute the fallback opcodes
            }

            // ── Control flow ─────────────────────────────────────
            case OpCode::JMP:
                if (I.d < 0)
                    engine_.checkCancelled();
                ip += I.d;
                continue;
            case OpCode::JMP_TRUE:
                if (R[I.a].isLogicalScalar()) {
                    if (R[I.a].isLogicalTrue()) {
                        if (I.d < 0)
                            engine_.checkCancelled();
                        ip += I.d;
                        continue;
                    }
                    break;
                }
                if (R[I.a].isEmpty() && !R[I.a].isUnset()
                    && (R[I.a].isNumeric() || R[I.a].isLogical() || R[I.a].isChar())) {
                    break;
                }
                if (R[I.a].toBool()) {
                    if (I.d < 0)
                        engine_.checkCancelled();
                    ip += I.d;
                    continue;
                }
                break;
            case OpCode::JMP_FALSE:
                if (R[I.a].isLogicalScalar()) {
                    if (R[I.a].isLogicalFalse()) {
                        if (I.d < 0)
                            engine_.checkCancelled();
                        ip += I.d;
                        continue;
                    }
                    break;
                }
                if (R[I.a].isEmpty() && !R[I.a].isUnset()
                    && (R[I.a].isNumeric() || R[I.a].isLogical() || R[I.a].isChar())) {
                    if (I.d < 0)
                        engine_.checkCancelled();
                    ip += I.d;
                    continue;
                }
                if (!R[I.a].toBool()) {
                    if (I.d < 0)
                        engine_.checkCancelled();
                    ip += I.d;
                    continue;
                }
                break;

            // ── For-loop ─────────────────────────────────────────
            case OpCode::FOR_INIT: {
                ForState fs;
                fs.index = 0;
                if (R[I.b].isDoubleScalar()) {
                    fs.range = R[I.b];
                    fs.count = 1;
                    fs.rows = 0;
                    fs.data = nullptr;
                    fs.rangeType = ValueType::DOUBLE;
                } else if (R[I.b].isEmpty()) {
                    fs.count = 0;
                } else {
                    fs.range = R[I.b];
                    fs.rangeType = fs.range.type();
                    const auto &dims = fs.range.dims();
                    fs.rows = dims.rows();
                    fs.count = (fs.rows > 0) ? (dims.numel() / fs.rows) : 0;
                    if (fs.rangeType == ValueType::DOUBLE)
                        fs.data = fs.range.doubleData();
                }
                if (fs.count == 0) { R[I.a] = Value::matrix(0, 0, ValueType::DOUBLE, engine_.mr_);
                    ip += I.d;
                    continue;
                }
                forStack_.push_back(keel::move(fs));
                forSetVar(R[I.a], forStack_.back());
                break;
            }
            case OpCode::FOR_INIT_RANGE: {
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
                        ip += I.d;
                        continue;
                    }
                    forStack_.push_back(keel::move(fs));
                    forSetVar(R[I.a], forStack_.back());
                    break;
                }
                if (R[I.b].isEmpty() || R[I.c].isEmpty()
                    || (I.e != kInvalidReg && R[I.e].isEmpty())) { R[I.a] = Value::matrix(0, 0, ValueType::DOUBLE, engine_.mr_);
                    ip += I.d;
                    continue;
                }
                const keel::f64 start = colonScalar(R[I.b], engine_.mr_);
                const keel::f64 stop  = colonScalar(R[I.c], engine_.mr_);
                const keel::f64 step  = (I.e == kInvalidReg) ? 1.0
                                                          : colonScalar(R[I.e], engine_.mr_);
                const keel::usize count = Value::colonCount(start, step, stop);
                if (count == 0) { R[I.a] = Value::matrix(0, 0, ValueType::DOUBLE, engine_.mr_);
                    ip += I.d;
                    continue;
                }
                if (!dbgCtl && count >= 8 && engine_.fusionEnabled()
                    && tryExecTiledSliceLoop(chunk, ip, I, start, step, count, R)) {
                    engine_.noteFusionHit();
                    ip += I.d;
                    continue;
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
                break;
            }
            case OpCode::FOR_NEXT: {
                auto &fs = forStack_.back();
                fs.index++;
                if (fs.index < fs.count) {
                    engine_.checkCancelled();
                    forSetVar(R[I.a], fs);
                    ip += I.d;
                    continue;
                }
                forStack_.pop_back();
                break;
            }

            // ── Colon ────────────────────────────────────────────
            // Type rule (matches the reference engine + tree_walker.cpp:colonOutputType):
            //   * all double → DOUBLE
            //   * one non-double type T (others double) → T
            //   * two different non-double types → throw
            case OpCode::COLON: {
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
                            break;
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
                    break;
                }
                keel::f64 start = colonScalar(R[I.b], engine_.mr_), stop = colonScalar(R[I.c], engine_.mr_);
                R[I.a] = Value::colonRangeTyped(start, stop, t, engine_.mr_);
                break;
            }
            case OpCode::COLON3: {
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
                            break;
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
                    break;
                }
                keel::f64 start = colonScalar(R[I.b], engine_.mr_), step = colonScalar(R[I.c], engine_.mr_),
                       stop = colonScalar(R[I.e], engine_.mr_);
                R[I.a] = Value::colonRangeTyped(start, step, stop, t, engine_.mr_);
                break;
            }

            // ── Array construction ───────────────────────────────
            case OpCode::HORZCAT:
            case OpCode::HORZCAT_APPEND:
            case OpCode::VERTCAT:
            case OpCode::VERTCAT_APPEND:
            case OpCode::HORZCAT_APPEND_CSL:
            case OpCode::HORZCAT_APPEND_FLATTEN:
                execCatOp(I, R, chunk);
                break;
            case OpCode::INDEX_GET: {
                const Value &mv = R[I.b];
                const Value &ix = R[I.c];
                // Hot path: heap double indexed by a scalar double -- the
                // dominant `x(n)` read in scalar loops. Skips the object/cell/
                // scalar branch chain and elemAt's internal type-switch; reads
                // straight into an inline scalar register. (Argument is read
                // before the write, so a dst==src register alias is safe.)
                if (mv.isHeapDouble() && ix.isDoubleScalar()) {
                    keel::usize i = checkedIndex(ix.scalarVal(), mv.heapDims().numel());
                    R[I.a].setScalarFast(mv.doubleDataFast()[i]);
                    break;
                }
                if (mv.isDoubleScalar() && ix.isDoubleScalar()) {
                    checkedIndex(ix.scalarVal(), 1);
                    R[I.a].setScalarFast(mv.scalarVal());
                    break;
                }
                if (mv.isFuncHandle()) {
                    frame.ip = ip;
                    if (execCallIndirectSpan(mv, I.a, &R[I.c], 1, R, frame, ip))
                        goto enter_frame;
                    break;
                }
                // OBJECT: obj(i) dispatches to the class subsref overload.
                if (mv.isObject()) {
                    Value idxArgs[1] = {ix};
                    // classdef subsref → same-stack VM frame (pausable, P4)
                    if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idxArgs, 1), frame, ip))
                        goto enter_frame;
                    Value out;
                    if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idxArgs, 1), 1,
                                                 out, currentCallEnv())) {
                        R[I.a] = keel::move(out);
                        break;
                    }
                    // No custom subsref → builtin object-array indexing.
                    auto idxs = Value::resolveIndices(ix, mv.objectCount());
                    R[I.a] = mv.objectSubArray(idxs, engine_.mr_);
                    break;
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
                break;
            }
            case OpCode::INDEX_GET_2D: {
                const Value &mv = R[I.b];
                if (mv.isFuncHandle()) {
                    frame.ip = ip;
                    Value args[2] = {R[I.c], R[I.e]};
                    if (execCallIndirectSpan(mv, I.a, args, 2, R, frame, ip))
                        goto enter_frame;
                    break;
                }
                // OBJECT: a custom subsref controls indexing; otherwise the
                // builtin 2-D path below (indexGet2D) handles object arrays.
                if (mv.isObject()) {
                    Value idxArgs[2] = {R[I.c], R[I.e]};
                    // classdef subsref → same-stack VM frame (pausable, P4)
                    if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idxArgs, 2), frame, ip))
                        goto enter_frame;
                    Value out;
                    if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idxArgs, 2), 1,
                                                 out, currentCallEnv())) {
                        R[I.a] = keel::move(out);
                        break;
                    }
                }
                // ── Scalar fast path: A(i,j) with scalar double indices ──
                if (R[I.c].isDoubleScalar() && R[I.e].isDoubleScalar()
                    && mv.isHeapDouble() && mv.heapDims().ndim() <= 2) {
                    const auto &hd = mv.heapDims();
                    keel::usize r = Value::checkedScalarIndex(R[I.c].scalarVal());
                    keel::usize c = Value::checkedScalarIndex(R[I.e].scalarVal());
                    if (r >= hd.rows() || c >= hd.cols())
                        throw numkit::Error("Index exceeds array dimensions");
                    R[I.a].setScalarFast(mv.doubleDataFast()[hd.sub2ind(r, c)]);
                    break;
                }
                auto rowIds = ResolvedSubscript::resolve(R[I.c], mv.dims().rows(), engine_.mr_);
                keel::usize colDim = mv.dims().ndim() > 2
                    ? (mv.dims().rows() > 0 ? mv.dims().numel() / mv.dims().rows() : mv.dims().cols())
                    : mv.dims().cols();
                auto colIds = ResolvedSubscript::resolve(R[I.e], colDim, engine_.mr_);
                R[I.a] = mv.indexGet2D(rowIds.data(), rowIds.count,
                                        colIds.data(), colIds.count,
                                        engine_.mr_);
                break;
            }
            case OpCode::ROW_GET: {
                const Value &mv = R[I.b];
                if (mv.isHeapDouble() && mv.heapDims().ndim() <= 2 && R[I.c].isDoubleScalar()) {
                    const auto &hd = mv.heapDims();
                    const keel::usize rows = hd.rows();
                    const keel::usize cols = hd.cols();
                    const keel::usize r = Value::checkedScalarIndex(R[I.c].scalarVal());
                    if (r >= rows)
                        throw numkit::Error("Index exceeds array dimensions");
                    if (cols == 1) {
                        R[I.a].setScalarFast(mv.doubleDataFast()[r]);
                        break;
                    }
                    if (cols == 0) {
                        R[I.a] = Value::matrixUninit(1, 0, ValueType::DOUBLE, engine_.mr_);
                        break;
                    }
                    Value &dstVal = R[I.a];
                    if (dstVal.isHeapDouble() && dstVal.heapRefCount() == 1
                        && dstVal.heapDims().ndim() == 2
                        && dstVal.heapDims().rows() == 1
                        && dstVal.heapDims().cols() == cols
                        && dstVal.doubleDataFast() != mv.doubleDataFast()) {
                        keel::f64 *out = dstVal.doubleDataMutFast();
                        const keel::f64 *sr = mv.doubleDataFast() + r;
                        for (keel::usize c = 0; c < cols; ++c)
                            out[c] = sr[c * rows];
                        break;
                    }
                    Value res = Value::matrixUninit(1, cols, ValueType::DOUBLE, engine_.mr_);
                    keel::f64 *out = res.doubleDataMutFast();
                    const keel::f64 *sr = mv.doubleDataFast() + r;
                    for (keel::usize c = 0; c < cols; ++c)
                        out[c] = sr[c * rows];
                    R[I.a] = keel::move(res);
                    break;
                }
                if (mv.isFuncHandle()) {
                    frame.ip = ip;
                    Value args[2] = {R[I.c], Value::fromString(":", engine_.mr_)};
                    if (execCallIndirectSpan(mv, I.a, args, 2, R, frame, ip))
                        goto enter_frame;
                    break;
                }
                if (mv.isObject()) {
                    Value idxArgs[2] = {R[I.c], Value::fromString(":", engine_.mr_)};
                    if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idxArgs, 2), frame, ip))
                        goto enter_frame;
                    Value out;
                    if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idxArgs, 2), 1,
                                                 out, currentCallEnv())) {
                        R[I.a] = keel::move(out);
                        break;
                    }
                }
                auto rowIds = ResolvedSubscript::resolve(R[I.c], mv.dims().rows(), engine_.mr_);
                keel::usize colDim = mv.dims().ndim() > 2
                    ? (mv.dims().rows() > 0 ? mv.dims().numel() / mv.dims().rows() : mv.dims().cols())
                    : mv.dims().cols();
                R[I.a] = mv.indexGet2D(rowIds.data(), rowIds.count, nullptr, colDim, engine_.mr_);
                break;
            }
            case OpCode::COL_GET: {
                const Value &mv = R[I.b];
                if (mv.isHeapDouble() && mv.heapDims().ndim() <= 2 && R[I.c].isDoubleScalar()) {
                    const auto &hd = mv.heapDims();
                    const keel::usize rows = hd.rows();
                    const keel::usize cols = hd.cols();
                    const keel::usize col = Value::checkedScalarIndex(R[I.c].scalarVal());
                    if (col >= cols)
                        throw numkit::Error("Index exceeds array dimensions");
                    if (rows == 1) {
                        R[I.a].setScalarFast(mv.doubleDataFast()[col]);
                        break;
                    }
                    if (rows == 0) {
                        R[I.a] = Value::matrixUninit(0, 1, ValueType::DOUBLE, engine_.mr_);
                        break;
                    }
                    Value &dstVal = R[I.a];
                    if (rows < 512u && dstVal.isHeapDouble() && dstVal.heapRefCount() == 1
                        && dstVal.heapDims().ndim() == 2
                        && dstVal.heapDims().rows() == rows
                        && dstVal.heapDims().cols() == 1
                        && dstVal.doubleDataFast() != mv.doubleDataFast()) {
                        keel::mem_copy(dstVal.doubleDataMutFast(),
                                       mv.doubleDataFast() + col * rows,
                                       rows * sizeof(keel::f64));
                        break;
                    }
                    R[I.a] = mv.makeSliceView(Dims(rows, 1u), col * rows, engine_.mr_);
                    break;
                }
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
                    break;
                }
                if (mv.isFuncHandle()) {
                    frame.ip = ip;
                    Value args[2] = {Value::fromString(":", engine_.mr_), R[I.c]};
                    if (execCallIndirectSpan(mv, I.a, args, 2, R, frame, ip))
                        goto enter_frame;
                    break;
                }
                if (mv.isObject()) {
                    Value idxArgs[2] = {Value::fromString(":", engine_.mr_), R[I.c]};
                    if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idxArgs, 2), frame, ip))
                        goto enter_frame;
                    Value out;
                    if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idxArgs, 2), 1,
                                                 out, currentCallEnv())) {
                        R[I.a] = keel::move(out);
                        break;
                    }
                }
                keel::usize colDim = mv.dims().ndim() > 2
                    ? (mv.dims().rows() > 0 ? mv.dims().numel() / mv.dims().rows() : mv.dims().cols())
                    : mv.dims().cols();
                auto colIds = ResolvedSubscript::resolve(R[I.c], colDim, engine_.mr_);
                R[I.a] = mv.indexGet2D(nullptr, mv.dims().rows(), colIds.data(), colIds.count, engine_.mr_);
                break;
            }
            case OpCode::INDEX_SET: {
                const Value &ix = R[I.b];
                if (R[I.a].isHeapDouble() && R[I.a].heapRefCount() == 1
                    && ix.isDoubleScalar() && R[I.c].isDoubleScalar()) {
                    keel::usize i = checkedIndex(ix.scalarVal(), keel::Limits<keel::usize>::kMax);
                    if (i < R[I.a].heapDims().numel()) {
                        R[I.a].doubleDataMutFast()[i] = R[I.c].scalarVal();
                        break;
                    }
                }
                if (execIndexSet1DSlow(I, R, frame, ip))
                    goto enter_frame;
                break;
            }
            case OpCode::INDEX_SET_2D: {
                const Value &ri = R[I.b];
                const Value &ci = R[I.c];
                const Value &val = R[I.e];
                if (ri.isDoubleScalar() && ci.isDoubleScalar()
                    && val.isDoubleScalar() && R[I.a].isHeapDouble()
                    && R[I.a].heapDims().ndim() <= 2) {
                    keel::usize r = Value::checkedScalarIndex(ri.scalarVal());
                    keel::usize c = Value::checkedScalarIndex(ci.scalarVal());
                    const auto &d = R[I.a].heapDims();
                    if (r < d.rows() && c < d.cols()) {
                        R[I.a].doubleDataMutFast()[d.sub2ind(r, c)] = val.scalarVal();
                        break;
                    }
                    keel::usize newR = keel::max(d.rows(), r + 1);
                    keel::usize newC = keel::max(d.cols(), c + 1);
                    R[I.a].resize(newR, newC, engine_.mr_);
                    R[I.a].doubleDataMutFast()[R[I.a].heapDims().sub2ind(r, c)] = val.scalarVal();
                    break;
                }
                if (execIndexSet2DSlow(I, R, frame, ip))
                    goto enter_frame;
                break;
            }
            case OpCode::ROW_SET: {
                if (R[I.a].isHeapDouble() && R[I.a].heapDims().ndim() <= 2
                    && R[I.b].isDoubleScalar()) {
                    const keel::usize r = Value::checkedScalarIndex(R[I.b].scalarVal());
                    const auto &d = R[I.a].heapDims();
                    const keel::usize rows = d.rows();
                    const keel::usize cols = d.cols();
                    if (r < rows && cols > 0) {
                        if (R[I.c].isDoubleScalar()) {
                            const keel::f64 sv = R[I.c].scalarVal();
                            keel::f64 *dst = R[I.a].doubleDataMutFast() + r;
                            for (keel::usize c = 0; c < cols; ++c)
                                dst[c * rows] = sv;
                            break;
                        }
                        if (I.a != I.c && R[I.c].isHeapDouble() && R[I.c].heapDims().numel() == cols) {
                            keel::f64 *dst = R[I.a].doubleDataMutFast() + r;
                            const keel::f64 *src = R[I.c].doubleDataFast();
                            for (keel::usize c = 0; c < cols; ++c)
                                dst[c * rows] = src[c];
                            break;
                        }
                    }
                }
                Value colonVal = Value::fromString(":", engine_.mr_);
                if (execIndexSet2DValues(I.a, R[I.b], colonVal, R[I.c], R, frame, ip))
                    goto enter_frame;
                break;
            }
            case OpCode::COL_SET: {
                if (R[I.a].isHeapDouble() && R[I.a].heapDims().ndim() <= 2
                    && R[I.b].isDoubleScalar()) {
                    const keel::usize col = Value::checkedScalarIndex(R[I.b].scalarVal());
                    const auto &d = R[I.a].heapDims();
                    const keel::usize rows = d.rows();
                    const keel::usize cols = d.cols();
                    if (col < cols && rows > 0) {
                        if (R[I.c].isDoubleScalar()) {
                            keel::fill_n(R[I.a].doubleDataMutFast() + col * rows,
                                         rows, R[I.c].scalarVal());
                            break;
                        }
                        if (I.a != I.c && R[I.c].isHeapDouble() && R[I.c].heapDims().numel() == rows) {
                            keel::mem_copy(R[I.a].doubleDataMutFast() + col * rows,
                                           R[I.c].doubleDataFast(),
                                           rows * sizeof(keel::f64));
                            break;
                        }
                    }
                }
                Value colonVal = Value::fromString(":", engine_.mr_);
                if (execIndexSet2DValues(I.a, colonVal, R[I.b], R[I.c], R, frame, ip))
                    goto enter_frame;
                break;
            }
            case OpCode::SLICE2D_BINOP_SET:
                if (execSlice2DBinOpSet(I, R)) {
                    ip += keel::as<keel::i32>(I.e) + 1;
                    continue;
                }
                break;
            // ── ND array/cell indexing (3D+) ─────────────────────
            case OpCode::INDEX_GET_ND: {
                // a=dst, b=arr/cell, c=base, e=ndims
                keel::u16 base = I.c, ndims = I.e;
                const Value &mv = R[I.b];
                // OBJECT: a custom subsref controls indexing; otherwise the
                // builtin N-D path below (indexGet3D/indexGetND) handles it.
                if (mv.isObject()) {
                    keel::Array<Value> idx(ndims);
                    for (keel::u16 i = 0; i < ndims; ++i)
                        idx[i] = R[base + i];
                    // classdef subsref → same-stack VM frame (pausable, P4)
                    if (tryObjectSubsrefFrame(I.a, I.b, keel::ArrayRef<Value>(idx.data(), ndims),
                                              frame, ip))
                        goto enter_frame;
                    Value out;
                    if (engine_.tryObjectSubsref(R[I.b], keel::ArrayRef<Value>(idx.data(), ndims),
                                                 1, out, currentCallEnv())) {
                        R[I.a] = keel::move(out);
                        break;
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
                            break;
                        }
                        if (isColonSub(R[base + 1])) {
                            R[I.a] = mv.makeSliceView(Dims(rows, cols), hd.sub2ind(0u, 0u, page), engine_.mr_);
                            break;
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
                break;
            }
            case OpCode::INDEX_SET_ND: {
                if (execIndexSetND(I, R, frame, ip))
                    goto enter_frame;
                break;
            }

            // ── Index delete (v(idx) = []) ──────────────────────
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

            // ── Struct field access ──────────────────────────────
            case OpCode::FIELD_GET: {
                if (execFieldGet(I.a, I.b, chunk.strings[I.d], R, frame, ip))
                    goto enter_frame;
                break;
            }
            case OpCode::FIELD_GET_OR_CREATE: {
                execFieldGetOrCreate(I.a, I.b, chunk.strings[I.d], R);
                break;
            }
            case OpCode::FIELD_SET: {
                if (execFieldSet(I.a, I.b, chunk.strings[I.d], R, frame, ip))
                    goto enter_frame;
                break;
            }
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
                // a=dst, b=obj (in/out), c=base, e=nargs — d(i…) as a 1×1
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
                R[I.a] = obj.elemAt(linear, engine_.mr_);  // 1×1 struct (empty if vacant)
                break;
            }
            case OpCode::STRUCT_ELEM_SET: {
                // a=obj (in/out), b=base, c=nargs, e=valReg — d(i…) = struct/object.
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
            case OpCode::FIELD_GET_DYN: {
                if (execFieldGet(I.a, I.b, R[I.c].asStringRef(), R, frame, ip))
                    goto enter_frame;
                break;
            }
            case OpCode::FIELD_GET_OR_CREATE_DYN: {
                execFieldGetOrCreate(I.a, I.b, R[I.c].asStringRef(), R);
                break;
            }
            case OpCode::FIELD_SET_DYN: {
                if (execFieldSet(I.a, I.c, R[I.b].asStringRef(), R, frame, ip))
                    goto enter_frame;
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

            // ── Cell & closure operations ─────────────────────────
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
            case OpCode::CELL_LITERAL:
            case OpCode::CELL_APPEND_FLATTEN:
            case OpCode::CELL_GET:
            case OpCode::CELL_GET_OR_CREATE:
            case OpCode::CELL_GET_2D:
            case OpCode::CELL_GET_MULTI:
            case OpCode::CELL_GET_MULTI_2D:
            case OpCode::CELL_SET:
            case OpCode::CELL_SET_2D:
            case OpCode::CELL_GET_ND:
            case OpCode::CELL_SET_ND:
                execCellOp(I, R, frame);
                break;
            case OpCode::CALL_BUILTIN:
                execCallBuiltin(I, R);
                break;

            // ── General function calls ───────────────────────────
            case OpCode::CALL_TRANSPOSED_TRY:
                if (execCallTransposedTry(I, R, frame, resolvedFuncs)) {
                    ip += keel::as<keel::i32>(I.f) + 1;
                    continue;
                }
                break;
            case OpCode::CALL: {
                frame.ip = ip;
                if (execCallNamedSingleSpan(I.a, I.d, I.e,
                                            I.c ? &R[I.b] : nullptr, I.c,
                                            R, frame, ip, resolvedFuncs))
                    goto enter_frame;
                break;
            }

            case OpCode::CALL_FLATTEN: {
                frame.ip = ip;
                SplatArgs splat = splatCallArgs(R, I.b, I.c);
                if (execCallNamedSingleSpan(I.a, I.d, I.e,
                                            splat.data(), splat.size(),
                                            R, frame, ip, resolvedFuncs))
                    goto enter_frame;
                break;
            }

            case OpCode::CALL_MULTI:
            case OpCode::CALL_FLATTEN_MULTI: {
                frame.ip = ip;
                SplatArgs splat = splatCallArgs(R, I.b, I.c);
                if (execCallNamedMultiSpan(I.a, I.d, I.e,
                                           splat.data(), splat.size(),
                                           R, frame, ip, resolvedFuncs))
                    goto enter_frame;
                break;
            }

            // ── Indirect function call (func handle) or array indexing ─
            case OpCode::CALL_METHOD: {
                frame.ip = ip;
                if (execCallMethod(I, R, frame, ip))
                    goto enter_frame;
                break;
            }
            case OpCode::CALL_METHOD_MULTI: {
                frame.ip = ip;
                if (execCallMethodMulti(I, R, frame, ip))
                    goto enter_frame;
                break;
            }
            // ── Superclass calls inside a classdef body ──
            case OpCode::CALL_SUPER_CTOR: {
                frame.ip = ip;
                // obj = obj@Base(args): a=dst, b=objReg(seed), c=argBase,
                // d=baseNameIdx, e=nargs.
                const keel::String &base = chunk.strings[I.d];
                SplatArgs splat = splatCallArgs(R, I.c, I.e);
                const Value *argPtr = splat.data();
                keel::usize argN = splat.size();
                R[I.a] = engine_.superConstruct(base, R[I.b],
                                                keel::ArrayRef<Value>(argPtr, argN));
                break;
            }
            case OpCode::CALL_SUPER_METHOD: {
                frame.ip = ip;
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
                break;
            }
            case OpCode::CALL_INDIRECT:
                frame.ip = ip;
                if (execCallIndirect(I, R, frame, ip))
                    goto enter_frame;
                break;

            case OpCode::CALL_INDIRECT_MULTI:
                frame.ip = ip;
                if (execCallIndirectMulti(I, R, frame, ip))
                    goto enter_frame;
                break;

            case OpCode::CALL_INDIRECT_FLATTEN: {
                frame.ip = ip;
                // f(c{:}) with a variable callee: flatten any CSL arg,
                // then the CALL_INDIRECT(_MULTI) dispatch over the
                // flattened span (bugs/closed/lang/handle-call-csl-splat).
                const keel::u16 fhReg = I.b, fargBase = I.c, fna = I.d;
                const keel::u16 fnout = I.e;
                bool anyCsl = false;
                for (keel::u16 i = 0; i < fna; ++i)
                    if (R[fargBase + i].isCsl()) { anyCsl = true; break; }
                if (!anyCsl && fnout <= 1) {
                    if (execCallIndirectSpan(R[fhReg], I.a,
                                             fna ? &R[fargBase] : nullptr, fna,
                                             R, frame, ip))
                        goto enter_frame;
                    break;
                }
                if (!anyCsl) {
                    if (execCallIndirectMulti(I, R, frame, ip))
                        goto enter_frame;
                    break;
                }
                SplatArgs splat = splatCallArgs(R, fargBase, fna);
                const Value *ABf = splat.data();
                keel::usize nflat = splat.size();
                if (fnout <= 1) {
                    if (execCallIndirectSpan(R[fhReg], I.a, ABf, nflat,
                                             R, frame, ip))
                        goto enter_frame;
                    break;
                }
                // Multi-output flattened handle call: resolve + push a
                // MULTI frame over the flattened args (captures appended).
                if (!R[fhReg].isFuncHandle()) {
                    throw numkit::Error(
                        "VM: multi-output call of a value that is not a "
                        "function handle");
                }
                if (dispatchFuncHandle_(R[fhReg], ABf, nflat, I.a, fnout,
                                        /*isMulti=*/true, R, frame, ip))
                    goto enter_frame;
                break;
            }

            // ── Display ──────────────────────────────────────────
            case OpCode::DISPLAY:
                execDisplay(I, R, chunk);
                break;

            // ── Return ───────────────────────────────────────────
            case OpCode::RET:
                returnBuf_.clear();
                popCallFrame(R[I.a]);
                goto enter_frame;
            case OpCode::RET_MULTI: {
                keel::u16 base = I.a, count = I.b;
                returnBuf_.clear();
                returnBuf_.reserve(count);
                for (keel::u16 i = 0; i < count; ++i)
                    returnBuf_.push_back(R[base + i]);
                popCallFrame(count > 0 ? Value(returnBuf_[0]) : Value());
                goto enter_frame;
            }
            case OpCode::RET_VARARGOUT: {
                keel::u16 fixedBase = I.a, numFixed = I.b, vaReg = I.c;
                returnBuf_.clear();
                const Value &va = R[vaReg];
                const keel::usize n = va.isCell() ? va.numel() : 0;
                returnBuf_.reserve(numFixed + n);
                for (keel::u16 i = 0; i < numFixed; ++i)
                    returnBuf_.push_back(R[fixedBase + i]);
                if (va.isCell()) {
                    for (keel::usize i = 0; i < n; ++i)
                        returnBuf_.push_back(va.cellAt(i));
                }
                popCallFrame(!returnBuf_.empty() ? Value(returnBuf_[0]) : Value());
                goto enter_frame;
            }
            case OpCode::RET_EMPTY:
            case OpCode::HALT:
                returnBuf_.clear();
                popCallFrame(Value());
                goto enter_frame;
            case OpCode::NOP:
                if (I.a == 1 && !forStack_.empty())
                    forStack_.pop_back(); // break from for-loop
                break;

            case OpCode::ASSERT_DEF: {
                if (I.c == 0 && !R[I.a].isUnset() && !R[I.a].isDeleted())
                    break;
                const keel::String &nn = chunk.strings[I.d];
                if (!inReentrantEval_ && (nn == "nargin" || nn == "nargout"))
                    throw numkit::Error(
                        "You can only call nargin/nargout from within a function.");
                // When I.c == 0, R[I.a] may be deleted (explicitly cleared in this frame):
                // check dynamic/env/parent only if R[I.a] wasn't explicitly cleared here,
                // wait — ASSERT_DEF for cleared vars still falls back to functions below.
                if (auto dynVal = lookupDynamicVar(chunk, frame, /*R=*/nullptr, nn, /*checkParentFunc=*/true)) {
                    R[I.a] = keel::move(*dynVal);
                    break;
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
                    goto enter_frame;
                }
                if (resolved.kind == Engine::ResolvedCallable::Kind::External) {
                    Value ob[1];
                    keel::MutArrayRef<Value> os(ob, 1);
                    CallContext ctx{&engine_, currentCallEnv()};
                    (*resolved.extFunc)(keel::ArrayRef<Value>(nullptr, 0), nout, os, ctx);
                    R = frames_.back().R;
                    R[I.a] = keel::move(ob[0]);
                    break;
                }
                if (resolved.kind == Engine::ResolvedCallable::Kind::ClassCtor) {
                    CallContext ctx{&engine_, currentCallEnv()};
                    R[I.a] = engine_.constructChecked(resolved.builtinClass,
                                                      keel::ArrayRef<Value>(nullptr, 0), ctx);
                    R = frames_.back().R;
                    break;
                }
                throw numkit::Error(
                    keel::format("Undefined function or variable '{}'", nn).c_str());
            }

            case OpCode::CLEAR_VAR:
                R[I.a] = Value::deleted();
                break;

            case OpCode::CLEAR_DYN: {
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
                    break;
                }
                clearOneVar(R[I.a].toString());
                break;
            }

            case OpCode::EXIST_VAR: {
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
                break;
            }

            case OpCode::WHO:
                execWho(I, R, chunk);
                break;

            case OpCode::WHOS:
                execWhos(I, R, chunk);
                break;

            // ── Try/catch ────────────────────────────────────────
            case OpCode::TRY_BEGIN: {
                // I.d = offset to catch block, I.a = exception register
                TryHandler th;
                th.catchIp = ip + I.d;
                th.exReg = I.a;
                th.forStackSize = forStack_.size();
                th.frameIndex = frames_.size() - 1;
                tryStack_.push_back(th);
                break;
            }
            case OpCode::TRY_END:
                if (!tryStack_.empty())
                    tryStack_.pop_back();
                break;

            case OpCode::THROW: {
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

            default:
                throw numkit::Error(
                    keel::format("VM: unimplemented opcode {}", (keel::i32) I.op).c_str());

            } // switch
            ++ip;
        } // while
    } catch (const DebugStopException &) {
        rollbackLvalDetaches();
        throw; // pass through — not a user error
    } catch (Error &mle) {
        rollbackLvalDetaches();
        frame.ip = ip;
        keel::SmallString<64> id = mle.identifier().empty()
                                       ? keel::SmallString<64>("numkit:error")
                                       : mle.identifier().clone();
        if (id != "numkit:interrupted" && id != "numkit:ExecutionTimeout"
            && dispatchTryCatch(mle.what(), id.c_str()))
            goto enter_frame;
        enrichError(mle, ip, chunk);
        if (stopOnError_ && debugCtl()) {
            // dbstop if error: pause at the failing instruction with frames
            // intact; resumeExecution() rethrows the stored exception later.
            errorPauseMsg_.assign(mle.what());
            pausedError_ = std::current_exception();
            atErrorPause_ = true;
            return ExecStatus::Paused;
        }
        throw;
    } catch (const std::exception &ex) {
        rollbackLvalDetaches();
        frame.ip = ip;
        if (dispatchTryCatch(ex.what(), "numkit:error"))
            goto enter_frame;
        if (stopOnError_ && debugCtl()) {
            errorPauseMsg_.assign(ex.what());
            pausedError_ = std::current_exception();
            atErrorPause_ = true;
            return ExecStatus::Paused;
        }
        enrichAndThrow(ex, ip, chunk);
    }

    // Fell off end of bytecode — implicit return empty
    popCallFrame(Value());
    goto enter_frame;
    } // scope for frame locals
}


} // namespace numkit
