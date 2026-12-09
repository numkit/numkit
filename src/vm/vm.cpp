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
#include <keel/utf8.h>
#include "vm/vm.hpp"
#include <numkit/value/error.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/index.hpp>
#include <numkit/sys/ops.hpp>

#include "vm/vm_internal.hpp"

namespace numkit {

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
            case OpCode::LOAD_END:
                execLoadEnd(I, R);
                break;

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
                        R[I.a] = engine_.callMtimesTransposed(va, trA, vb, trB, engine_.mr_);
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
                    execMulAddSubSlow(I, R);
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
            case OpCode::FOR_INIT_RANGE:
                if (execForInitRange(I, R, chunk, ip, dbgCtl)) {
                    ip += I.d;
                    continue;
                }
                break;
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
            case OpCode::COLON:
            case OpCode::COLON3:
                execColonOp(I, R);
                break;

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
                if (execIndexGetSlow(I, R, frame, ip))
                    goto enter_frame;
                break;
            }
            case OpCode::INDEX_GET_2D: {
                const Value &mv = R[I.b];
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
                if (execIndexGet2DSlow(I, R, frame, ip))
                    goto enter_frame;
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
                if (execRowGetSlow(I, R, frame, ip))
                    goto enter_frame;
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
                if (execColGetSlow(I, R, frame, ip))
                    goto enter_frame;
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
            case OpCode::INDEX_GET_ND:
                if (execIndexGetND(I, R, frame, ip))
                    goto enter_frame;
                break;
            case OpCode::INDEX_SET_ND:
                if (execIndexSetND(I, R, frame, ip))
                    goto enter_frame;
                break;

            // ── Index delete (v(idx) = []) ──────────────────────
            case OpCode::INDEX_DELETE:
            case OpCode::INDEX_DELETE_2D:
            case OpCode::INDEX_DELETE_ND:
                execIndexDeleteOp(I, R);
                break;

            // ── Struct field access ──────────────────────────────
            case OpCode::FIELD_GET:
                if (execFieldGet(I.a, I.b, chunk.strings[I.d], R, frame, ip))
                    goto enter_frame;
                break;
            case OpCode::FIELD_GET_OR_CREATE:
                execFieldGetOrCreate(I.a, I.b, chunk.strings[I.d], R);
                break;
            case OpCode::FIELD_SET:
                if (execFieldSet(I.a, I.b, chunk.strings[I.d], R, frame, ip))
                    goto enter_frame;
                break;
            case OpCode::FIELD_GET_DYN:
                if (execFieldGet(I.a, I.b, R[I.c].asStringRef(), R, frame, ip))
                    goto enter_frame;
                break;
            case OpCode::FIELD_GET_OR_CREATE_DYN:
                execFieldGetOrCreate(I.a, I.b, R[I.c].asStringRef(), R);
                break;
            case OpCode::FIELD_SET_DYN:
                if (execFieldSet(I.a, I.c, R[I.b].asStringRef(), R, frame, ip))
                    goto enter_frame;
                break;

            // ── Struct-element, lval-unshare & closure/upvalue ops ─
            case OpCode::STRUCT_ELEM_FIELD_SET:
            case OpCode::STRUCT_ELEM_GET_OR_CREATE:
            case OpCode::STRUCT_ELEM_SET:
            case OpCode::LVAL_UNSHARE_FIELD:
            case OpCode::LVAL_UNSHARE_CELL:
            case OpCode::CLOSURE_MAKE:
            case OpCode::UPVAL_NEW:
            case OpCode::UPVAL_LOAD:
            case OpCode::UPVAL_STORE:
                execStructAndUpvalOp(I, R, frame, chunk);
                break;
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
            case OpCode::CALL_SUPER_CTOR:
                frame.ip = ip;
                execCallSuperCtor(I, R, chunk);
                break;
            case OpCode::CALL_SUPER_METHOD:
                frame.ip = ip;
                execCallSuperMethod(I, R, chunk);
                break;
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

            case OpCode::CALL_INDIRECT_FLATTEN:
                frame.ip = ip;
                if (execCallIndirectFlatten(I, R, frame, ip))
                    goto enter_frame;
                break;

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

            case OpCode::ASSERT_DEF:
                if (I.c == 0 && !R[I.a].isUnset() && !R[I.a].isDeleted())
                    break;
                if (execAssertDef(I, R, frame, ip, chunk))
                    goto enter_frame;
                break;

            case OpCode::CLEAR_VAR:
                R[I.a] = Value::deleted();
                break;

            case OpCode::CLEAR_DYN:
                execClearDyn(I, R, frame, chunk);
                break;

            case OpCode::EXIST_VAR:
                execExistVar(I, R, frame, chunk);
                break;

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

            case OpCode::THROW:
                execThrowOp(I, R);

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
