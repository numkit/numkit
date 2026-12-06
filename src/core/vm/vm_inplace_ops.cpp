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
#include <numkit/ops/binary_ops.hpp>
#include <numkit/ops/parallel_for.hpp>

#include "core/vm/vm_internal.hpp"

namespace numkit {


static bool mapDoubleBinOp(OpCode op, bool hasScalarOperand, bool rhsIsScalar,
                           ops::detail::DoubleBinOp &out) noexcept
{
    switch (op) {
    case OpCode::ADD:   out = ops::detail::DoubleBinOp::Plus;    return true;
    case OpCode::SUB:   out = ops::detail::DoubleBinOp::Minus;   return true;
    case OpCode::EMUL:  out = ops::detail::DoubleBinOp::Times;   return true;
    case OpCode::ERDIV: out = ops::detail::DoubleBinOp::Rdivide; return true;
    case OpCode::MUL:
        if (!hasScalarOperand) return false;
        out = ops::detail::DoubleBinOp::Times;
        return true;
    case OpCode::RDIV:
        if (!rhsIsScalar) return false;
        out = ops::detail::DoubleBinOp::Rdivide;
        return true;
    default:
        return false;
    }
}

bool tryInPlaceBinaryOp(Value &dst, OpCode op,
                               const Value &lhs, const Value &rhs,
                               keel::Allocator *mr)
{
    if (!dst.hasHeap() || dst.heapRefCount() != 1 || dst.heapDims().numel() == 0)
        return false;

    const bool lhsScalar = isArithScalar(lhs);
    const bool rhsScalar = isArithScalar(rhs);
    ops::detail::DoubleBinOp bop{};

    if (dst.isHeapDouble()) {
        if (!mapDoubleBinOp(op, lhsScalar || rhsScalar, rhsScalar, bop))
            return false;

        if (lhs.isHeapDouble() && rhs.isHeapDouble()) {
            if (dst.heapDims() == lhs.heapDims() && dst.heapDims() == rhs.heapDims()) {
                const keel::usize n = dst.heapDims().numel();
                const keel::f64 *a = lhs.doubleDataFast();
                const keel::f64 *b = rhs.doubleDataFast();
                keel::f64 *o = dst.doubleDataMutFast();
                switch (bop) {
                case ops::detail::DoubleBinOp::Plus:    ops::detail::plusLoop(a, b, o, n);    return true;
                case ops::detail::DoubleBinOp::Minus:   ops::detail::minusLoop(a, b, o, n);   return true;
                case ops::detail::DoubleBinOp::Times:   ops::detail::timesLoop(a, b, o, n);   return true;
                case ops::detail::DoubleBinOp::Rdivide: ops::detail::rdivideLoop(a, b, o, n); return true;
                }
            }
            // 2D implicit-expansion broadcast into pre-allocated matching dst buffer
            if (dst.heapDims().ndim() <= 2 && lhs.heapDims().ndim() <= 2 && rhs.heapDims().ndim() <= 2
                && dst.doubleDataFast() != lhs.doubleDataFast()
                && dst.doubleDataFast() != rhs.doubleDataFast()) {
                const keel::usize ar = lhs.heapDims().rows(), ac = lhs.heapDims().cols();
                const keel::usize br = rhs.heapDims().rows(), bc = rhs.heapDims().cols();
                if ((ar == br || ar == 1 || br == 1) && (ac == bc || ac == 1 || bc == 1)) {
                    const keel::usize outR = (ar == 0 || br == 0) ? 0 : keel::max(ar, br);
                    const keel::usize outC = (ac == 0 || bc == 0) ? 0 : keel::max(ac, bc);
                    if (outR > 0 && outC > 0
                        && dst.heapDims().rows() == outR && dst.heapDims().cols() == outC) {
                        ops::detail::broadcastDoubleLoop(bop,
                                                         lhs.doubleDataFast(), ar, ac,
                                                         rhs.doubleDataFast(), br, bc,
                                                         dst.doubleDataMutFast(), outR, outC);
                        return true;
                    }
                }
            }
            return false;
        }

        if (lhsScalar && rhs.isHeapDouble() && dst.heapDims() == rhs.heapDims()) {
            const keel::usize n = dst.heapDims().numel();
            const keel::f64 sv = asScalar(lhs);
            ops::detail::broadcastDoubleLoop(bop, &sv, 1, 1,
                                             rhs.doubleDataFast(), n, 1,
                                             dst.doubleDataMutFast(), n, 1);
            return true;
        }

        if (lhs.isHeapDouble() && rhsScalar && dst.heapDims() == lhs.heapDims()) {
            const keel::usize n = dst.heapDims().numel();
            const keel::f64 sv = asScalar(rhs);
            ops::detail::broadcastDoubleLoop(bop, lhs.doubleDataFast(), n, 1,
                                             &sv, 1, 1,
                                             dst.doubleDataMutFast(), n, 1);
            return true;
        }

        return false;
    }

    // ── SINGLE in-place fast path ───────────────────────────────────────
    if (dst.isHeapType(ValueType::SINGLE)) {
        const bool lhsSingleS = lhs.isHeapType(ValueType::SINGLE) && lhs.isScalar();
        const bool rhsSingleS = rhs.isHeapType(ValueType::SINGLE) && rhs.isScalar();
        const bool anyS = lhsScalar || rhsScalar || lhsSingleS || rhsSingleS;
        const bool rS   = rhsScalar || rhsSingleS;
        if (!mapDoubleBinOp(op, anyS, rS, bop))
            return false;

        if (lhs.isHeapType(ValueType::SINGLE) && rhs.isHeapType(ValueType::SINGLE)
            && dst.heapDims() == lhs.heapDims() && dst.heapDims() == rhs.heapDims()) {
            const keel::usize n = dst.heapDims().numel();
            const keel::f32 *a = lhs.singleData();
            const keel::f32 *b = rhs.singleData();
            keel::f32 *o = dst.singleDataMut();
            numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) noexcept {
                    switch (bop) {
                    case ops::detail::DoubleBinOp::Plus:
                        for (keel::usize i = s; i < e; ++i) o[i] = a[i] + b[i];
                        break;
                    case ops::detail::DoubleBinOp::Minus:
                        for (keel::usize i = s; i < e; ++i) o[i] = a[i] - b[i];
                        break;
                    case ops::detail::DoubleBinOp::Times:
                        for (keel::usize i = s; i < e; ++i) o[i] = a[i] * b[i];
                        break;
                    case ops::detail::DoubleBinOp::Rdivide:
                        for (keel::usize i = s; i < e; ++i) o[i] = a[i] / b[i];
                        break;
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        }
        if ((lhsScalar || lhsSingleS) && rhs.isHeapType(ValueType::SINGLE)
            && dst.heapDims() == rhs.heapDims()) {
            const keel::usize n = dst.heapDims().numel();
            const keel::f32 sv = lhsSingleS ? lhs.singleData()[0] : keel::as<keel::f32>(asScalar(lhs));
            const keel::f32 *b = rhs.singleData();
            keel::f32 *o = dst.singleDataMut();
            numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) noexcept {
                    switch (bop) {
                    case ops::detail::DoubleBinOp::Plus:
                        for (keel::usize i = s; i < e; ++i) o[i] = sv + b[i];
                        break;
                    case ops::detail::DoubleBinOp::Minus:
                        for (keel::usize i = s; i < e; ++i) o[i] = sv - b[i];
                        break;
                    case ops::detail::DoubleBinOp::Times:
                        for (keel::usize i = s; i < e; ++i) o[i] = sv * b[i];
                        break;
                    case ops::detail::DoubleBinOp::Rdivide:
                        for (keel::usize i = s; i < e; ++i) o[i] = sv / b[i];
                        break;
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        }
        if (lhs.isHeapType(ValueType::SINGLE) && (rhsScalar || rhsSingleS)
            && dst.heapDims() == lhs.heapDims()) {
            const keel::usize n = dst.heapDims().numel();
            const keel::f32 sv = rhsSingleS ? rhs.singleData()[0] : keel::as<keel::f32>(asScalar(rhs));
            const keel::f32 *a = lhs.singleData();
            keel::f32 *o = dst.singleDataMut();
            numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) noexcept {
                    switch (bop) {
                    case ops::detail::DoubleBinOp::Plus:
                        for (keel::usize i = s; i < e; ++i) o[i] = a[i] + sv;
                        break;
                    case ops::detail::DoubleBinOp::Minus:
                        for (keel::usize i = s; i < e; ++i) o[i] = a[i] - sv;
                        break;
                    case ops::detail::DoubleBinOp::Times:
                        for (keel::usize i = s; i < e; ++i) o[i] = a[i] * sv;
                        break;
                    case ops::detail::DoubleBinOp::Rdivide:
                        for (keel::usize i = s; i < e; ++i) o[i] = a[i] / sv;
                        break;
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        }
        return false;
    }

    // ── COMPLEX (incl. mixed real/complex) in-place fast path ───────────
    if (dst.isHeapType(ValueType::COMPLEX) && !dst.isSingleComplex()) {
        if (!lhs.isComplex() && !rhs.isComplex())
            return false;
        auto isCxCompatible = [](const Value &v) noexcept -> bool {
            if (v.isSingleComplex()) return false;
            return v.isComplex() || v.isDoubleScalar()
                || v.isHeapDouble();
        };
        if (!isCxCompatible(lhs) || !isCxCompatible(rhs))
            return false;

        const bool lSc = lhs.isScalar();
        const bool rSc = rhs.isScalar();
        if (!mapDoubleBinOp(op, lSc || rSc, rSc, bop))
            return false;
        const auto cbop = static_cast<ops::detail::ComplexBinOp>(bop);

        auto bindCxOperand = [](const Value &v, keel::c64 &scBuf,
                                const void *&ptr, ops::detail::ComplexOperandTag &tag) noexcept {
            if (v.isComplex()) {
                if (v.isScalar()) {
                    scBuf = v.complexData()[0];
                    ptr   = &scBuf;
                } else {
                    ptr = v.complexData();
                }
                tag = ops::detail::ComplexOperandTag::Complex;
            } else if (v.isDoubleScalar()) {
                scBuf = keel::c64(v.scalarVal(), 0.0);
                ptr   = &scBuf;
                tag   = ops::detail::ComplexOperandTag::Complex;
            } else {
                ptr = v.doubleDataFast();
                tag = ops::detail::ComplexOperandTag::Double;
            }
        };

        keel::c64 scA{}, scB{};
        const void *pa = nullptr, *pb = nullptr;
        ops::detail::ComplexOperandTag ta{}, tb{};
        bindCxOperand(lhs, scA, pa, ta);
        bindCxOperand(rhs, scB, pb, tb);

        if (!lSc && !rSc && dst.heapDims() == lhs.dims() && dst.heapDims() == rhs.dims()) {
            const keel::usize n = dst.heapDims().numel();
            const bool anyImag = ops::detail::broadcastComplexLoop(
                cbop, pa, ta, n, 1u, pb, tb, n, 1u, dst.complexDataMut(), n, 1u);
            if (!anyImag)
                dst = narrowComplex(keel::move(dst), mr);
            return true;
        }
        if (lSc && !rSc && dst.heapDims() == rhs.dims()) {
            const keel::usize n = dst.heapDims().numel();
            const bool anyImag = ops::detail::broadcastComplexLoop(
                cbop, pa, ta, 1u, 1u, pb, tb, n, 1u, dst.complexDataMut(), n, 1u);
            if (!anyImag)
                dst = narrowComplex(keel::move(dst), mr);
            return true;
        }
        if (!lSc && rSc && dst.heapDims() == lhs.dims()) {
            const keel::usize n = dst.heapDims().numel();
            const bool anyImag = ops::detail::broadcastComplexLoop(
                cbop, pa, ta, n, 1u, pb, tb, 1u, 1u, dst.complexDataMut(), n, 1u);
            if (!anyImag)
                dst = narrowComplex(keel::move(dst), mr);
            return true;
        }
        if (!lSc && !rSc && dst.heapDims().ndim() <= 2
            && lhs.dims().ndim() <= 2 && rhs.dims().ndim() <= 2
            && dst.rawData() != lhs.rawData() && dst.rawData() != rhs.rawData()) {
            const keel::usize ar = lhs.dims().rows(), ac = lhs.dims().cols();
            const keel::usize br = rhs.dims().rows(), bc = rhs.dims().cols();
            if ((ar == br || ar == 1u || br == 1u) && (ac == bc || ac == 1u || bc == 1u)) {
                const keel::usize outR = (ar == 0u || br == 0u) ? 0u : keel::max(ar, br);
                const keel::usize outC = (ac == 0u || bc == 0u) ? 0u : keel::max(ac, bc);
                if (outR > 0u && outC > 0u
                    && dst.heapDims().rows() == outR && dst.heapDims().cols() == outC) {
                    const bool anyImag = ops::detail::broadcastComplexLoop(
                        cbop, pa, ta, ar, ac, pb, tb, br, bc, dst.complexDataMut(), outR, outC);
                    if (!anyImag)
                        dst = narrowComplex(keel::move(dst), mr);
                    return true;
                }
            }
        }
    }

    return false;
}

static Value allocOrReuseLikeTyped(Value &dst, const Dims &targetDims, ValueType vt, keel::Allocator *mr)
{
    if (dst.isHeapType(vt) && !dst.isSingleComplex() && dst.heapRefCount() == 1 && dst.heapDims() == targetDims)
        return keel::move(dst);
    if (targetDims.ndim() <= 2)
        return Value::matrixUninit(targetDims.rows(), targetDims.cols(), vt, mr);
    if (targetDims.ndim() == 3)
        return Value::matrix3dUninit(targetDims.rows(), targetDims.cols(), targetDims.pages(),
                                     vt, mr);
    keel::usize buf[Dims::kMaxRank];
    const keel::i32 nd = targetDims.ndim();
    for (keel::i32 i = 0; i < nd; ++i)
        buf[i] = targetDims.dim(i);
    return Value::matrixNDUninit(buf, nd, vt, mr);
}

// Single-pass IEEE-exact two-step MAC (`out = acc ± mulA * mulB`, no FMA) with dst reuse.
bool tryVectorMulAddSub(Value &dst, bool isPlus, bool isElemwise,
                               const Value &acc, const Value &mulA, const Value &mulB,
                               keel::Allocator *mr)
{
    const bool accS = isArithScalar(acc);
    const bool aS   = isArithScalar(mulA);
    const bool bS   = isArithScalar(mulB);

    const bool accH = acc.isHeapDouble();
    const bool aH   = mulA.isHeapDouble();
    const bool bH   = mulB.isHeapDouble();

    if ((accS || accH) && (aS || aH) && (bS || bH)) {
        // Matrix '*' requires at least one of (mulA, mulB) to be scalar
        if (!isElemwise && !aS && !bS)
            return false;

        const Dims *shape = nullptr;
        if (accH) shape = &acc.heapDims();
        if (aH) {
            if (shape && !(*shape == mulA.heapDims())) return false;
            shape = &mulA.heapDims();
        }
        if (bH) {
            if (shape && !(*shape == mulB.heapDims())) return false;
            shape = &mulB.heapDims();
        }
        if (!shape || shape->numel() <= 1)
            return false;

        const keel::usize n = shape->numel();
        const keel::f64 accVal = accS ? asScalar(acc) : 0.0;
        const keel::f64 aVal   = aS   ? asScalar(mulA) : 0.0;
        const keel::f64 bVal   = bS   ? asScalar(mulB) : 0.0;
        const keel::f64 *accPtr = accH ? acc.doubleDataFast()  : nullptr;
        const keel::f64 *aPtr   = aH   ? mulA.doubleDataFast() : nullptr;
        const keel::f64 *bPtr   = bH   ? mulB.doubleDataFast() : nullptr;

        Value outVal = allocOrReuseLikeTyped(dst, *shape, ValueType::DOUBLE, mr);
        keel::f64 *out = outVal.doubleDataMutFast();

        auto runRange = [=](keel::usize s, keel::usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            if (accPtr && aS && bPtr) {
                if (isPlus) {
                    for (keel::usize i = s; i < e; ++i)
                        out[i] = accPtr[i] + (aVal * bPtr[i]);
                } else {
                    for (keel::usize i = s; i < e; ++i)
                        out[i] = accPtr[i] - (aVal * bPtr[i]);
                }
            } else if (accPtr && aPtr && bS) {
                if (isPlus) {
                    for (keel::usize i = s; i < e; ++i)
                        out[i] = accPtr[i] + (aPtr[i] * bVal);
                } else {
                    for (keel::usize i = s; i < e; ++i)
                        out[i] = accPtr[i] - (aPtr[i] * bVal);
                }
            } else if (accPtr && aPtr && bPtr) {
                if (isPlus) {
                    for (keel::usize i = s; i < e; ++i)
                        out[i] = accPtr[i] + (aPtr[i] * bPtr[i]);
                } else {
                    for (keel::usize i = s; i < e; ++i)
                        out[i] = accPtr[i] - (aPtr[i] * bPtr[i]);
                }
            } else {
                const keel::f64 prodConst = aVal * bVal;
                for (keel::usize i = s; i < e; ++i) {
                    const keel::f64 av = accPtr ? accPtr[i] : accVal;
                    const keel::f64 pr = (aPtr && bPtr) ? (aPtr[i] * bPtr[i])
                                       : (aPtr ? (aPtr[i] * bVal)
                                       : (bPtr ? (aVal * bPtr[i]) : prodConst));
                    out[i] = isPlus ? (av + pr) : (av - pr);
                }
            }
        };

        if (n >= 262144) {
            keel::parallel_for(n, keel::usize{65536}, runRange);
        } else {
            runRange(0, n);
        }

        dst = keel::move(outVal);
        return true;
    }

    // ── SINGLE MAC (`out = acc ± mulA * mulB`) with dst reuse ───────────
    if (!acc.isComplex() && !mulA.isComplex() && !mulB.isComplex()
        && (acc.isHeapType(ValueType::SINGLE) || mulA.isHeapType(ValueType::SINGLE)
            || mulB.isHeapType(ValueType::SINGLE))) {
        auto isSglCompatible = [](const Value &v) noexcept -> bool {
            return isArithScalar(v) || v.isHeapType(ValueType::SINGLE);
        };
        if (isSglCompatible(acc) && isSglCompatible(mulA) && isSglCompatible(mulB)) {
            const bool accSc = acc.isScalar();
            const bool aSc   = mulA.isScalar();
            const bool bSc   = mulB.isScalar();
            if (!isElemwise && !aSc && !bSc)
                return false;

            const Dims *shape = nullptr;
            if (!accSc) shape = &acc.heapDims();
            if (!aSc) {
                if (shape && !(*shape == mulA.heapDims())) return false;
                shape = &mulA.heapDims();
            }
            if (!bSc) {
                if (shape && !(*shape == mulB.heapDims())) return false;
                shape = &mulB.heapDims();
            }
            if (!shape || shape->numel() <= 1)
                return false;

            auto readF32Sc = [](const Value &v) noexcept -> keel::f32 {
                return v.isHeapType(ValueType::SINGLE) ? v.singleData()[0]
                                                       : keel::as<keel::f32>(asScalar(v));
            };
            const keel::usize n   = shape->numel();
            const keel::f32 accSv = accSc ? readF32Sc(acc)  : 0.0f;
            const keel::f32 aSv   = aSc   ? readF32Sc(mulA) : 0.0f;
            const keel::f32 bSv   = bSc   ? readF32Sc(mulB) : 0.0f;
            const keel::f32 *accP = (!accSc && acc.isHeapType(ValueType::SINGLE))  ? acc.singleData()  : nullptr;
            const keel::f32 *aP   = (!aSc   && mulA.isHeapType(ValueType::SINGLE)) ? mulA.singleData() : nullptr;
            const keel::f32 *bP   = (!bSc   && mulB.isHeapType(ValueType::SINGLE)) ? mulB.singleData() : nullptr;
            if ((!accSc && !accP) || (!aSc && !aP) || (!bSc && !bP))
                return false;

            Value outVal = allocOrReuseLikeTyped(dst, *shape, ValueType::SINGLE, mr);
            keel::f32 *out = outVal.singleDataMut();
            numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    for (keel::usize i = s; i < e; ++i) {
                        const keel::f32 av = accP ? accP[i] : accSv;
                        const keel::f32 xv = aP   ? aP[i]   : aSv;
                        const keel::f32 yv = bP   ? bP[i]   : bSv;
                        const keel::f32 pr = xv * yv;
                        out[i] = isPlus ? (av + pr) : (av - pr);
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            dst = keel::move(outVal);
            return true;
        }
    }

    // ── COMPLEX / Mixed Real-Complex MAC (`out = acc ± mulA * mulB`) ────
    if ((acc.isComplex() || mulA.isComplex() || mulB.isComplex())
        && !acc.isSingleComplex() && !mulA.isSingleComplex() && !mulB.isSingleComplex()) {
        auto isCxCompatible = [](const Value &v) noexcept -> bool {
            return v.isComplex() || isArithScalar(v) || v.isHeapDouble();
        };
        if (isCxCompatible(acc) && isCxCompatible(mulA) && isCxCompatible(mulB)) {
            const bool accSc = acc.isScalar();
            const bool aSc   = mulA.isScalar();
            const bool bSc   = mulB.isScalar();
            if (!isElemwise && !aSc && !bSc)
                return false;

            const Dims *shape = nullptr;
            if (!accSc) shape = &acc.heapDims();
            if (!aSc) {
                if (shape && !(*shape == mulA.heapDims())) return false;
                shape = &mulA.heapDims();
            }
            if (!bSc) {
                if (shape && !(*shape == mulB.heapDims())) return false;
                shape = &mulB.heapDims();
            }
            if (!shape || shape->numel() <= 1)
                return false;

            auto readCxSc = [](const Value &v) noexcept -> keel::c64 {
                return v.isComplex() ? v.complexData()[0] : keel::c64(asScalar(v), 0.0);
            };
            const keel::usize n    = shape->numel();
            const keel::c64 accSv  = accSc ? readCxSc(acc)  : keel::c64{};
            const keel::c64 aSv    = aSc   ? readCxSc(mulA) : keel::c64{};
            const keel::c64 bSv    = bSc   ? readCxSc(mulB) : keel::c64{};
            const keel::c64 *accCx = (!accSc && acc.isComplex())  ? acc.complexData()     : nullptr;
            const keel::f64 *accRe = (!accSc && !acc.isComplex()) ? acc.doubleDataFast()  : nullptr;
            const keel::c64 *aCx   = (!aSc   && mulA.isComplex()) ? mulA.complexData()    : nullptr;
            const keel::f64 *aRe   = (!aSc   && !mulA.isComplex())? mulA.doubleDataFast() : nullptr;
            const keel::c64 *bCx   = (!bSc   && mulB.isComplex()) ? mulB.complexData()    : nullptr;
            const keel::f64 *bRe   = (!bSc   && !mulB.isComplex())? mulB.doubleDataFast() : nullptr;

            Value outVal = allocOrReuseLikeTyped(dst, *shape, ValueType::COMPLEX, mr);
            keel::c64 *out = outVal.complexDataMut();
            keel::Atomic<keel::u8> anyImag(0u);

            numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
                [&](keel::usize s, keel::usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    bool localImag = false;
                    if (accCx && aCx && bCx) {
                        if (isPlus) {
                            for (keel::usize i = s; i < e; ++i) {
                                const keel::c64 v = accCx[i] + (aCx[i] * bCx[i]);
                                if (v.imag() != 0.0) localImag = true;
                                out[i] = v;
                            }
                        } else {
                            for (keel::usize i = s; i < e; ++i) {
                                const keel::c64 v = accCx[i] - (aCx[i] * bCx[i]);
                                if (v.imag() != 0.0) localImag = true;
                                out[i] = v;
                            }
                        }
                    } else {
                        for (keel::usize i = s; i < e; ++i) {
                            const keel::c64 av = accCx ? accCx[i] : (accRe ? keel::c64(accRe[i], 0.0) : accSv);
                            const keel::c64 xv = aCx   ? aCx[i]   : (aRe   ? keel::c64(aRe[i], 0.0)   : aSv);
                            const keel::c64 yv = bCx   ? bCx[i]   : (bRe   ? keel::c64(bRe[i], 0.0)   : bSv);
                            const keel::c64 pr = xv * yv;
                            const keel::c64 v  = isPlus ? (av + pr) : (av - pr);
                            if (v.imag() != 0.0) localImag = true;
                            out[i] = v;
                        }
                    }
                    if (localImag && anyImag.load(keel::MemoryOrder::Relaxed) == 0u)
                        anyImag.store(1u, keel::MemoryOrder::Relaxed);
                },
                numkit::detail::kElementwiseMaxWorkers);

            if (anyImag.load(keel::MemoryOrder::Relaxed) == 0u)
                outVal = narrowComplex(keel::move(outVal), mr);
            dst = keel::move(outVal);
            return true;
        }
    }

    return false;
}


// ============================================================
// Internal dispatch — Value directly, scalar fast paths
// ============================================================

void VM::rollbackLvalDetaches()
{
    while (!lvalDetaches_.empty()) {
        LvalDetach d = keel::move(lvalDetaches_.back());
        lvalDetaches_.pop_back();
        if (d.containerRegAbs < regStack_.size() && d.valRegAbs < regStack_.size()) {
            Value &cont = regStack_[d.containerRegAbs];
            Value &val = regStack_[d.valRegAbs];
            if (d.kind == LvalDetach::Kind::Field) {
                if (cont.isStruct() && !cont.isStructArray())
                    cont.field(d.fieldName) = keel::move(val);
            } else {
                if (cont.isCell() && d.cellLinearIdx < cont.numel())
                    cont.cellAt(d.cellLinearIdx) = keel::move(val);
            }
        }
    }
}


} // namespace numkit
