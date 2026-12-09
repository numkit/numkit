// src/builtin/elfun/vmath_dispatch.hpp
//
// Shared Value <-> keel::vmath dispatch helpers for numkit::builtin:
//   - Zero-memset uninitialized output allocation (`createLikeUninit`) + buffer
//     stealing from `hint` across DOUBLE, SINGLE, and COMPLEX.
//   - Native f32, f64, and c64 SIMD + parallel execution via keel::vmath.
//   - Single-pass optimistic domain checking (`try_*`) with exact reference engine branch
//     cuts on out-of-domain real -> complex promotion.

#pragma once

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/format.h>
#include <keel/ref.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::vmath_detail {

inline constexpr keel::usize kCxParallelThreshold = 4096;

inline bool canStealHint(const Value &x, ValueType outType, const Value *hint) noexcept
{
    if (!hint || hint == &x)
        return false;
    if (!hint->isHeapType(outType) || hint->heapRefCount() != 1 || hint->dims() != x.dims())
        return false;
    if (x.hasHeap() && hint->rawData() == x.rawData())
        return false;
    return true;
}

inline Value allocOrSteal(const Value &x, ValueType outType, Value *hint,
                          keel::Allocator *mr)
{
    if (x.numel() == 0u)
        return createLike(x, outType, mr);
    if (canStealHint(x, outType, hint))
        return keel::move(*hint);
    return createLikeUninit(x, outType, mr);
}

inline Value finishComplexResult(Value &&r, keel::Allocator *mr)
{
    const keel::usize n = r.numel();
    if (n == 0u)
        return keel::move(r);
    if (r.type() == ValueType::COMPLEX_SINGLE) {
        if (!keel::vmath::all_imag_zero(r.complexSingleData(), n))
            return keel::move(r);
        return narrowComplex(keel::move(r), mr);
    }
    if (!keel::vmath::all_imag_zero(r.complexData(), n))
        return keel::move(r);
    return narrowComplex(keel::move(r), mr);
}

template <typename ComplexScalarFn>
inline Value dispatchComplexScalarLoop(const Value &x, Value *hint,
                                       ComplexScalarFn cxScalarFn, keel::Allocator *mr)
{
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        if (x.isScalar()) {
            const keel::c64 w = cxScalarFn(x.toComplex());
            return narrowComplex(
                Value::complexSingleScalar(keel::as<keel::f32>(w.real()),
                                           keel::as<keel::f32>(w.imag()), mr),
                mr);
        }
        Value r = allocOrSteal(x, ValueType::COMPLEX_SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0u)
            return r;
        sys::runValueUnaryMap(
            x.complexSingleData(), r.complexSingleDataMut(), n,
            [cxScalarFn](const keel::c32 &z) -> keel::c32 {
                const keel::c64 w = cxScalarFn(
                    keel::c64(keel::as<keel::f64>(z.real()), keel::as<keel::f64>(z.imag())));
                return keel::c32(keel::as<keel::f32>(w.real()), keel::as<keel::f32>(w.imag()));
            },
            kCxParallelThreshold);
        return finishComplexResult(keel::move(r), mr);
    }
    if (x.isScalar())
        return narrowComplex(Value::complexScalar(cxScalarFn(x.toComplex()), mr), mr);

    Value r = allocOrSteal(x, ValueType::COMPLEX, hint, mr);
    const keel::usize n = r.numel();
    if (n == 0u)
        return r;
    sys::runValueUnaryMap(x.complexData(), r.complexDataMut(), n, cxScalarFn, kCxParallelThreshold);
    return finishComplexResult(keel::move(r), mr);
}

template <typename ComplexBatchFn, typename ComplexScalarFn>
inline Value dispatchComplexBatch(const Value &x, Value *hint,
                                  ComplexBatchFn cxBatchFn, ComplexScalarFn cxScalarFn,
                                  keel::Allocator *mr)
{
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        Value r = allocOrSteal(x, ValueType::COMPLEX_SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0u)
            return r;
        cxBatchFn(x.complexSingleData(), r.complexSingleDataMut(), n);
        return finishComplexResult(keel::move(r), mr);
    }
    if (x.isScalar())
        return narrowComplex(Value::complexScalar(cxScalarFn(x.toComplex()), mr), mr);

    Value r = allocOrSteal(x, ValueType::COMPLEX, hint, mr);
    const keel::usize n = r.numel();
    if (n == 0u)
        return r;
    cxBatchFn(x.complexData(), r.complexDataMut(), n);
    return finishComplexResult(keel::move(r), mr);
}

template <typename F32BatchFn, typename F64BatchFn, typename ScalarF64Fn>
inline Value dispatchRealOnlyUnary(const Value &x, Value *hint,
                                   F32BatchFn f32Fn, F64BatchFn f64Fn,
                                   ScalarF64Fn s64Fn, keel::Allocator *mr)
{
    if (x.type() == ValueType::SINGLE) {
        Value r = allocOrSteal(x, ValueType::SINGLE, hint, mr);
        if (r.numel() > 0)
            f32Fn(x.singleData(), r.singleDataMut(), r.numel());
        return r;
    }
    if (x.type() == ValueType::DOUBLE) {
        if (x.isScalar())
            return Value::scalar(s64Fn(x.toScalar()), mr);
        Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (r.numel() > 0)
            f64Fn(x.doubleData(), r.doubleDataMut(), r.numel());
        return r;
    }
    if (x.isScalar())
        return Value::scalar(s64Fn(x.toScalar()), mr);
    Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    const keel::usize n = r.numel();
    if (n == 0)
        return r;
    keel::f64 *dst = r.doubleDataMut();
    x.copyAsDouble(dst);
    f64Fn(dst, dst, n);
    return r;
}

template <typename F32BatchFn, typename F64BatchFn, typename ScalarF64Fn, typename ComplexScalarFn>
inline Value dispatchTotalUnary(const Value &x, Value *hint,
                                F32BatchFn f32Fn, F64BatchFn f64Fn,
                                ScalarF64Fn s64Fn, ComplexScalarFn cxScalarFn,
                                keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexScalarLoop(x, hint, cxScalarFn, mr);
    return dispatchRealOnlyUnary(x, hint, f32Fn, f64Fn, s64Fn, mr);
}

template <typename F32BatchFn, typename F64BatchFn, typename ComplexBatchFn,
          typename ScalarF64Fn, typename ComplexScalarFn>
inline Value dispatchTotalSimdCxUnary(const Value &x, Value *hint,
                                      F32BatchFn f32Fn, F64BatchFn f64Fn,
                                      ComplexBatchFn cxBatchFn,
                                      ScalarF64Fn s64Fn, ComplexScalarFn cxScalarFn,
                                      keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexBatch(x, hint, cxBatchFn, cxScalarFn, mr);
    return dispatchRealOnlyUnary(x, hint, f32Fn, f64Fn, s64Fn, mr);
}

template <typename RealToCxFn>
inline Value promoteRealArrayToComplex(const Value &x, RealToCxFn realToCxFn, keel::Allocator *mr)
{
    if (x.type() == ValueType::SINGLE) {
        Value cx = createLikeUninit(x, ValueType::COMPLEX_SINGLE, mr);
        const keel::usize n = cx.numel();
        if (n == 0u)
            return cx;
        sys::runValueUnaryMap(
            x.singleData(), cx.complexSingleDataMut(), n,
            [realToCxFn](keel::f32 v) -> keel::c32 {
                const keel::c64 w = realToCxFn(keel::as<keel::f64>(v));
                return keel::c32(keel::as<keel::f32>(w.real()), keel::as<keel::f32>(w.imag()));
            },
            kCxParallelThreshold);
        return cx;
    }
    if (x.isScalar())
        return Value::complexScalar(realToCxFn(x.toScalar()), mr);

    Value cx = createLikeUninit(x, ValueType::COMPLEX, mr);
    const keel::usize n = cx.numel();
    if (n == 0u)
        return cx;

    keel::c64 *dst = cx.complexDataMut();
    if (x.type() == ValueType::DOUBLE) {
        sys::runValueUnaryMap(x.doubleData(), dst, n, realToCxFn, kCxParallelThreshold);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        sys::runValueUnaryMap(xv.data(), dst, n, realToCxFn, kCxParallelThreshold);
    }
    return cx;
}

template <typename TryF32Fn, typename TryF64Fn, typename InDomFn,
          typename ScalarF64Fn, typename RealToCxFn, typename ComplexScalarFn>
inline Value dispatchTryDomainUnary(const Value &x, Value *hint,
                                    TryF32Fn tryF32, TryF64Fn tryF64,
                                    InDomFn inDomScalar, ScalarF64Fn s64Fn,
                                    RealToCxFn realToCxFn, ComplexScalarFn cxScalarFn,
                                    keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexScalarLoop(x, hint, cxScalarFn, mr);

    if (x.type() == ValueType::SINGLE) {
        if (x.numel() == 0)
            return createLike(x, ValueType::SINGLE, mr);
        Value r = allocOrSteal(x, ValueType::SINGLE, hint, mr);
        if (tryF32(x.singleData(), r.singleDataMut(), r.numel()))
            return r;
        return promoteRealArrayToComplex(x, realToCxFn, mr);
    }

    if (x.type() == ValueType::DOUBLE) {
        if (x.isScalar()) {
            const keel::f64 v = x.toScalar();
            if (!inDomScalar(v))
                return Value::complexScalar(realToCxFn(v), mr);
            return Value::scalar(s64Fn(v), mr);
        }
        if (x.numel() == 0)
            return createLike(x, ValueType::DOUBLE, mr);
        Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (tryF64(x.doubleData(), r.doubleDataMut(), r.numel()))
            return r;
        return promoteRealArrayToComplex(x, realToCxFn, mr);
    }

    // Integer / logical / char inputs
    if (x.isScalar()) {
        const keel::f64 v = x.toScalar();
        if (!inDomScalar(v))
            return Value::complexScalar(realToCxFn(v), mr);
        return Value::scalar(s64Fn(v), mr);
    }
    const keel::usize n = x.numel();
    if (n == 0)
        return createLike(x, ValueType::DOUBLE, mr);
    Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    keel::f64 *dst = r.doubleDataMut();
    x.copyAsDouble(dst);
    if (tryF64(dst, dst, n))
        return r;
    return promoteRealArrayToComplex(x, realToCxFn, mr);
}

template <typename TryF32Fn, typename TryF64Fn, typename ComplexBatchFn, typename InDomFn,
          typename ScalarF64Fn, typename RealToCxFn, typename ComplexScalarFn>
inline Value dispatchTryDomainSimdCxUnary(const Value &x, Value *hint,
                                          TryF32Fn tryF32, TryF64Fn tryF64,
                                          ComplexBatchFn cxBatchFn,
                                          InDomFn inDomScalar, ScalarF64Fn s64Fn,
                                          RealToCxFn realToCxFn, ComplexScalarFn cxScalarFn,
                                          keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexBatch(x, hint, cxBatchFn, cxScalarFn, mr);
    return dispatchTryDomainUnary(x, hint, tryF32, tryF64, inDomScalar, s64Fn, realToCxFn, cxScalarFn, mr);
}

inline constexpr keel::usize kVmathBroadcastTile = 256u;
inline constexpr keel::usize kVmathBroadcastParThreshold = 8192u;

template <typename T, typename BinFn>
inline void runVmathSpan(BinFn binFn,
                         const T *pa, keel::usize stA,
                         const T *pb, keel::usize stB,
                         T *dst, keel::usize n)
{
    if (n == 0u) return;
    if (stA != 0u && stB != 0u) {
        binFn(pa, pb, dst, n);
        return;
    }
    if (stA == 0u && stB == 0u) {
        const T a0 = pa[0];
        const T b0 = pb[0];
        T out0{};
        binFn(&a0, &b0, &out0, 1u);
        for (keel::usize i = 0u; i < n; ++i) dst[i] = out0;
        return;
    }
    alignas(64) T sBuf[kVmathBroadcastTile];
    const keel::usize fillN = keel::min(n, kVmathBroadcastTile);
    if (stB == 0u) {
        const T sb = pb[0];
        for (keel::usize i = 0u; i < fillN; ++i) sBuf[i] = sb;
        for (keel::usize k = 0u; k < n; k += kVmathBroadcastTile) {
            const keel::usize len = keel::min(kVmathBroadcastTile, n - k);
            binFn(pa + k, sBuf, dst + k, len);
        }
    } else {
        const T sa = pa[0];
        for (keel::usize i = 0u; i < fillN; ++i) sBuf[i] = sa;
        for (keel::usize k = 0u; k < n; k += kVmathBroadcastTile) {
            const keel::usize len = keel::min(kVmathBroadcastTile, n - k);
            binFn(sBuf, pb + k, dst + k, len);
        }
    }
}

template <typename T, typename BinFn>
inline Value runVmathBroadcastTyped(const Value &aShape, const T *pa,
                                    const Value &bShape, const T *pb,
                                    ValueType outVT, BinFn binFn, keel::Allocator *mr)
{
    if (!aShape.isScalar() && !bShape.isScalar() && aShape.dims() == bShape.dims()) {
        if (aShape.numel() == 0u)
            return createLike(aShape, outVT, mr);
        Value r = createLikeUninit(aShape, outVT, mr);
        binFn(pa, pb, static_cast<T *>(r.rawDataMut()), aShape.numel());
        return r;
    }
    if (aShape.isEmpty() || bShape.isEmpty())
        return emptyResultForBinary(aShape, bShape, outVT, mr);

    Dims outD;
    validateBroadcastDimsOrThrow(aShape, bShape, outD, "line 265");
    Value r = createForDimsUninit(outD, outVT, mr);
    T *dst = static_cast<T *>(r.rawDataMut());
    keel::usize bufA[Dims::kMaxRank];
    keel::usize bufB[Dims::kMaxRank];
    keel::usize bufOut[Dims::kMaxRank];
    const keel::usize nA = keel::as<keel::usize>(aShape.dims().ndim());
    const keel::usize nB = keel::as<keel::usize>(bShape.dims().ndim());
    const keel::usize nO = keel::as<keel::usize>(outD.ndim());
    aShape.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(bufA, nA), 1u);
    bShape.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(bufB, nB), 1u);
    outD.toPaddedArray(keel::MutArrayRef<keel::usize>(bufOut, nO), 1u);
    keel::usize parThresh = kVmathBroadcastParThreshold;
#if !defined(NUMKIT_WITH_THREADS)
    parThresh = keel::Limits<keel::usize>::kMax;
#endif
    keel::vmath::broadcast_spans_nd(
        pa, keel::ArrayRef<keel::usize>(bufA, nA),
        pb, keel::ArrayRef<keel::usize>(bufB, nB),
        dst, keel::ArrayRef<keel::usize>(bufOut, nO),
        [binFn](const T *aPtr, keel::usize sA0, const T *bPtr, keel::usize sB0, T *outPtr, keel::usize n) {
            runVmathSpan<T>(binFn, aPtr, sA0, bPtr, sB0, outPtr, n);
        },
        parThresh);
    return r;
}

template <typename F32BinFn, typename F64BinFn, typename ScalarBinFn>
inline Value dispatchRealBinarySameOrBroadcast(const Value &a, const Value &b,
                                               F32BinFn f32Bin, F64BinFn f64Bin,
                                               ScalarBinFn scalarBin, keel::Allocator *mr)
{
    if (!a.isComplex() && !b.isComplex()) {
        if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
            if (a.isScalar() && b.isScalar())
                return Value::scalar(scalarBin(a.toScalar(), b.toScalar()), mr);
            return runVmathBroadcastTyped<keel::f64>(
                a, a.doubleData(), b, b.doubleData(), ValueType::DOUBLE, f64Bin, mr);
        }
        const bool aSng = (a.type() == ValueType::SINGLE);
        const bool bSng = (b.type() == ValueType::SINGLE);
        if ((aSng && bSng) ||
            (aSng && b.type() == ValueType::DOUBLE && b.isScalar()) ||
            (bSng && a.type() == ValueType::DOUBLE && a.isScalar())) {
            if (a.isScalar() && b.isScalar()) {
                Value sr = Value::matrixUninit(1u, 1u, ValueType::SINGLE, mr);
                const keel::f32 af = keel::as<keel::f32>(a.toScalar());
                const keel::f32 bf = keel::as<keel::f32>(b.toScalar());
                f32Bin(&af, &bf, sr.singleDataMut(), 1u);
                return sr;
            }
            const keel::f32 saTmp = (!aSng) ? keel::as<keel::f32>(a.toScalar()) : 0.0f;
            const keel::f32 sbTmp = (!bSng) ? keel::as<keel::f32>(b.toScalar()) : 0.0f;
            const keel::f32 *pa = aSng ? a.singleData() : &saTmp;
            const keel::f32 *pb = bSng ? b.singleData() : &sbTmp;
            return runVmathBroadcastTyped<keel::f32>(
                a, pa, b, pb, ValueType::SINGLE, f32Bin, mr);
        }
    }
    return elementwiseDouble(a, b, scalarBin, mr);
}

// ── reference engine principal branch-cut helpers for out-of-domain real -> complex ──

inline keel::c64 asinRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= -1.0 && v <= 1.0)   return keel::c64(keel::asin(v), 0.0);
    if (v > 1.0)                 return keel::c64(keel::kHalfPi, -keel::acosh(v));
    return keel::c64(-keel::kHalfPi, keel::acosh(-v));
}

inline keel::c64 acosRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= -1.0 && v <= 1.0)   return keel::c64(keel::acos(v), 0.0);
    if (v > 1.0)                 return keel::c64(0.0, keel::acosh(v));
    return keel::c64(keel::kPi, -keel::acosh(-v));
}

inline keel::c64 atanhRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= -1.0 && v <= 1.0)   return keel::c64(keel::atanh(v), 0.0);
    return keel::c64(keel::atanh(1.0 / v), v > 0.0 ? keel::kHalfPi : -keel::kHalfPi);
}

inline keel::c64 acoshRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 1.0)                return keel::c64(keel::acosh(v), 0.0);
    return keel::acosh(keel::c64(v, 0.0));
}

inline keel::c64 sqrtRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 0.0)                return keel::c64(keel::sqrt(v), 0.0);
    return keel::c64(0.0, keel::sqrt(-v));
}

inline keel::c64 logRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 0.0)                return keel::c64(keel::log(v), 0.0);
    return keel::c64(keel::log(-v), keel::kPi);
}

inline keel::c64 log2RealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 0.0)                return keel::c64(keel::log2(v), 0.0);
    return keel::log2(keel::c64(v, 0.0));
}

inline keel::c64 log10RealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 0.0)                return keel::c64(keel::log10(v), 0.0);
    return keel::log10(keel::c64(v, 0.0));
}

inline keel::c64 log1pRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= -1.0)               return keel::c64(keel::log1p(v), 0.0);
    return keel::c64(keel::log(-(1.0 + v)), keel::kPi);
}

} // namespace numkit::builtin::vmath_detail
