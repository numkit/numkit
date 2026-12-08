// toolboxes/builtin/src/math/elementary/reductions.cpp
//
// Reductions (sum / prod / mean / max / min — single-return forms,
// NaN-aware variants, complex variants) plus the typed-output dispatcher
// used by their adapters. Also hosts linspace / logspace.
//
// trigonometry / exponents / rounding / misc / special live in sibling
// files under math/elementary/. Random generators (rand/randn) live in
// math/random/rng.cpp.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/small_array.h>
#include <keel/thread_pool.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>       // reshape (for 'all')
#include <numkit/builtin/datafun.hpp>
#include <numkit/builtin/elfun.hpp>       // abs / exp / log / sin / cos adapters

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <numkit/sys/coercions.hpp>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/ref.h>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/reductions.hpp>

namespace numkit::builtin {

// ════════════════════════════════════════════════════════════════════════
// Reductions (single-return) — sum / prod / mean
// ════════════════════════════════════════════════════════════════════════

namespace {

// Generic column-/dim-wise reducer: applies op(acc, x) and initializes
// acc with init. For 2D: reduces across rows -> row vector of cols. For 3D:
// reduces along first non-singleton dimension. For vectors/scalars: scalar.
template<typename Op>
Value reduce(const Value &x, Op op, keel::f64 init, keel::Allocator *mr, bool meanMode = false)
{
    // reference engine: a default reduction of the 0x0 empty [] returns the scalar
    // identity, NOT a 1x0 empty: sum([])=0, prod([])=1, mean([])=NaN.
    // (Partial empties like zeros(0,3) keep their per-column shape and are
    // handled by the matrix path below.)
    if (x.dims().ndim() == 2 && x.dims().rows() == 0 && x.dims().cols() == 0)
        return Value::scalar(meanMode ? keel::kNaN : init, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);

    if (x.dims().isVector() || x.isScalar()) {
        keel::f64 acc = init;
        for (keel::usize i = 0; i < xv.size(); ++i)
            acc = op(acc, xv[i]);
        if (meanMode)
            acc /= keel::as<keel::f64>(xv.size());
        return Value::scalar(acc, mr);
    }

    const keel::usize R = x.dims().rows(), C = x.dims().cols();

    if (x.dims().is3D()) {
        const keel::usize P = x.dims().pages();
        const keel::i32 redDim = (R > 1) ? 0 : (C > 1) ? 1 : 2;
        const keel::usize outR = (redDim == 0) ? 1 : R;
        const keel::usize outC = (redDim == 1) ? 1 : C;
        const keel::usize outP = (redDim == 2) ? 1 : P;
        const keel::usize N = (redDim == 0) ? R : (redDim == 1) ? C : P;
        auto r = Value::matrix3d(outR, outC, outP, ValueType::DOUBLE, mr);
        for (keel::usize pp = 0; pp < outP; ++pp)
            for (keel::usize c = 0; c < outC; ++c)
                for (keel::usize rr = 0; rr < outR; ++rr) {
                    keel::f64 acc = init;
                    for (keel::usize k = 0; k < N; ++k) {
                        const keel::usize rIdx = (redDim == 0) ? k : rr;
                        const keel::usize cIdx = (redDim == 1) ? k : c;
                        const keel::usize pIdx = (redDim == 2) ? k : pp;
                        acc = op(acc, xv[pIdx * R * C + cIdx * R + rIdx]);
                    }
                    if (meanMode)
                        acc /= keel::as<keel::f64>(N);
                    r.doubleDataMut()[pp * outR * outC + c * outR + rr] = acc;
                }
        return r;
    }

    auto r = Value::matrix(1, C, ValueType::DOUBLE, mr);
    for (keel::usize c = 0; c < C; ++c) {
        keel::f64 acc = init;
        for (keel::usize rr = 0; rr < R; ++rr)
            acc = op(acc, xv[c * R + rr]);
        if (meanMode)
            acc /= keel::as<keel::f64>(R);
        r.doubleDataMut()[c] = acc;
    }
    return r;
}

template <bool IsMax>
inline bool complexBetter(keel::c64 v, keel::c64 best, bool allReal) noexcept
{
    if (allReal)
        return IsMax ? (v.real() > best.real()) : (v.real() < best.real());
    return IsMax ? sys::complexMagAngleLess(best, v)
                 : sys::complexMagAngleLess(v, best);
}

template <bool IsMax>
inline keel::c64 complexMinMaxPick(keel::c64 a, keel::c64 b, bool omitNan)
{
    const bool aNan = keel::is_nan(a.real()) || keel::is_nan(a.imag());
    const bool bNan = keel::is_nan(b.real()) || keel::is_nan(b.imag());
    if (omitNan) {
        if (aNan && bNan) return a;
        if (aNan)         return b;
        if (bNan)         return a;
    } else {
        if (aNan) return a;
        if (bNan) return b;
    }
    return complexBetter<IsMax>(a, b, /*allReal=*/false) ? a : b;
}


inline Value allocReducedDoubleUninit(const Value &x, keel::i32 d, keel::Allocator *mr)
{
    const auto &xd = x.dims();
    const keel::i32 nd = xd.ndim();
    if (nd >= 4) {
        keel::usize shape[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i)
            shape[i] = (i + 1 == d) ? 1u : xd.dim(i);
        return Value::matrixNDUninit(shape, nd, ValueType::DOUBLE, mr);
    }
    return numkit::createMatrixUninit(numkit::sys::outShapeForDim(x, d),
                                           ValueType::DOUBLE, mr);
}

inline keel::u32 reductionWorkers() noexcept
{
#if defined(NUMKIT_WITH_THREADS)
    return numkit::detail::kElementwiseMaxWorkers;
#else
    return 1u;
#endif
}

Value tryFastSumMeanAlongDimND(const Value &x, keel::i32 d, bool isMean, keel::Allocator *mr)
{
    if (x.isEmpty() || x.isScalar() || x.dims().isVector())
        return Value();
    const keel::i32 nd = x.dims().ndim();
    if (d < 1 || d > nd)
        return Value();
    const ValueType vt = x.type();
    if (vt != ValueType::DOUBLE && vt != ValueType::SINGLE && vt != ValueType::LOGICAL)
        return Value();

    const auto ext = numkit::sys::bnoExtentForDim(x.dims(), d);
    Value r = allocReducedDoubleUninit(x, d, mr);
    keel::f64 *dst = r.doubleDataMut();
    const keel::u32 workers = reductionWorkers();

    if (vt == ValueType::DOUBLE) {
        keel::vmath::reduce_sum_mean_bno_f64(x.doubleData(), ext.B, ext.N, ext.O, isMean, /*omit_nan=*/false, dst, workers);
        return r;
    }
    if (vt == ValueType::SINGLE) {
        keel::vmath::reduce_sum_mean_bno_f32_to_f64(x.singleData(), ext.B, ext.N, ext.O, isMean, /*omit_nan=*/false, dst, workers);
        return r;
    }
    keel::vmath::reduce_sum_mean_bno_u8_to_f64(x.logicalData(), ext.B, ext.N, ext.O, isMean, dst, workers);
    return r;
}

} // namespace

Value sum(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty())
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a + b; }, 0.0, mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (x.type() == ValueType::DOUBLE && x.numel() >= 64u)
            return Value::scalar(keel::vmath::sum_f64_parallel(x.doubleData(), x.numel(), reductionWorkers()), mr);
        if (x.type() == ValueType::SINGLE && x.numel() >= 64u)
            return Value::scalar(keel::vmath::sum_f32_as_f64(x.singleData(), x.numel()), mr);
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a + b; }, 0.0, mr);
    }
    return sum(x, numkit::sys::firstNonSingletonDim(x), mr);
}

Value sum(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return sum(x, mr);
    const keel::i32 d = numkit::sys::resolveDim(x, dim, "sum");
    {
        Value fast = tryFastSumMeanAlongDimND(x, d, /*isMean=*/false, mr);
        if (!fast.isUnset()) return fast;
    }

    return numkit::sys::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            keel::f64 acc = 0.0;
            for (keel::usize i = 0; i < n; ++i) acc += slice[i];
            return acc;
        }, mr);
}

Value prod(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty() || x.isScalar() || x.dims().isVector())
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a * b; }, 1.0, mr);
    return prod(x, numkit::sys::firstNonSingletonDim(x), mr);
}

Value prod(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return prod(x, mr);
    const keel::i32 d = numkit::sys::resolveDim(x, dim, "prod");
    return numkit::sys::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            keel::f64 acc = 1.0;
            for (keel::usize i = 0; i < n; ++i) acc *= slice[i];
            return acc;
        }, mr);
}

Value mean(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty())
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a + b; }, 0.0, mr, /*meanMode=*/true);
    if (x.isScalar() || x.dims().isVector()) {
        if (x.type() == ValueType::DOUBLE && x.numel() >= 64u) {
            const keel::f64 s = keel::vmath::sum_f64_parallel(x.doubleData(), x.numel(), reductionWorkers());
            return Value::scalar(s / keel::as<keel::f64>(x.numel()), mr);
        }
        if (x.type() == ValueType::SINGLE && x.numel() >= 64u) {
            const keel::f64 s = keel::vmath::sum_f32_as_f64(x.singleData(), x.numel());
            return Value::scalar(s / keel::as<keel::f64>(x.numel()), mr);
        }
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a + b; }, 0.0, mr, /*meanMode=*/true);
    }
    return mean(x, numkit::sys::firstNonSingletonDim(x), mr);
}

Value mean(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return mean(x, mr);
    const keel::i32 d = numkit::sys::resolveDim(x, dim, "mean");
    {
        Value fast = tryFastSumMeanAlongDimND(x, d, /*isMean=*/true, mr);
        if (!fast.isUnset()) return fast;
    }
    return numkit::sys::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            keel::f64 acc = 0.0;
            for (keel::usize i = 0; i < n; ++i) acc += slice[i];
            return acc / keel::as<keel::f64>(n);
        }, mr);
}

// Elementwise complex binary min/max, shared by max/min and their omitnan
// variants: compare by |z|, ties by angle(z); a NaN-component operand is omitted
// (omitNan) or propagates (see complexMinMaxPick). Diverted FIRST in each binary
// fn — a complex operand must be intercepted before elementwiseDouble (which
// reads doubleData() and throws on complex). bugs/math/maxmin-complex.md.
template <bool IsMax>
static Value complexBinaryMinMax(const Value &a, const Value &b, bool omitNan,
                                 keel::Allocator *p)
{
    return elementwiseComplex(a, b,
        [omitNan](keel::c64 x, keel::c64 y) { return complexMinMaxPick<IsMax>(x, y, omitNan); }, p);
}

template <typename ScalarFn>
static Value tryFastBinaryDoubleMinMax(const Value &a, const Value &b, ScalarFn fn, keel::Allocator *p)
{
    const bool aDblArr = (a.type() == ValueType::DOUBLE && !a.isScalar() && a.numel() > 1);
    const bool bDblArr = (b.type() == ValueType::DOUBLE && !b.isScalar() && b.numel() > 1);
    const bool aScal   = ((a.type() == ValueType::DOUBLE || a.type() == ValueType::LOGICAL) && a.isScalar());
    const bool bScal   = ((b.type() == ValueType::DOUBLE || b.type() == ValueType::LOGICAL) && b.isScalar());

    if (aDblArr && bDblArr && a.dims() == b.dims()) {
        auto out = numkit::createLikeUninit(a, ValueType::DOUBLE, p);
        const keel::f64 *pa = a.doubleData();
        const keel::f64 *pb = b.doubleData();
        keel::f64 *po = out.doubleDataMut();
        const keel::usize n = a.numel();
        numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    po[i] = fn(pa[i], pb[i]);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return out;
    }
    if (aDblArr && bScal) {
        auto out = numkit::createLikeUninit(a, ValueType::DOUBLE, p);
        const keel::f64 *pa = a.doubleData();
        const keel::f64 sb = b.toScalar();
        keel::f64 *po = out.doubleDataMut();
        const keel::usize n = a.numel();
        numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    po[i] = fn(pa[i], sb);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return out;
    }
    if (aScal && bDblArr) {
        auto out = numkit::createLikeUninit(b, ValueType::DOUBLE, p);
        const keel::f64 sa = a.toScalar();
        const keel::f64 *pb = b.doubleData();
        keel::f64 *po = out.doubleDataMut();
        const keel::usize n = b.numel();
        numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    po[i] = fn(sa, pb[i]);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return out;
    }
    return Value();
}

Value max(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<true>(a, b, /*omitNan=*/false, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept { return keel::fmax(aa, bb); };
    {
        Value fast = tryFastBinaryDoubleMinMax(a, b, fn, p);
        if (!fast.isUnset()) return fast;
    }
    // Integer / single binary form: result follows reference engine type promotion
    // (integer wins over double; single wins over double; same-class
    // integers stay; mixed-class integers throw).
    {
        auto r = dispatchIntegerBinaryOp(a, b,
            [](auto x, auto y) {
                using T = decltype(x);
                if constexpr (keel::IsFloatingPoint<T>) return keel::fmax(x, y);
                else return x > y ? x : y;
            }, p);
        if (!r.isUnset()) return r;
    }
    // fmax (not two-way max) ignores NaN like reference engine: max([NaN 6],[5 7]) = [5 7]
    // not [NaN 7]. standard two-way max is order-dependent for NaN and returned NaN here.
    return elementwiseDouble(a, b, fn, p);
}

Value min(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<false>(a, b, /*omitNan=*/false, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept { return keel::fmin(aa, bb); };
    {
        Value fast = tryFastBinaryDoubleMinMax(a, b, fn, p);
        if (!fast.isUnset()) return fast;
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b,
            [](auto x, auto y) {
                using T = decltype(x);
                if constexpr (keel::IsFloatingPoint<T>) return keel::fmin(x, y);
                else return x < y ? x : y;
            }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

// Binary nan-aware variants. For floating types, NaN propagates as
// "missing": when one arg is NaN, take the other; both NaN → NaN.
// For integer types, NaN can't occur so omitnan is a no-op (same as
// the regular max/min).
Value maxOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<true>(a, b, /*omitNan=*/true, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept {
        if (keel::is_nan(aa)) return bb;
        if (keel::is_nan(bb)) return aa;
        return keel::max(aa, bb);
    };
    {
        Value fast = tryFastBinaryDoubleMinMax(a, b, fn, p);
        if (!fast.isUnset()) return fast;
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b,
            [](auto x, auto y) {
                using T = decltype(x);
                if constexpr (keel::IsFloatingPoint<T>) {
                    if (keel::is_nan(x)) return y;
                    if (keel::is_nan(y)) return x;
                }
                return x > y ? x : y;
            }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

Value minOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<false>(a, b, /*omitNan=*/true, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept {
        if (keel::is_nan(aa)) return bb;
        if (keel::is_nan(bb)) return aa;
        return keel::min(aa, bb);
    };
    {
        Value fast = tryFastBinaryDoubleMinMax(a, b, fn, p);
        if (!fast.isUnset()) return fast;
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b,
            [](auto x, auto y) {
                using T = decltype(x);
                if constexpr (keel::IsFloatingPoint<T>) {
                    if (keel::is_nan(x)) return y;
                    if (keel::is_nan(y)) return x;
                }
                return x < y ? x : y;
            }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

// ── Generators ───────────────────────────────────────────────────────
Value linspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr)
{
    auto r = Value::matrixUninit(1, n, ValueType::DOUBLE, mr);
    keel::vmath::linspace_f64(a, b, n, r.doubleDataMut());
    return r;
}

Value logspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr)
{
    auto r = Value::matrixUninit(1, n, ValueType::DOUBLE, mr);
    keel::vmath::logspace_f64(a, b, n, r.doubleDataMut());
    return r;
}

} // namespace numkit::builtin
