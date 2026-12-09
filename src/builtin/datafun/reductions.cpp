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
#include <keel/string.h>
#include <keel/thread_pool.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/builtin/datafun.hpp>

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
#include <numkit/value/vecdim.hpp>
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

namespace {

enum class OutTypeMode { Default, Double, Native };

inline bool isStringArg(const Value &v)
{
    return v.type() == ValueType::CHAR;
}

OutTypeMode parseOutTypeMode(const Value &arg, const char *fn)
{
    keel::String s = arg.toString();
    s.to_ascii_lower_in_place();
    if (s == "default") return OutTypeMode::Default;
    if (s == "double")  return OutTypeMode::Double;
    if (s == "native")  return OutTypeMode::Native;
    throw Error(keel::format("{}: unknown output type '{}'", fn, s),
                0, 0, fn, "", keel::format_small<96>("numkit:{}:outtype", fn));
}

ValueType resolveNativeOutType(ValueType inType, const char *fn)
{
    switch (inType) {
    case ValueType::DOUBLE: case ValueType::SINGLE:
    case ValueType::INT8:   case ValueType::INT16:  case ValueType::INT32:  case ValueType::INT64:
    case ValueType::UINT8:  case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
        return inType;
    case ValueType::LOGICAL:
    case ValueType::CHAR:
        // reference engine: 'native' is only defined for numeric (non-logical) inputs.
        throw Error(keel::format("{}: 'native' is not defined for logical/char inputs", fn),
                    0, 0, fn, "", keel::format_small<96>("numkit:{}:nativeType", fn));
    case ValueType::COMPLEX:
        return ValueType::COMPLEX;
    default:
        throw Error(keel::format("{}: unsupported input type for 'native'", fn),
                    0, 0, fn, "", keel::format_small<96>("numkit:{}:type", fn));
    }
}

template <typename T>
inline T toOutT(keel::f64 v)
{
    if constexpr (keel::IsFloatingPoint<T>) {
        return static_cast<T>(v);
    } else {
        if (keel::is_nan(v)) return T{};
        v = keel::round(v);
        constexpr keel::f64 lo = keel::as<keel::f64>(keel::Limits<T>::kMin);
        constexpr keel::f64 hi = keel::as<keel::f64>(keel::Limits<T>::kMax);
        if (v < lo) return keel::Limits<T>::kMin;
        if (v > hi) return keel::Limits<T>::kMax;
        return static_cast<T>(v);
    }
}

template <typename T>
inline Value makeNativeScalar(T v, ValueType outType, keel::Allocator *mr)
{
    if (outType == ValueType::DOUBLE)
        return Value::scalar(keel::as<keel::f64>(v), mr);
    auto r = Value::matrix(1, 1, outType, mr);
    static_cast<T *>(r.rawDataMut())[0] = v;
    return r;
}

template <typename T, typename Init, typename AccumOp, typename Finalize>
void typedReduceAlongDim(const Value &x, keel::i32 redDim, T *dst,
                         Init init, AccumOp accumOp, Finalize finalize)
{
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const auto &d = x.dims();
    const keel::i32 redAxis = redDim - 1;
    const keel::usize sliceLen = d.dim(redAxis);
    keel::usize B = 1;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= d.dim(i);
    keel::usize O = 1;
    for (keel::i32 i = redAxis + 1; i < d.ndim(); ++i) O *= d.dim(i);
    const keel::usize total = B * sliceLen * O;

    if (B == 1) {
        const keel::usize thresh = (total >= 65536u && O >= 2u) ? 2u : (O + 1u);
        numkit::detail::parallel_for(O, thresh,
            [&](keel::usize o0, keel::usize o1) {
                for (keel::usize o = o0; o < o1; ++o) {
                    const keel::usize baseOff = o * sliceLen;
                    keel::f64 acc = init;
                    for (keel::usize k = 0; k < sliceLen; ++k)
                        acc = accumOp(acc, xv[baseOff + k]);
                    dst[o] = finalize(acc, sliceLen);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    constexpr keel::usize kStrip = 128u;
    const keel::usize nStrips = (B + kStrip - 1u) / kStrip;
    const keel::usize nTasks  = O * nStrips;
    const keel::usize thresh  = (total >= 65536u && nTasks >= 2u) ? 2u : (nTasks + 1u);
    numkit::detail::parallel_for(nTasks, thresh,
        [&](keel::usize t0, keel::usize t1) {
            keel::f64 accBuf[kStrip];
            for (keel::usize t = t0; t < t1; ++t) {
                const keel::usize o   = t / nStrips;
                const keel::usize s   = t % nStrips;
                const keel::usize b0  = s * kStrip;
                const keel::usize len = keel::min(kStrip, B - b0);
                for (keel::usize i = 0u; i < len; ++i) accBuf[i] = init;
                const keel::usize oBase = o * sliceLen * B + b0;
                for (keel::usize k = 0u; k < sliceLen; ++k) {
                    const keel::usize rowOff = oBase + k * B;
                    for (keel::usize i = 0u; i < len; ++i)
                        accBuf[i] = accumOp(accBuf[i], xv[rowOff + i]);
                }
                T *outPtr = dst + o * B + b0;
                for (keel::usize i = 0u; i < len; ++i)
                    outPtr[i] = finalize(accBuf[i], sliceLen);
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

inline Value allocReduceOutput(const Value &x, keel::i32 redDim, ValueType outType, keel::Allocator *mr)
{
    if (x.dims().ndim() >= 4 && redDim >= 1 && redDim <= x.dims().ndim()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = numkit::sys::outShapeForDimND(x, redDim, scratch.allocator());
        return Value::matrixND(shape.data(), keel::as<keel::i32>(shape.size()), outType, mr);
    }
    auto outShape = numkit::sys::outShapeForDim(x, redDim);
    return createMatrix(outShape, outType, mr);
}

template <typename T, typename Init, typename AccumOp, typename Finalize>
Value reduceTypedAll(const Value &x, ValueType outType, keel::Allocator *mr,
                     Init init, AccumOp accumOp, Finalize finalize)
{
    if (x.isEmpty()) {
        const T v = finalize(keel::as<keel::f64>(init), 0);
        return makeNativeScalar<T>(v, outType, mr);
    }
    if (x.isScalar() || x.dims().isVector()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        keel::f64 acc = init;
        for (keel::usize i = 0; i < xv.size(); ++i)
            acc = accumOp(acc, xv[i]);
        return makeNativeScalar<T>(finalize(acc, xv.size()), outType, mr);
    }
    const keel::i32 redDim = numkit::sys::firstNonSingletonDim(x);
    Value out = allocReduceOutput(x, redDim, outType, mr);
    typedReduceAlongDim<T>(x, redDim, static_cast<T *>(out.rawDataMut()),
                           init, accumOp, finalize);
    return out;
}

template <typename T, typename Init, typename AccumOp, typename Finalize>
Value reduceTypedAlongDim(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr,
                          Init init, AccumOp accumOp, Finalize finalize)
{
    if (x.isEmpty() && x.dims().ndim() < 4)
        return Value::matrix(0, 0, outType, mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (dim != numkit::sys::firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            Value out;
            if (x.dims().isVector())
                out = createMatrix({x.dims().rows(), x.dims().cols(), 0}, outType, mr);
            else if (n == 0)
                return Value::matrix(0, 0, outType, mr);
            else {
                const keel::f64 v0 = x.isComplex() ? x.toComplexScalar().real() : x.toScalar();
                return makeNativeScalar<T>(toOutT<T>(v0), outType, mr);
            }
            T *dst = static_cast<T *>(out.rawDataMut());
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = toOutT<T>(xv[i]);
            return out;
        }
        return reduceTypedAll<T>(x, outType, mr, init, accumOp, finalize);
    }
    Value out = allocReduceOutput(x, dim, outType, mr);
    typedReduceAlongDim<T>(x, dim, static_cast<T *>(out.rawDataMut()),
                           init, accumOp, finalize);
    return out;
}

struct SumOp {
    static constexpr keel::f64 init = 0.0;
    static keel::f64 accum(keel::f64 a, keel::f64 b) { return a + b; }
    template<typename T>
    static T finalize(keel::f64 acc, keel::usize /*n*/) { return toOutT<T>(acc); }
    static keel::c64 cInit() { return keel::c64(0.0, 0.0); }
    static keel::c64 cAccum(keel::c64 a, keel::c64 b) { return a + b; }
    static keel::c64 cFinalize(keel::c64 acc, keel::usize /*n*/) { return acc; }
};
struct ProdOp {
    static constexpr keel::f64 init = 1.0;
    static keel::f64 accum(keel::f64 a, keel::f64 b) { return a * b; }
    template<typename T>
    static T finalize(keel::f64 acc, keel::usize /*n*/) { return toOutT<T>(acc); }
    static keel::c64 cInit() { return keel::c64(1.0, 0.0); }
    static keel::c64 cAccum(keel::c64 a, keel::c64 b) { return a * b; }
    static keel::c64 cFinalize(keel::c64 acc, keel::usize /*n*/) { return acc; }
};
struct MeanOp {
    static constexpr keel::f64 init = 0.0;
    static keel::f64 accum(keel::f64 a, keel::f64 b) { return a + b; }
    template<typename T>
    static T finalize(keel::f64 acc, keel::usize n) {
        return toOutT<T>(n == 0 ? keel::kNaN : acc / keel::as<keel::f64>(n));
    }
    static keel::c64 cInit() { return keel::c64(0.0, 0.0); }
    static keel::c64 cAccum(keel::c64 a, keel::c64 b) { return a + b; }
    static keel::c64 cFinalize(keel::c64 acc, keel::usize n) {
        return n == 0 ? keel::c64(keel::kNaN, 0.0) : acc / keel::as<keel::f64>(n);
    }
};

template <typename T, typename Init, typename AccumOp, typename Finalize>
Value reduceAllElementsScalar(const Value &x, ValueType outType, keel::Allocator *mr,
                              Init init, AccumOp accumOp, Finalize finalize)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    keel::f64 acc = init;
    const keel::usize n = xv.size();
    for (keel::usize i = 0; i < n; ++i)
        acc = accumOp(acc, xv[i]);
    return makeNativeScalar<T>(finalize(acc, n), outType, mr);
}

inline Value allocComplexReduceOutput(const Value &x, keel::i32 redDim, keel::Allocator *mr)
{
    if (x.dims().ndim() >= 4 && redDim >= 1 && redDim <= x.dims().ndim()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = numkit::sys::outShapeForDimND(x, redDim, scratch.allocator());
        return Value::matrixNDUninit(shape.data(), keel::as<keel::i32>(shape.size()), ValueType::COMPLEX, mr);
    }
    auto outShape = numkit::sys::outShapeForDim(x, redDim);
    return createMatrixUninit(outShape, ValueType::COMPLEX, mr);
}

template <typename AccumOp, typename Finalize>
void complexReduceAlongDim(const Value &x, keel::i32 redDim, keel::c64 *dst,
                           keel::c64 init, AccumOp accumOp, Finalize finalize)
{
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);
    const keel::c64 *rawCx = cxv.data();
    const auto &d = x.dims();
    const keel::i32 redAxis = redDim - 1;
    const keel::usize sliceLen = d.dim(redAxis);
    keel::usize B = 1;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= d.dim(i);
    keel::usize O = 1;
    for (keel::i32 i = redAxis + 1; i < d.ndim(); ++i) O *= d.dim(i);
    const keel::usize total = B * sliceLen * O;

    if (B == 1) {
        const keel::usize thresh = (total >= 32768u && O >= 2u) ? 2u : (O + 1u);
        numkit::detail::parallel_for(O, thresh,
            [&](keel::usize o0, keel::usize o1) {
                for (keel::usize o = o0; o < o1; ++o) {
                    const keel::usize baseOff = o * sliceLen;
                    keel::c64 acc = init;
                    const keel::c64 *col = rawCx + baseOff;
                    for (keel::usize k = 0; k < sliceLen; ++k)
                        acc = accumOp(acc, col[k]);
                    dst[o] = finalize(acc, sliceLen);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    constexpr keel::usize kStrip = 128u;
    const keel::usize nStrips = (B + kStrip - 1u) / kStrip;
    const keel::usize nTasks  = O * nStrips;
    const keel::usize thresh  = (total >= 32768u && nTasks >= 2u) ? 2u : (nTasks + 1u);
    numkit::detail::parallel_for(nTasks, thresh,
        [&](keel::usize t0, keel::usize t1) {
            keel::c64 accBuf[kStrip];
            for (keel::usize t = t0; t < t1; ++t) {
                const keel::usize o   = t / nStrips;
                const keel::usize s   = t % nStrips;
                const keel::usize b0  = s * kStrip;
                const keel::usize len = keel::min(kStrip, B - b0);
                for (keel::usize i = 0u; i < len; ++i) accBuf[i] = init;
                const keel::usize oBase = o * sliceLen * B + b0;
                const keel::c64 *pBase = rawCx + oBase;
                for (keel::usize k = 0u; k < sliceLen; ++k) {
                    const keel::c64 *row = pBase + k * B;
                    for (keel::usize i = 0u; i < len; ++i)
                        accBuf[i] = accumOp(accBuf[i], row[i]);
                }
                keel::c64 *outPtr = dst + o * B + b0;
                for (keel::usize i = 0u; i < len; ++i)
                    outPtr[i] = finalize(accBuf[i], sliceLen);
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

template <typename AccumOp, typename Finalize>
Value reduceComplexAll(const Value &x, keel::Allocator *mr,
                       keel::c64 init, AccumOp accumOp, Finalize finalize)
{
    if (x.isEmpty() && x.dims().ndim() < 4)
        return Value::matrix(0, 0, ValueType::COMPLEX, mr);
    if (x.isScalar() || x.dims().isVector()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);
        keel::c64 acc = init;
        for (keel::usize i = 0; i < cxv.size(); ++i)
            acc = accumOp(acc, cxv[i]);
        return Value::complexScalar(finalize(acc, cxv.size()), mr);
    }
    const keel::i32 redDim = numkit::sys::firstNonSingletonDim(x);
    Value out = allocComplexReduceOutput(x, redDim, mr);
    complexReduceAlongDim(x, redDim, out.complexDataMut(), init, accumOp, finalize);
    return out;
}

template <typename AccumOp, typename Finalize>
Value reduceComplexAlongDim(const Value &x, keel::i32 dim, keel::Allocator *mr,
                            keel::c64 init, AccumOp accumOp, Finalize finalize)
{
    if (x.isEmpty() && x.dims().ndim() < 4)
        return Value::matrix(0, 0, ValueType::COMPLEX, mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (dim != numkit::sys::firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            if (!x.dims().isVector())
                return Value::complexScalar(x.toComplexScalar(), mr);
            Value out = createMatrix({x.dims().rows(), x.dims().cols(), 0},
                                     ValueType::COMPLEX, mr);
            keel::c64 *dst = out.complexDataMut();
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = cxv[i];
            return out;
        }
        return reduceComplexAll(x, mr, init, accumOp, finalize);
    }
    Value out = allocComplexReduceOutput(x, dim, mr);
    complexReduceAlongDim(x, dim, out.complexDataMut(), init, accumOp, finalize);
    return out;
}

template <typename AccumOp, typename Finalize>
Value reduceComplexAllElementsScalar(const Value &x, keel::Allocator *mr,
                                     keel::c64 init, AccumOp accumOp, Finalize finalize)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);
    keel::c64 acc = init;
    const keel::usize n = cxv.size();
    for (keel::usize i = 0; i < n; ++i)
        acc = accumOp(acc, cxv[i]);
    return Value::complexScalar(finalize(acc, n), mr);
}

template <typename Op>
Value runComplexReduction(const Value &x, keel::i32 dim, keel::Allocator *mr, bool isAll = false)
{
    Value r = isAll
        ? reduceComplexAllElementsScalar(x, mr, Op::cInit(), Op::cAccum, Op::cFinalize)
        : (dim > 0)
              ? reduceComplexAlongDim(x, dim, mr, Op::cInit(), Op::cAccum, Op::cFinalize)
              : reduceComplexAll(x, mr, Op::cInit(), Op::cAccum, Op::cFinalize);
    return numkit::narrowComplex(keel::move(r), mr);
}

template <typename Op>
Value runNativeReduction(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr,
                         bool isAll = false)
{
    auto run = [&](auto tag) {
        using T = decltype(tag);
        if (isAll)
            return reduceAllElementsScalar<T>(x, outType, mr,
                                              Op::init, Op::accum, Op::template finalize<T>);
        return (dim > 0)
            ? reduceTypedAlongDim<T>(x, dim, outType, mr,
                                     Op::init, Op::accum, Op::template finalize<T>)
            : reduceTypedAll<T>(x, outType, mr,
                                Op::init, Op::accum, Op::template finalize<T>);
    };
    switch (outType) {
    case ValueType::DOUBLE: return run(keel::f64{});
    case ValueType::SINGLE: return run(keel::f32{});
    case ValueType::INT8:   return run(keel::i8{});
    case ValueType::INT16:  return run(keel::i16{});
    case ValueType::INT32:  return run(keel::i32{});
    case ValueType::INT64:  return run(keel::i64{});
    case ValueType::UINT8:  return run(keel::u8{});
    case ValueType::UINT16: return run(keel::u16{});
    case ValueType::UINT32: return run(keel::u32{});
    case ValueType::UINT64: return run(keel::u64{});
    default:
        throw Error("internal: unsupported native output type",
                    0, 0, "", "", "numkit:nativeReduce:type");
    }
}

inline keel::String lowercaseStr(const Value &v)
{
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    return s;
}

enum class StringFlag { Unknown, All, OutType, NanFlag };

inline StringFlag classifyStringFlag(const Value &v)
{
    if (!isStringArg(v)) return StringFlag::Unknown;
    const keel::String s = lowercaseStr(v);
    if (s == "all") return StringFlag::All;
    if (s == "default" || s == "double" || s == "native") return StringFlag::OutType;
    if (s == "omitnan" || s == "includenan") return StringFlag::NanFlag;
    return StringFlag::Unknown;
}

template <typename Op>
inline void nanAccumDouble(keel::f64 &acc, keel::usize &count, keel::f64 v)
{
    if (keel::is_nan(v)) return;
    acc = Op::accum(acc, v);
    ++count;
}

template <typename T, typename Op>
inline T nanFinalize(keel::f64 acc, keel::usize nonNanCount)
{
    if constexpr (keel::IsSame<Op, MeanOp>)
        return toOutT<T>(nonNanCount == 0 ? keel::kNaN
                                          : acc / keel::as<keel::f64>(nonNanCount));
    else
        return toOutT<T>(acc);
}

template <typename T, typename Op>
void nanReduceAlongDim(const Value &x, keel::i32 redDim, T *dst)
{
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const auto &d = x.dims();
    const keel::i32 redAxis = redDim - 1;
    const keel::usize sliceLen = d.dim(redAxis);
    keel::usize B = 1;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= d.dim(i);
    keel::usize O = 1;
    for (keel::i32 i = redAxis + 1; i < d.ndim(); ++i) O *= d.dim(i);

    auto reduceSlice = [&](keel::usize baseOff, keel::usize stride) -> T {
        keel::f64 acc = Op::init;
        keel::usize count = 0;
        for (keel::usize k = 0; k < sliceLen; ++k)
            nanAccumDouble<Op>(acc, count, xv[baseOff + k * stride]);
        return nanFinalize<T, Op>(acc, count);
    };
    if (B == 1) {
        for (keel::usize o = 0; o < O; ++o) dst[o] = reduceSlice(o * sliceLen, 1);
        return;
    }
    for (keel::usize o = 0; o < O; ++o)
        for (keel::usize b = 0; b < B; ++b)
            dst[o * B + b] = reduceSlice(o * sliceLen * B + b, B);
}

template <typename T, typename Op>
Value nanReduceAll(const Value &x, ValueType outType, keel::Allocator *mr)
{
    if (x.isEmpty() && x.dims().ndim() < 4)
        return Value::matrix(0, 0, outType, mr);
    if (x.isScalar() || x.dims().isVector()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        keel::f64 acc = Op::init;
        keel::usize count = 0;
        for (keel::usize i = 0; i < xv.size(); ++i)
            nanAccumDouble<Op>(acc, count, xv[i]);
        return makeNativeScalar<T>(nanFinalize<T, Op>(acc, count), outType, mr);
    }
    const keel::i32 redDim = numkit::sys::firstNonSingletonDim(x);
    Value out = allocReduceOutput(x, redDim, outType, mr);
    nanReduceAlongDim<T, Op>(x, redDim, static_cast<T *>(out.rawDataMut()));
    return out;
}

template <typename T, typename Op>
Value nanReduceAlongDimImpl(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr)
{
    if (x.isEmpty() && x.dims().ndim() < 4)
        return Value::matrix(0, 0, outType, mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (dim != numkit::sys::firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            if (!x.dims().isVector()) {
                if (n == 0)
                    return Value::matrix(0, 0, outType, mr);
                const keel::f64 v0 = x.isComplex() ? x.toComplexScalar().real() : x.toScalar();
                return makeNativeScalar<T>(toOutT<T>(v0), outType, mr);
            }
            Value out = createMatrix({x.dims().rows(), x.dims().cols(), 0}, outType, mr);
            T *dst = static_cast<T *>(out.rawDataMut());
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
            for (keel::usize i = 0; i < n; ++i) dst[i] = toOutT<T>(xv[i]);
            return out;
        }
        return nanReduceAll<T, Op>(x, outType, mr);
    }
    Value out = allocReduceOutput(x, dim, outType, mr);
    nanReduceAlongDim<T, Op>(x, dim, static_cast<T *>(out.rawDataMut()));
    return out;
}

template <typename T, typename Op>
Value nanReduceAllElementsScalar(const Value &x, ValueType outType, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    keel::f64 acc = Op::init;
    keel::usize count = 0;
    for (keel::usize i = 0; i < xv.size(); ++i)
        nanAccumDouble<Op>(acc, count, xv[i]);
    return makeNativeScalar<T>(nanFinalize<T, Op>(acc, count), outType, mr);
}

template <typename Op>
Value runNanReduction(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr,
                      bool isAll = false)
{
    auto run = [&](auto tag) {
        using T = decltype(tag);
        if (isAll)
            return nanReduceAllElementsScalar<T, Op>(x, outType, mr);
        return (dim > 0)
            ? nanReduceAlongDimImpl<T, Op>(x, dim, outType, mr)
            : nanReduceAll<T, Op>(x, outType, mr);
    };
    switch (outType) {
    case ValueType::DOUBLE: return run(keel::f64{});
    case ValueType::SINGLE: return run(keel::f32{});
    case ValueType::INT8:   return run(keel::i8{});
    case ValueType::INT16:  return run(keel::i16{});
    case ValueType::INT32:  return run(keel::i32{});
    case ValueType::INT64:  return run(keel::i64{});
    case ValueType::UINT8:  return run(keel::u8{});
    case ValueType::UINT16: return run(keel::u16{});
    case ValueType::UINT32: return run(keel::u32{});
    case ValueType::UINT64: return run(keel::u64{});
    default:
        throw Error("internal: unsupported nan-aware output type",
                    0, 0, "", "", "numkit:nanReduce:type");
    }
}

inline bool isComplexNaN(keel::c64 c)
{
    return keel::is_nan(c.real()) || keel::is_nan(c.imag());
}

template <typename Op>
Value runComplexNanReduction(const Value &x, keel::i32 dim, keel::Allocator *mr,
                             bool isAll = false)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);

    auto finalizeOne = [](keel::c64 acc, keel::usize count) -> keel::c64 {
        if constexpr (keel::IsSame<Op, MeanOp>)
            return count == 0 ? keel::c64(keel::kNaN, 0.0)
                              : acc / keel::as<keel::f64>(count);
        else
            return acc;
    };
    auto reduceRange = [&](keel::usize baseOff, keel::usize stride, keel::usize n) -> keel::c64 {
        keel::c64 acc = Op::cInit();
        keel::usize count = 0;
        for (keel::usize k = 0; k < n; ++k) {
            const keel::c64 v = cxv[baseOff + k * stride];
            if (isComplexNaN(v)) continue;
            acc = Op::cAccum(acc, v);
            ++count;
        }
        return finalizeOne(acc, count);
    };

    if (isAll || x.isScalar() || x.dims().isVector())
        return Value::complexScalar(reduceRange(0, 1, x.numel()), mr);

    const keel::i32 d = (dim > 0) ? dim : numkit::sys::firstNonSingletonDim(x);
    Value out = allocComplexReduceOutput(x, d, mr);
    keel::c64 *dst = out.complexDataMut();

    const auto &dd = x.dims();
    const keel::i32 redAxis = d - 1;
    const keel::usize sliceLen = dd.dim(redAxis);
    keel::usize B = 1;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= dd.dim(i);
    keel::usize O = 1;
    for (keel::i32 i = redAxis + 1; i < dd.ndim(); ++i) O *= dd.dim(i);

    if (B == 1) {
        for (keel::usize o = 0; o < O; ++o)
            dst[o] = reduceRange(o * sliceLen, 1, sliceLen);
    } else {
        for (keel::usize o = 0; o < O; ++o)
            for (keel::usize b = 0; b < B; ++b)
                dst[o * B + b] = reduceRange(o * sliceLen * B + b, B, sliceLen);
    }
    return out;
}

struct ReductionFlags {
    keel::i32    dim     = 0;
    bool         isAll   = false;
    OutTypeMode  outMode = OutTypeMode::Default;
    bool         omitNan = false;
    keel::SmallArray<keel::i32, 8> dimSet;
};

ReductionFlags parseReductionFlags(const Value &x, keel::ArrayRef<Value> opts, const char *fn)
{
    ReductionFlags r;
    bool haveDim = false;
    bool haveOutType = false;
    bool haveNanFlag = false;
    for (keel::usize i = 0u; i < opts.size(); ++i) {
        const Value &a = opts[i];
        if (a.isEmpty()) continue;
        if (isStringArg(a)) {
            switch (classifyStringFlag(a)) {
            case StringFlag::All:
                if (haveDim)
                    throw Error(keel::format("{}: dim specified twice", fn),
                                0, 0, fn, "", keel::format_small<96>("numkit:{}:dupDim", fn));
                r.isAll = true; haveDim = true; break;
            case StringFlag::OutType:
                if (haveOutType)
                    throw Error(keel::format("{}: output type specified twice", fn),
                                0, 0, fn, "", keel::format_small<96>("numkit:{}:outtypeDup", fn));
                r.outMode = parseOutTypeMode(a, fn); haveOutType = true; break;
            case StringFlag::NanFlag:
                if (haveNanFlag)
                    throw Error(keel::format("{}: nan flag specified twice", fn),
                                0, 0, fn, "", keel::format_small<96>("numkit:{}:nanFlagDup", fn));
                r.omitNan = (lowercaseStr(a) == "omitnan");
                haveNanFlag = true; break;
            default:
                throw Error(keel::format("{}: unknown flag '{}'", fn, lowercaseStr(a)),
                            0, 0, fn, "", keel::format_small<96>("numkit:{}:badFlag", fn));
            }
        } else {
            if (haveDim)
                throw Error(keel::format("{}: dim specified twice", fn),
                            0, 0, fn, "", keel::format_small<96>("numkit:{}:dupDim", fn));
            if (a.numel() == 1) {
                r.dim = argcheck::dimArg(a, fn);
            } else {
                r.dimSet = vecdim::parseDimSet(a, fn);
                if (vecdim::coversAllDims(r.dimSet, x)) {
                    r.isAll = true;
                    r.dimSet.clear();
                }
            }
            haveDim = true;
        }
    }
    return r;
}

template <typename Op, typename DefaultFn>
Value dispatchReductionOpts(const Value &first, keel::ArrayRef<Value> opts, const char *fn,
                            keel::Allocator *mr, DefaultFn defaultFn)
{
    const ReductionFlags f = parseReductionFlags(first, opts, fn);
    const ValueType inT = first.type();

    auto run = [&](const Value &x, keel::i32 dim, bool isAll) -> Value {
        if (inT == ValueType::COMPLEX) {
            return f.omitNan ? runComplexNanReduction<Op>(x, dim, mr, isAll)
                             : runComplexReduction<Op>(x, dim, mr, isAll);
        }
        auto resolveOut = [&]() -> ValueType {
            if (f.outMode == OutTypeMode::Native) return resolveNativeOutType(inT, fn);
            if (f.outMode == OutTypeMode::Default && inT == ValueType::SINGLE) return ValueType::SINGLE;
            return ValueType::DOUBLE;
        };
        if (f.omitNan)
            return runNanReduction<Op>(x, dim, resolveOut(), mr, isAll);
        if (f.outMode == OutTypeMode::Native)
            return runNativeReduction<Op>(x, dim, resolveNativeOutType(inT, fn), mr, isAll);
        if (f.outMode == OutTypeMode::Default && inT == ValueType::SINGLE)
            return runNativeReduction<Op>(x, dim, ValueType::SINGLE, mr, isAll);
        if (isAll)
            return runNativeReduction<Op>(x, 0, ValueType::DOUBLE, mr, true);
        return defaultFn(x, dim);
    };

    if (!f.dimSet.empty()) {
        Value c = vecdim::collapseDims(first, f.dimSet, mr);
        return vecdim::expandReduced(
            run(c, keel::as<keel::i32>(c.dims().ndim()), false),
            first, f.dimSet, mr);
    }
    return run(first, f.dim, f.isAll);
}

} // namespace

Value sum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return dispatchReductionOpts<SumOp>(x, opts, "sum", mr,
        [mr](const Value &v, keel::i32 dim) {
            return (dim > 0) ? sum(v, dim, mr) : sum(v, mr);
        });
}

Value prod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return dispatchReductionOpts<ProdOp>(x, opts, "prod", mr,
        [mr](const Value &v, keel::i32 dim) {
            return (dim > 0) ? prod(v, dim, mr) : prod(v, mr);
        });
}

Value mean(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return dispatchReductionOpts<MeanOp>(x, opts, "mean", mr,
        [mr](const Value &v, keel::i32 dim) {
            return (dim > 0) ? mean(v, dim, mr) : mean(v, mr);
        });
}

} // namespace numkit::builtin
