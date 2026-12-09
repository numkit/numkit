// src/builtin/datafun/minmax_reductions.cpp
//
// Thin Value-level min/max dispatchers over dim / all / omitnan / complex,
// delegating strided B x N x O and 1-D parallel kernels to keel::vmath.

#include <keel/core.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/small_array.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/builtin/datafun.hpp>
#include <numkit/builtin/elmat.hpp>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/vecdim.hpp>
#include <numkit/sys/reductions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {
namespace {

using CharStorage = keel::Conditional<keel::IsSigned<char>, keel::i8, keel::u8>;

inline keel::u32 minMaxWorkers() noexcept
{
#if defined(NUMKIT_WITH_THREADS)
    return numkit::detail::kElementwiseMaxWorkers;
#else
    return 1u;
#endif
}

template <typename T>
inline Value makeScalarT(T v, ValueType outType, keel::Allocator *mr)
{
    if (outType == ValueType::DOUBLE)
        return Value::scalar(keel::as<keel::f64>(v), mr);
    if (outType == ValueType::LOGICAL)
        return Value::logicalScalar(v != 0, mr);
    auto r = Value::matrix(1, 1, outType, mr);
    static_cast<T *>(r.rawDataMut())[0] = v;
    return r;
}

inline keel::Pair<Value, Value>
allocMinMaxOutputs(const Value &x, keel::i32 redDim, ValueType outType, keel::Allocator *mr)
{
    const bool nonEmptySlice = (x.dims().dim(redDim - 1) > 0u);
    if (x.dims().ndim() >= 4 && redDim >= 1) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = numkit::sys::outShapeForDimND(x, redDim, scratch.allocator());
        const keel::i32 nd = keel::as<keel::i32>(shape.size());
        if (nonEmptySlice) {
            return {Value::matrixNDUninit(shape.data(), nd, outType, mr),
                    Value::matrixNDUninit(shape.data(), nd, ValueType::DOUBLE, mr)};
        }
        return {Value::matrixND(shape.data(), nd, outType, mr),
                Value::matrixND(shape.data(), nd, ValueType::DOUBLE, mr)};
    }
    auto outShape = numkit::sys::outShapeForDim(x, redDim);
    if (nonEmptySlice) {
        return {createMatrixUninit(outShape, outType, mr),
                createMatrixUninit(outShape, ValueType::DOUBLE, mr)};
    }
    return {createMatrix(outShape, outType, mr),
            createMatrix(outShape, ValueType::DOUBLE, mr)};
}

inline keel::Tuple<Value, Value>
emptyMinMaxResult(const Value &x, keel::i32 dimArg, ValueType outType, keel::Allocator *mr)
{
    if (outType == ValueType::EMPTY)
        outType = ValueType::DOUBLE;
    const auto &d = x.dims();
    keel::i32 opDim = dimArg;
    if (opDim < 1) {
        opDim = 1;
        const keel::i32 nd = d.ndim();
        for (keel::i32 i = 0; i < nd; ++i)
            if (d.dim(i) != 1) { opDim = i + 1; break; }
    }
    auto clamp1 = [](keel::usize s) -> keel::usize { return s < 1 ? s : 1; };
    DimsArg o{d.rows(), d.cols(), d.is3D() ? d.pages() : 0};
    switch (opDim) {
        case 1: o.rows  = clamp1(o.rows); break;
        case 2: o.cols  = clamp1(o.cols); break;
        case 3: o.pages = (o.pages == 0) ? 0 : 1; break;
        default: break;
    }
    return {createMatrix(o, outType, mr),
            createMatrix(o, ValueType::DOUBLE, mr)};
}

template <typename T>
keel::Tuple<Value, Value>
reduceMinMaxScalarOrVecT(const Value &x, bool isMax, bool omitNan, ValueType outType, keel::Allocator *mr)
{
    const T *ptr = static_cast<const T *>(x.rawData());
    T best{};
    keel::f64 idx1 = 1.0;
    keel::vmath::reduce_minmax_1d<T>(ptr, x.numel(), isMax, omitNan, best, idx1, minMaxWorkers());
    return keel::make_tuple(makeScalarT<T>(best, outType, mr), Value::scalar(idx1, mr));
}

template <typename T>
keel::Tuple<Value, Value>
reduceMinMaxAlongDimT(const Value &x, keel::i32 dim, bool isMax, bool omitNan,
                      ValueType outType, keel::Allocator *mr)
{
    if (x.isScalar() || x.dims().isVector()) {
        if (dim <= 0)
            return reduceMinMaxScalarOrVecT<T>(x, isMax, omitNan, outType, mr);
        if (dim != numkit::sys::firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            const T *src = static_cast<const T *>(x.rawData());
            if (!x.dims().isVector()) {
                return keel::make_tuple(makeScalarT<T>(src[0], outType, mr),
                                        Value::scalar(1.0, mr));
            }
            Value out    = createMatrixUninit({x.dims().rows(), x.dims().cols(), 0}, outType, mr);
            Value outIdx = createMatrixUninit({x.dims().rows(), x.dims().cols(), 0}, ValueType::DOUBLE, mr);
            keel::copy_n(src, n, static_cast<T *>(out.rawDataMut()));
            keel::fill_n(outIdx.doubleDataMut(), n, 1.0);
            return keel::make_tuple(keel::move(out), keel::move(outIdx));
        }
        return reduceMinMaxScalarOrVecT<T>(x, isMax, omitNan, outType, mr);
    }
    const keel::i32 redDim = (dim <= 0) ? numkit::sys::firstNonSingletonDim(x) : dim;
    auto [out, outIdx] = allocMinMaxOutputs(x, redDim, outType, mr);
    const auto ext = numkit::sys::bnoExtentForDim(x.dims(), redDim);
    keel::vmath::reduce_minmax_bno<T>(
        static_cast<const T *>(x.rawData()),
        ext.B, ext.N, ext.O, isMax, omitNan,
        static_cast<T *>(out.rawDataMut()),
        outIdx.doubleDataMut(),
        minMaxWorkers());
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}

keel::Tuple<Value, Value>
reduceMinMaxComplex(const Value &x, keel::i32 dim, bool isMax, bool omitNan, keel::Allocator *mr)
{
    if (x.isScalar() || x.dims().isVector()) {
        if (dim > 0 && dim != numkit::sys::firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            if (!x.dims().isVector())
                return keel::make_tuple(Value::complexScalar(x.complexData()[0], mr), Value::scalar(1.0, mr));
            Value out    = createMatrixUninit({x.dims().rows(), x.dims().cols(), 0}, ValueType::COMPLEX, mr);
            Value outIdx = createMatrixUninit({x.dims().rows(), x.dims().cols(), 0}, ValueType::DOUBLE, mr);
            keel::copy_n(x.complexData(), n, out.complexDataMut());
            keel::fill_n(outIdx.doubleDataMut(), n, 1.0);
            return keel::make_tuple(keel::move(out), keel::move(outIdx));
        }
        keel::c64 best{};
        keel::f64 idx1 = 1.0;
        keel::vmath::reduce_minmax_complex_1d(x.complexData(), x.numel(), isMax, omitNan, best, idx1);
        return keel::make_tuple(Value::complexScalar(best, mr), Value::scalar(idx1, mr));
    }
    const keel::i32 redDim = (dim <= 0) ? numkit::sys::firstNonSingletonDim(x) : dim;
    auto [out, outIdx] = allocMinMaxOutputs(x, redDim, ValueType::COMPLEX, mr);
    const auto ext = numkit::sys::bnoExtentForDim(x.dims(), redDim);
    keel::vmath::reduce_minmax_complex_bno(
        x.complexData(), ext.B, ext.N, ext.O, isMax, omitNan,
        out.complexDataMut(), outIdx.doubleDataMut());
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}

keel::Tuple<Value, Value>
dispatchMinMax(const Value &x, keel::i32 dim, bool isMax, bool omitNan,
               keel::Allocator *mr, const char *fn)
{
    if (x.numel() == 0)
        return emptyMinMaxResult(x, (dim > 0) ? dim : -1, x.type(), mr);

    const keel::i32 resolvedDim = (dim > 0) ? numkit::sys::resolveDim(x, dim, fn) : 0;
    const ValueType vt = x.type();
    if (vt == ValueType::COMPLEX)
        return reduceMinMaxComplex(x, resolvedDim, isMax, omitNan, mr);
    if (omitNan) {
        if (vt == ValueType::DOUBLE)
            return reduceMinMaxAlongDimT<keel::f64>(x, resolvedDim, isMax, true, ValueType::DOUBLE, mr);
        if (vt == ValueType::SINGLE)
            return reduceMinMaxAlongDimT<keel::f32>(x, resolvedDim, isMax, true, ValueType::SINGLE, mr);
    }

    switch (vt) {
    case ValueType::DOUBLE:  return reduceMinMaxAlongDimT<keel::f64>(x, resolvedDim, isMax, false, ValueType::DOUBLE, mr);
    case ValueType::SINGLE:  return reduceMinMaxAlongDimT<keel::f32>(x, resolvedDim, isMax, false, ValueType::SINGLE, mr);
    case ValueType::INT8:    return reduceMinMaxAlongDimT<keel::i8 >(x, resolvedDim, isMax, false, ValueType::INT8, mr);
    case ValueType::INT16:   return reduceMinMaxAlongDimT<keel::i16>(x, resolvedDim, isMax, false, ValueType::INT16, mr);
    case ValueType::INT32:   return reduceMinMaxAlongDimT<keel::i32>(x, resolvedDim, isMax, false, ValueType::INT32, mr);
    case ValueType::INT64:   return reduceMinMaxAlongDimT<keel::i64>(x, resolvedDim, isMax, false, ValueType::INT64, mr);
    case ValueType::UINT8:   return reduceMinMaxAlongDimT<keel::u8 >(x, resolvedDim, isMax, false, ValueType::UINT8, mr);
    case ValueType::UINT16:  return reduceMinMaxAlongDimT<keel::u16>(x, resolvedDim, isMax, false, ValueType::UINT16, mr);
    case ValueType::UINT32:  return reduceMinMaxAlongDimT<keel::u32>(x, resolvedDim, isMax, false, ValueType::UINT32, mr);
    case ValueType::UINT64:  return reduceMinMaxAlongDimT<keel::u64>(x, resolvedDim, isMax, false, ValueType::UINT64, mr);
    case ValueType::LOGICAL: return reduceMinMaxAlongDimT<keel::u8 >(x, resolvedDim, isMax, false, ValueType::LOGICAL, mr);
    case ValueType::CHAR:    return reduceMinMaxAlongDimT<CharStorage>(x, resolvedDim, isMax, false, ValueType::CHAR, mr);
    default:
        throw Error(keel::format("{}: unsupported input type", fn),
                    0, 0, fn, "", keel::format("numkit:{}:type", fn));
    }
}

} // namespace

keel::Tuple<Value, Value> max(const Value &x, keel::Allocator *mr)
{
    return dispatchMinMax(x, 0, /*isMax=*/true, /*omitNan=*/false, mr, "max");
}

keel::Tuple<Value, Value> min(const Value &x, keel::Allocator *mr)
{
    return dispatchMinMax(x, 0, /*isMax=*/false, /*omitNan=*/false, mr, "min");
}

keel::Tuple<Value, Value> max(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, /*isMax=*/true, /*omitNan=*/false, mr, "max");
}

keel::Tuple<Value, Value> min(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, /*isMax=*/false, /*omitNan=*/false, mr, "min");
}

keel::Tuple<Value, Value> maxOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, /*isMax=*/true, /*omitNan=*/true, mr, "max");
}

keel::Tuple<Value, Value> minOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, /*isMax=*/false, /*omitNan=*/true, mr, "min");
}

namespace {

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

template <bool IsMax>
Value complexBinaryMinMax(const Value &a, const Value &b, bool omitNan, keel::Allocator *p)
{
    return elementwiseComplex(a, b,
        [omitNan](keel::c64 x, keel::c64 y) { return complexMinMaxPick<IsMax>(x, y, omitNan); }, p);
}

template <typename ScalarFn>
Value tryFastBinaryDoubleMinMax(const Value &a, const Value &b, ScalarFn fn, keel::Allocator *p)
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

inline keel::String lowercaseCharArg(const Value &v)
{
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    return s;
}

keel::usize stripTrailingMaxMinFlags(keel::ArrayRef<Value> opts, bool &omitNan, bool &linear)
{
    // The reference engine's default for max/min is 'omitnan' (NaN is ignored unless every
    // element is NaN). Only an explicit 'includenan' turns omission off.
    omitNan = true;
    linear = false;
    keel::usize n = opts.size();
    while (n >= 1u && opts[n - 1u].type() == ValueType::CHAR) {
        const keel::String s = lowercaseCharArg(opts[n - 1u]);
        if (s == "omitnan")    { omitNan = true;  --n; continue; }
        if (s == "includenan") { omitNan = false; --n; continue; }
        if (s == "linear")     { linear = true;   --n; continue; }
        break;
    }
    return n;
}

Value toLinearMaxMinIndex(const Value &idx, const Value &a0,
                          keel::ArrayRef<keel::i32> redDims,
                          keel::Allocator *mr)
{
    (void)mr;
    if (idx.isEmpty()) return idx;
    const keel::i32 nd = keel::max(2, a0.dims().ndim());
    keel::SmallArray<keel::u8, 16> listed(keel::as<keel::usize>(nd) + 1u, keel::u8{0u});
    for (keel::i32 d : redDims)
        if (d >= 1 && d <= nd)
            listed[keel::as<keel::usize>(d)] = 1u;

    keel::SmallArray<keel::Pair<keel::usize, keel::usize>, 8> nonListedDims;
    keel::SmallArray<keel::Pair<keel::usize, keel::usize>, 8> listedDims;
    keel::usize stride = 1;
    for (keel::i32 d = 1; d <= nd; ++d) {
        const keel::usize sz = (d <= a0.dims().ndim()) ? a0.dims().dim(d - 1) : 1;
        if (listed[keel::as<keel::usize>(d)])
            listedDims.emplace_back(sz, stride);
        else
            nonListedDims.emplace_back(sz, stride);
        stride *= sz;
    }

    Value out = idx;
    keel::f64 *dst = out.doubleDataMut();
    const keel::usize total = out.numel();
    for (keel::usize q = 0; q < total; ++q) {
        const keel::f64 v = dst[q];
        if (!keel::is_finite(v) || v < 1.0) continue;
        const keel::usize k = keel::as<keel::usize>(v) - 1;

        keel::usize remQ = q;
        keel::usize baseOff = 0;
        for (const auto &[dimSz, st] : nonListedDims) {
            const keel::usize coord = (dimSz > 0) ? (remQ % dimSz) : 0;
            remQ = (dimSz > 0) ? (remQ / dimSz) : 0;
            baseOff += coord * st;
        }

        keel::usize remK = k;
        keel::usize redOff = 0;
        for (const auto &[dimSz, st] : listedDims) {
            const keel::usize coord = (dimSz > 0) ? (remK % dimSz) : 0;
            remK = (dimSz > 0) ? (remK / dimSz) : 0;
            redOff += coord * st;
        }

        dst[q] = keel::as<keel::f64>(1 + baseOff + redOff);
    }
    return out;
}

template <bool IsMax>
Value binaryIncludeNanReal(const Value &a, const Value &b, keel::Allocator *mr)
{
    Value r = IsMax ? max(a, b, mr) : min(a, b, mr);
    if (a.isComplex() || b.isComplex())
        return r;
    if ((a.type() != ValueType::DOUBLE && a.type() != ValueType::SINGLE)
        && (b.type() != ValueType::DOUBLE && b.type() != ValueType::SINGLE))
        return r;
    // Propagate NaNs from either operand when 'includenan' was explicitly requested.
    const auto &od = r.dims();
    const keel::usize total = r.numel();
    if (total == 0u)
        return r;
    auto hasNanAt = [](const Value &v, const Dims &outDims, keel::usize lin) -> bool {
        if (v.type() != ValueType::DOUBLE && v.type() != ValueType::SINGLE)
            return false;
        if (v.isScalar())
            return keel::is_nan(v.toScalar());
        if (v.dims() == outDims) {
            return (v.type() == ValueType::DOUBLE)
                ? keel::is_nan(v.doubleData()[lin])
                : keel::is_nan(v.singleData()[lin]);
        }
        keel::usize rem = lin;
        keel::usize off = 0u;
        keel::usize stride = 1u;
        const keel::i32 nd = outDims.ndim();
        for (keel::i32 d = 0; d < nd; ++d) {
            const keel::usize osz = outDims.dim(d);
            const keel::usize coord = (osz > 0u) ? (rem % osz) : 0u;
            rem = (osz > 0u) ? (rem / osz) : 0u;
            const keel::usize vsz = (d < v.dims().ndim()) ? v.dims().dim(d) : 1u;
            if (vsz > 1u)
                off += coord * stride;
            stride *= vsz;
        }
        return (v.type() == ValueType::DOUBLE)
            ? keel::is_nan(v.doubleData()[off])
            : keel::is_nan(v.singleData()[off]);
    };
    if (r.type() == ValueType::DOUBLE) {
        keel::f64 *dst = r.doubleDataMut();
        const keel::f64 qnan = keel::Limits<keel::f64>::quiet_nan();
        for (keel::usize i = 0u; i < total; ++i) {
            if (hasNanAt(a, od, i) || hasNanAt(b, od, i))
                dst[i] = qnan;
        }
    } else if (r.type() == ValueType::SINGLE) {
        keel::f32 *dst = r.singleDataMut();
        const keel::f32 qnan = keel::Limits<keel::f32>::quiet_nan();
        for (keel::usize i = 0u; i < total; ++i) {
            if (hasNanAt(a, od, i) || hasNanAt(b, od, i))
                dst[i] = qnan;
        }
    }
    return r;
}

template <bool IsMax>
void minMaxMultiOptsImpl(const Value &first, keel::ArrayRef<Value> opts,
                         keel::MutArrayRef<Value> outs, const char *fn,
                         keel::Allocator *mr)
{
    if (opts.size() > 4u)
        argcheck::checkNargin(1u + opts.size(), 1u, 5u, fn);

    bool omitNan = false;
    bool linear = false;
    const keel::usize n = stripTrailingMaxMinFlags(opts, omitNan, linear);

    // Reference engine returns DOUBLE (the code points) for max/min of a CHAR array —
    // the char class is NOT preserved. Promote char operands to double up front.
    const Value a0 = first.isChar() ? sys::toDoubleArray(first, mr) : first;
    if (n >= 1u && !opts[0].isEmpty()) {
        const Value a1 = opts[0].isChar() ? sys::toDoubleArray(opts[0], mr) : opts[0];
        if (!outs.empty()) {
            if constexpr (IsMax)
                outs[0] = omitNan ? maxOmitNanBinary(a0, a1, mr) : binaryIncludeNanReal<true>(a0, a1, mr);
            else
                outs[0] = omitNan ? minOmitNanBinary(a0, a1, mr) : binaryIncludeNanReal<false>(a0, a1, mr);
        }
        return;
    }

    auto runUnary = [&](const Value &in, keel::i32 d) -> keel::Tuple<Value, Value> {
        if constexpr (IsMax)
            return omitNan ? maxOmitNan(in, d, mr) : max(in, d, mr);
        else
            return omitNan ? minOmitNan(in, d, mr) : min(in, d, mr);
    };

    for (keel::usize i = 0u; i < n; ++i) {
        if (opts[i].type() == ValueType::CHAR && lowercaseCharArg(opts[i]) == "all") {
            Value flat = reshape(a0, a0.numel(), 1, 0, mr);
            auto [v, ix] = runUnary(flat, 0);
            if (!outs.empty()) outs[0] = keel::move(v);
            if (outs.size() > 1u) outs[1] = keel::move(ix);
            return;
        }
    }

    keel::i32 dim = 0;
    keel::SmallArray<keel::i32, 8> vecdimSet;
    if (n >= 2u && !opts[1].isEmpty()) {
        if (opts[1].numel() > 1)
            vecdimSet = vecdim::parseDimSet(opts[1], fn);
        else
            dim = argcheck::dimArg(opts[1], fn);
    }
    if (!vecdimSet.empty()) {
        if (outs.size() > 1u && !linear)
            throw Error(keel::format("{}: returning two outputs with a dimension "
                                     "vector requires the 'linear' option", fn),
                        0, 0, fn, "", keel::format_small<96>("numkit:{}:vecdimLinear", fn));
        Value c = vecdim::collapseDims(a0, vecdimSet, mr);
        auto [val, idx] = runUnary(c, keel::as<keel::i32>(c.dims().ndim()));
        if (!outs.empty())
            outs[0] = vecdim::expandReduced(keel::move(val), a0, vecdimSet, mr);
        if (outs.size() > 1u) {
            Value linIdx = toLinearMaxMinIndex(idx, a0, vecdimSet, mr);
            outs[1] = vecdim::expandReduced(keel::move(linIdx), a0, vecdimSet, mr);
        }
        return;
    }

    auto [val, idx] = runUnary(a0, dim);
    if (!outs.empty()) outs[0] = keel::move(val);
    if (outs.size() > 1u) {
        if (linear) {
            const keel::i32 effDim = (dim > 0) ? dim : keel::max(1, numkit::sys::firstNonSingletonDim(a0));
            const keel::i32 redArr[1] = {effDim};
            outs[1] = toLinearMaxMinIndex(idx, a0, keel::ArrayRef<keel::i32>(redArr, 1), mr);
        } else {
            outs[1] = keel::move(idx);
        }
    }
}

} // namespace

Value max(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<true>(a, b, /*omitNan=*/false, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept { return keel::fmax(aa, bb); };
    {
        Value fast = tryFastBinaryDoubleMinMax(a, b, fn, p);
        if (!fast.isUnset()) return fast;
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b,
            [](auto x, auto y) {
                using T = decltype(x);
                if constexpr (keel::IsFloatingPoint<T>) return keel::fmax(x, y);
                else return x > y ? x : y;
            }, p);
        if (!r.isUnset()) return r;
    }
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

void max(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    minMaxMultiOptsImpl<true>(a, opts, outs, "max", mr);
}

void min(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    minMaxMultiOptsImpl<false>(a, opts, outs, "min", mr);
}

} // namespace numkit::builtin
