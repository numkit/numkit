// src/builtin/datafun/minmax_reductions.cpp
//
// Thin Value-level min/max dispatchers over dim / all / omitnan / complex,
// delegating strided B x N x O and 1-D parallel kernels to keel::vmath.

#include <keel/core.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/builtin/datafun.hpp>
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

} // namespace numkit::builtin
