// src/builtin/elmat/matrix_grids_scan.cpp
//
// Matrix scan/diff/nonzero operations over Value, delegating cumulative scans,
// discrete differences, and nonzero counting to keel::vmath.

#include <keel/core.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/sys/coercions.hpp>
#include <keel/algo.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/sys/reductions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "elmat_nonzero_internal.hpp"

namespace numkit::builtin {

namespace {

template <typename T, typename Reader>
Value collectTypedNonzeros(const Value &x, ValueType outType, Reader read, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<T> vals(scratch.allocator());
    detail::forEachNonzero(x, [&](keel::usize i) { vals.push_back(read(i)); });
    auto r = Value::matrix(vals.size(), 1, outType, mr);
    if (!vals.empty()) {
        T *dst = nullptr;
        if constexpr (keel::IsSame<T, keel::u8>) {
            dst = (outType == ValueType::LOGICAL) ? r.logicalDataMut() : r.dataMut<keel::u8>();
        } else {
            dst = r.dataMut<T>();
        }
        keel::mem_copy(dst, vals.data(), vals.size() * sizeof(T));
    }
    return r;
}

Value allocSameShapeUninit(const Value &x, ValueType vt, keel::Allocator *mr, const char *fn)
{
    const auto &dd = x.dims();
    const keel::i32 nd = dd.ndim();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (nd > kMaxNd)
        throw Error(keel::format("{}: rank exceeds 32", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));
    keel::usize outDims[kMaxNd];
    for (keel::i32 i = 0; i < nd; ++i) outDims[i] = dd.dim(i);
    return Value::matrixNDUninit(outDims, nd, vt, mr);
}

Value cumIntegerNative(const Value &x, keel::i32 dim, bool isProd, keel::Allocator *mr)
{
    const keel::i32 d = (dim > 0)
        ? numkit::sys::resolveDim(x, dim, isProd ? "cumprod" : "cumsum")
        : sys::firstNonSingletonDim(x);
    Value r = allocSameShapeUninit(x, x.type(), mr, isProd ? "cumprod" : "cumsum");
    if (x.numel() == 0) return r;

    const auto ext = numkit::sys::bnoExtentForDim(x.dims(), d);
    if (ext.B == 0u || ext.N == 0u || ext.O == 0u) return r;

    const keel::vmath::CumScanOp op = isProd
        ? keel::vmath::CumScanOp::Prod
        : keel::vmath::CumScanOp::Sum;
    switch (x.type()) {
    case ValueType::INT8:   keel::vmath::cumscan_bno_int_sat<keel::i8> (op, x.int8Data(),   ext.B, ext.N, ext.O, false, r.int8DataMut());   break;
    case ValueType::INT16:  keel::vmath::cumscan_bno_int_sat<keel::i16>(op, x.int16Data(),  ext.B, ext.N, ext.O, false, r.int16DataMut());  break;
    case ValueType::INT32:  keel::vmath::cumscan_bno_int_sat<keel::i32>(op, x.int32Data(),  ext.B, ext.N, ext.O, false, r.int32DataMut());  break;
    case ValueType::INT64:  keel::vmath::cumscan_bno_int_sat<keel::i64>(op, x.int64Data(),  ext.B, ext.N, ext.O, false, r.int64DataMut());  break;
    case ValueType::UINT8:  keel::vmath::cumscan_bno_int_sat<keel::u8> (op, x.uint8Data(),  ext.B, ext.N, ext.O, false, r.uint8DataMut());  break;
    case ValueType::UINT16: keel::vmath::cumscan_bno_int_sat<keel::u16>(op, x.uint16Data(), ext.B, ext.N, ext.O, false, r.uint16DataMut()); break;
    case ValueType::UINT32: keel::vmath::cumscan_bno_int_sat<keel::u32>(op, x.uint32Data(), ext.B, ext.N, ext.O, false, r.uint32DataMut()); break;
    case ValueType::UINT64: keel::vmath::cumscan_bno_int_sat<keel::u64>(op, x.uint64Data(), ext.B, ext.N, ext.O, false, r.uint64DataMut()); break;
    default: break;
    }
    return r;
}

Value cumComplexAlongDim(const Value &x, keel::i32 d, keel::vmath::CumScanOp op,
                         bool omitNan, const char *fn, keel::Allocator *mr)
{
    Value r = allocSameShapeUninit(x, x.type(), mr, fn);
    if (x.numel() == 0u) return r;
    const auto ext = numkit::sys::bnoExtentForDim(x.dims(), d);
    if (ext.N == 0u || ext.B == 0u || ext.O == 0u) return r;
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::cumscan_bno_c32(
            op, x.complexSingleData(), ext.B, ext.N, ext.O, /*reverse=*/false, omitNan, r.complexSingleDataMut());
    } else {
        keel::vmath::cumscan_bno_c64(
            op, x.complexData(), ext.B, ext.N, ext.O, /*reverse=*/false, omitNan, r.complexDataMut());
    }
    return r;
}

Value cumScanDispatch(const Value &x, keel::i32 dim, keel::vmath::CumScanOp op,
                      bool omitNan, const char *fn, keel::Allocator *mr)
{
    if (x.isEmpty())
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    if (x.isScalar()) {
        auto r = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        r.doubleDataMut()[0] = x.toScalar();
        return r;
    }
    if (x.dims().isVector()) {
        auto r = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        keel::vmath::cumscan_bno_f64(op, x.doubleData(), 1u, x.numel(), 1u, false, omitNan, r.doubleDataMut());
        return r;
    }

    const keel::i32 d = numkit::sys::resolveDim(x, dim, fn);
    const keel::i32 nd = x.dims().ndim();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (nd > kMaxNd)
        throw Error(keel::format("{}: rank exceeds 32", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));
    if (d > nd)
        return x;

    Value r = allocSameShapeUninit(x, ValueType::DOUBLE, mr, fn);
    const auto ext = numkit::sys::bnoExtentForDim(x.dims(), d);
    keel::vmath::cumscan_bno_f64(op, x.doubleData(), ext.B, ext.N, ext.O, false, omitNan, r.doubleDataMut());
    return r;
}

Value makeDiffOutput(const Dims &srcDims, keel::i32 d, keel::usize step, ValueType vt,
                     keel::Allocator *mr)
{
    const keel::i32 nd = srcDims.ndim();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (nd > kMaxNd)
        throw Error("diff: rank exceeds 32",
                    0, 0, "diff", "", "numkit:diff:tooManyDims");
    keel::usize outDims[kMaxNd];
    for (keel::i32 i = 0; i < nd; ++i) outDims[i] = srcDims.dim(i);
    outDims[d - 1] = (outDims[d - 1] >= step) ? outDims[d - 1] - step : 0;
    return Value::matrixND(outDims, nd, vt, mr);
}

Value diffInteger(const Value &x, keel::i32 n, keel::i32 d, keel::Allocator *mr)
{
    const ValueType vt = x.type();
    Value cur = x;
    for (keel::i32 pass = 0; pass < n; ++pass) {
        const auto &curDims = cur.dims();
        Value out = makeDiffOutput(curDims, d, 1u, vt, mr);
        const auto ext = numkit::sys::bnoExtentForDim(curDims, d);
        switch (vt) {
        case ValueType::INT8:   keel::vmath::diff_once_bno_int_sat<keel::i8> (cur.int8Data(),   ext.B, ext.N, ext.O, out.int8DataMut());   break;
        case ValueType::INT16:  keel::vmath::diff_once_bno_int_sat<keel::i16>(cur.int16Data(),  ext.B, ext.N, ext.O, out.int16DataMut());  break;
        case ValueType::INT32:  keel::vmath::diff_once_bno_int_sat<keel::i32>(cur.int32Data(),  ext.B, ext.N, ext.O, out.int32DataMut());  break;
        case ValueType::INT64:  keel::vmath::diff_once_bno_int_sat<keel::i64>(cur.int64Data(),  ext.B, ext.N, ext.O, out.int64DataMut());  break;
        case ValueType::UINT8:  keel::vmath::diff_once_bno_int_sat<keel::u8> (cur.uint8Data(),  ext.B, ext.N, ext.O, out.uint8DataMut());  break;
        case ValueType::UINT16: keel::vmath::diff_once_bno_int_sat<keel::u16>(cur.uint16Data(), ext.B, ext.N, ext.O, out.uint16DataMut()); break;
        case ValueType::UINT32: keel::vmath::diff_once_bno_int_sat<keel::u32>(cur.uint32Data(), ext.B, ext.N, ext.O, out.uint32DataMut()); break;
        case ValueType::UINT64: keel::vmath::diff_once_bno_int_sat<keel::u64>(cur.uint64Data(), ext.B, ext.N, ext.O, out.uint64DataMut()); break;
        default: break;
        }
        cur = keel::move(out);
    }
    return cur;
}

} // namespace

// ── nnz / nonzeros ───────────────────────────────────────────────────

Value nnz(const Value &x, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n == 0)
        return Value::scalar(0.0, mr);
    keel::usize count = 0u;
    switch (x.type()) {
    case ValueType::LOGICAL: count = keel::vmath::count_nonzero<keel::u8>(x.logicalData(), n); break;
    case ValueType::DOUBLE:         count = keel::vmath::count_nonzero<keel::f64>(x.doubleData(), n); break;
    case ValueType::SINGLE:         count = keel::vmath::count_nonzero<keel::f32>(x.singleData(), n); break;
    case ValueType::COMPLEX:        count = keel::vmath::count_nonzero<keel::c64>(x.complexData(), n); break;
    case ValueType::COMPLEX_SINGLE: count = keel::vmath::count_nonzero<keel::c32>(x.complexSingleData(), n); break;
    case ValueType::INT8:    count = keel::vmath::count_nonzero<keel::i8>(x.int8Data(), n); break;
    case ValueType::INT16:   count = keel::vmath::count_nonzero<keel::i16>(x.int16Data(), n); break;
    case ValueType::INT32:   count = keel::vmath::count_nonzero<keel::i32>(x.int32Data(), n); break;
    case ValueType::INT64:   count = keel::vmath::count_nonzero<keel::i64>(x.int64Data(), n); break;
    case ValueType::UINT8:   count = keel::vmath::count_nonzero<keel::u8>(x.uint8Data(), n); break;
    case ValueType::UINT16:  count = keel::vmath::count_nonzero<keel::u16>(x.uint16Data(), n); break;
    case ValueType::UINT32:  count = keel::vmath::count_nonzero<keel::u32>(x.uint32Data(), n); break;
    case ValueType::UINT64:  count = keel::vmath::count_nonzero<keel::u64>(x.uint64Data(), n); break;
    default:
        throw Error("nnz/nonzeros: unsupported element type",
                    0, 0, "nnz", "", "numkit:nnz:badType");
    }
    return Value::scalar(keel::as<keel::f64>(count), mr);
}

Value nonzeros(const Value &x, keel::Allocator *mr)
{
    if (x.numel() == 0) {
        const ValueType outT = (x.type() == ValueType::EMPTY) ? ValueType::DOUBLE : x.type();
        return Value::matrix(0, 1, outT, mr);
    }
    switch (x.type()) {
    case ValueType::LOGICAL: {
        const keel::u8 *p = x.logicalData();
        return collectTypedNonzeros<keel::u8>(x, ValueType::LOGICAL, [&](keel::usize i) -> keel::u8 { return p[i]; }, mr);
    }
    case ValueType::DOUBLE: {
        const keel::f64 *p = x.doubleData();
        return collectTypedNonzeros<keel::f64>(x, ValueType::DOUBLE, [&](keel::usize i) -> keel::f64 { return p[i]; }, mr);
    }
    case ValueType::SINGLE: {
        const keel::f32 *p = x.singleData();
        return collectTypedNonzeros<keel::f32>(x, ValueType::SINGLE, [&](keel::usize i) -> keel::f32 { return p[i]; }, mr);
    }
    case ValueType::COMPLEX: {
        const keel::c64 *p = x.complexData();
        return collectTypedNonzeros<keel::c64>(x, ValueType::COMPLEX, [&](keel::usize i) -> keel::c64 { return p[i]; }, mr);
    }
    case ValueType::COMPLEX_SINGLE: {
        const keel::c32 *p = x.complexSingleData();
        return collectTypedNonzeros<keel::c32>(x, ValueType::COMPLEX_SINGLE, [&](keel::usize i) -> keel::c32 { return p[i]; }, mr);
    }
    case ValueType::INT8: {
        const keel::i8 *p = x.int8Data();
        return collectTypedNonzeros<keel::i8>(x, ValueType::INT8, [&](keel::usize i) -> keel::i8 { return p[i]; }, mr);
    }
    case ValueType::INT16: {
        const keel::i16 *p = x.int16Data();
        return collectTypedNonzeros<keel::i16>(x, ValueType::INT16, [&](keel::usize i) -> keel::i16 { return p[i]; }, mr);
    }
    case ValueType::INT32: {
        const keel::i32 *p = x.int32Data();
        return collectTypedNonzeros<keel::i32>(x, ValueType::INT32, [&](keel::usize i) -> keel::i32 { return p[i]; }, mr);
    }
    case ValueType::INT64: {
        const keel::i64 *p = x.int64Data();
        return collectTypedNonzeros<keel::i64>(x, ValueType::INT64, [&](keel::usize i) -> keel::i64 { return p[i]; }, mr);
    }
    case ValueType::UINT8: {
        const keel::u8 *p = x.uint8Data();
        return collectTypedNonzeros<keel::u8>(x, ValueType::UINT8, [&](keel::usize i) -> keel::u8 { return p[i]; }, mr);
    }
    case ValueType::UINT16: {
        const keel::u16 *p = x.uint16Data();
        return collectTypedNonzeros<keel::u16>(x, ValueType::UINT16, [&](keel::usize i) -> keel::u16 { return p[i]; }, mr);
    }
    case ValueType::UINT32: {
        const keel::u32 *p = x.uint32Data();
        return collectTypedNonzeros<keel::u32>(x, ValueType::UINT32, [&](keel::usize i) -> keel::u32 { return p[i]; }, mr);
    }
    case ValueType::UINT64: {
        const keel::u64 *p = x.uint64Data();
        return collectTypedNonzeros<keel::u64>(x, ValueType::UINT64, [&](keel::usize i) -> keel::u64 { return p[i]; }, mr);
    }
    default:
        throw Error("nonzeros: unsupported element type",
                    0, 0, "nonzeros", "", "numkit:nonzeros:badType");
    }
}

// ── Cumulative scans ─────────────────────────────────────────────────

Value cumsum(const Value &x, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return cumIntegerNative(x, 0, /*isProd=*/false, mr);
    if (x.isComplex())
        return cumComplexAlongDim(x, sys::firstNonSingletonDim(x), keel::vmath::CumScanOp::Sum, false, "cumsum", mr);
    if (x.isLogical())
        return cumsum(sys::toDoubleArray(x, mr), mr);
    if (x.isScalar()) {
        auto r = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        r.doubleDataMut()[0] = x.toScalar();
        return r;
    }
    if (x.dims().isVector()) {
        auto r = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        keel::vmath::cumscan_bno_f64(keel::vmath::CumScanOp::Sum, x.doubleData(), 1u, x.numel(), 1u, false, false, r.doubleDataMut());
        return r;
    }
    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    auto r = Value::matrix(R, C, ValueType::DOUBLE, mr);
    if (R > 0u && C > 0u) {
        keel::vmath::cumscan_bno_f64(keel::vmath::CumScanOp::Sum, x.doubleData(), 1u, R, C, false, false, r.doubleDataMut());
    }
    return r;
}

Value cumsum(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return cumIntegerNative(x, dim, /*isProd=*/false, mr);
    if (x.isComplex()) {
        return cumComplexAlongDim(
            x, dim <= 0 ? sys::firstNonSingletonDim(x) : dim,
            keel::vmath::CumScanOp::Sum, false, "cumsum", mr);
    }
    if (x.isLogical())
        return cumsum(sys::toDoubleArray(x, mr), dim, mr);
    if (dim <= 0) return cumsum(x, mr);
    if (x.dims().isVector() || x.isScalar()) return cumsum(x, mr);

    const keel::i32 d = numkit::sys::resolveDim(x, dim, "cumsum");
    if (d > x.dims().ndim()) return x;

    Value r = allocSameShapeUninit(x, ValueType::DOUBLE, mr, "cumsum");
    if (x.numel() == 0) return r;
    const auto ext = numkit::sys::bnoExtentForDim(x.dims(), d);
    keel::vmath::cumscan_bno_f64(
        keel::vmath::CumScanOp::Sum, x.doubleData(), ext.B, ext.N, ext.O, false, false, r.doubleDataMut());
    return r;
}

Value cumprod(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return cumIntegerNative(x, dim, /*isProd=*/true, mr);
    if (x.isComplex()) {
        return cumComplexAlongDim(
            x, dim <= 0 ? sys::firstNonSingletonDim(x) : dim,
            keel::vmath::CumScanOp::Prod, false, "cumprod", mr);
    }
    if (x.isLogical())
        return cumprod(sys::toDoubleArray(x, mr), dim, mr);
    return cumScanDispatch(x, dim, keel::vmath::CumScanOp::Prod, false, "cumprod", mr);
}

Value cummax(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isLogical() || isIntegerType(x.type()))
        return sys::narrowDoubleToType(cummax(sys::toDoubleArray(x, mr), dim, mr), x.type(), mr);
    if (x.isComplex()) {
        return cumComplexAlongDim(
            x, dim <= 0 ? sys::firstNonSingletonDim(x) : dim,
            keel::vmath::CumScanOp::Max, true, "cummax", mr);
    }
    return cumScanDispatch(x, dim, keel::vmath::CumScanOp::Max, /*omitNan=*/true, "cummax", mr);
}

Value cummin(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isLogical() || isIntegerType(x.type()))
        return sys::narrowDoubleToType(cummin(sys::toDoubleArray(x, mr), dim, mr), x.type(), mr);
    if (x.isComplex()) {
        return cumComplexAlongDim(
            x, dim <= 0 ? sys::firstNonSingletonDim(x) : dim,
            keel::vmath::CumScanOp::Min, true, "cummin", mr);
    }
    return cumScanDispatch(x, dim, keel::vmath::CumScanOp::Min, /*omitNan=*/true, "cummin", mr);
}

// ── diff: discrete difference ────────────────────────────────────────

Value diff(const Value &x, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    if (n < 1)
        throw Error("diff: Difference order N must be a positive integer scalar",
                    0, 0, "diff", "", "numkit:diff:badOrder");

    const bool isInt = isIntegerType(x.type());
    if (x.isScalar())
        return Value::matrix(1, 0, isInt ? x.type() : ValueType::DOUBLE, mr);

    const keel::i32 d = numkit::sys::resolveDim(x, dim, "diff");
    const auto &dd = x.dims();
    const keel::usize sliceLen = (d >= 1 && d <= dd.ndim()) ? dd.dim(d - 1) : 1;

    if (sliceLen <= keel::as<keel::usize>(n)) {
        if (isInt) {
            const keel::i32 nd = dd.ndim();
            keel::usize outDims[Dims::kMaxRank];
            for (keel::i32 i = 0; i < nd; ++i) outDims[i] = dd.dim(i);
            outDims[d - 1] = 0;
            return Value::matrixND(outDims, nd, x.type(), mr);
        }
        return makeDiffOutput(dd, d, sliceLen, ValueType::DOUBLE, mr);
    }

    if (isInt)
        return diffInteger(x, n, d, mr);

    if (x.type() == ValueType::COMPLEX_SINGLE) {
        Value cur = x;
        for (keel::i32 pass = 0; pass < n; ++pass) {
            const auto &curDims = cur.dims();
            auto out = makeDiffOutput(curDims, d, 1u, ValueType::COMPLEX_SINGLE, mr);
            const auto ext = numkit::sys::bnoExtentForDim(curDims, d);
            keel::vmath::diff_once_bno_c32(cur.complexSingleData(), ext.B, ext.N, ext.O, out.complexSingleDataMut());
            cur = keel::move(out);
        }
        return cur;
    }
    if (x.type() == ValueType::COMPLEX) {
        Value cur = x;
        for (keel::i32 pass = 0; pass < n; ++pass) {
            const auto &curDims = cur.dims();
            auto out = makeDiffOutput(curDims, d, 1u, ValueType::COMPLEX, mr);
            const auto ext = numkit::sys::bnoExtentForDim(curDims, d);
            keel::vmath::diff_once_bno_c64(cur.complexData(), ext.B, ext.N, ext.O, out.complexDataMut());
            cur = keel::move(out);
        }
        return cur;
    }

    Value cur = sys::toDoubleArray(x, mr);
    for (keel::i32 pass = 0; pass < n; ++pass) {
        const auto &curDims = cur.dims();
        auto out = makeDiffOutput(curDims, d, 1u, ValueType::DOUBLE, mr);
        const auto ext = numkit::sys::bnoExtentForDim(curDims, d);
        keel::vmath::diff_once_bno_f64(cur.doubleData(), ext.B, ext.N, ext.O, out.doubleDataMut());
        cur = keel::move(out);
    }
    return cur;
}

// ── xor (elementwise logical) ────────────────────────────────────────

Value xorOf(const Value &a, const Value &b, keel::Allocator *mr)
{
    auto ad = sys::toDoubleArray(a, mr);
    auto bd = sys::toDoubleArray(b, mr);
    auto d = elementwiseDouble(ad, bd,
        [](keel::f64 aa, keel::f64 bb) {
            return ((aa != 0.0) != (bb != 0.0)) ? 1.0 : 0.0;
        }, mr);
    if (d.isScalar()) return Value::logicalScalar(d.toScalar() != 0.0, mr);
    auto r = createLikeUninit(d, ValueType::LOGICAL, mr);
    keel::vmath::nonzero_to_u8(d.doubleData(), r.logicalDataMut(), d.numel());
    return r;
}

} // namespace numkit::builtin
