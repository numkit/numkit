// src/builtin/elmat/matrix_sort.cpp
//
// Thin Value-level adapters for peaks, diag, sort, sortrows, and find,
// delegating matrix gallery/diagonal helpers to keel::linalg and
// B x N x O sorting/indexing/nonzero kernels to keel::vmath.

#include <keel/core.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/utf8.h>
#include <keel/linalg.h>
#include <keel/memory.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/sys/coercions.hpp>
#include <keel/algo.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/format.h>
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

using CharStorage = keel::Conditional<keel::IsSigned<char>, keel::i8, keel::u8>;

inline keel::u32 sortWorkers() noexcept
{
#if defined(NUMKIT_WITH_THREADS)
    return 6u;
#else
    return 1u;
#endif
}

inline keel::vmath::SortNanPlacement toVmathNanPlace(NanPlace nanPlace) noexcept
{
    switch (nanPlace) {
    case NanPlace::First: return keel::vmath::SortNanPlacement::First;
    case NanPlace::Last:  return keel::vmath::SortNanPlacement::Last;
    case NanPlace::Auto:  return keel::vmath::SortNanPlacement::Auto;
    }
    return keel::vmath::SortNanPlacement::Auto;
}

template <typename T>
inline keel::MutMatRef<T> mutMatView(T *ptr, keel::usize r, keel::usize c) noexcept
{
    return keel::MutMatRef<T>(keel::MutArrayRef<T>(ptr, r * c), r, c);
}

template <typename T>
Value diagFromVecTyped(const Value &x, keel::i32 k, ValueType t, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    const keel::usize ak = keel::as<keel::usize>(k < 0 ? -k : k);
    const keel::usize m = n + ak;
    auto r = Value::matrixUninit(m, m, t, mr);
    if (m == 0u) return r;
    const T *src = static_cast<const T *>(x.rawData());
    T *dst = static_cast<T *>(r.rawDataMut());
    keel::linalg::diag_from_vec<T>(
        keel::ArrayRef<T>(src, n), k, mutMatView<T>(dst, m, m));
    return r;
}

template <typename T>
Value diagExtractTyped(const Value &x, keel::i32 k, ValueType t, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    const keel::usize len = keel::linalg::diag_length(R, C, k);
    auto r = Value::matrixUninit(len, 1u, t, mr);
    if (len == 0u) return r;
    const T *src = static_cast<const T *>(x.rawData());
    T *dst = static_cast<T *>(r.rawDataMut());
    keel::linalg::diag_extract<T>(
        keel::MatRef<T>(keel::ArrayRef<T>(src, R * C), R, C),
        k, keel::MutArrayRef<T>(dst, len));
    return r;
}

template <typename T>
Value diagDispatchTyped(const Value &x, keel::i32 k, ValueType t, keel::Allocator *mr)
{
    if (x.dims().isVector())
        return diagFromVecTyped<T>(x, k, t, mr);
    return diagExtractTyped<T>(x, k, t, mr);
}

void validateSortRowsArgs(const Value &x, const keel::i32 *cols, keel::usize nCols)
{
    if (x.dims().is3D() || x.dims().ndim() > 2)
        throw Error("sortrows: input must be 2D",
                    0, 0, "sortrows", "", "numkit:sortrows:bad2D");
    const keel::usize C = x.dims().cols();
    for (keel::usize k = 0; k < nCols; ++k) {
        const keel::i32 rawCol = cols[k];
        const keel::i32 absC = (rawCol < 0) ? -rawCol : rawCol;
        if (rawCol == 0 || keel::as<keel::usize>(absC) > C)
            throw Error("sortrows: column index out of range",
                        0, 0, "sortrows", "", "numkit:sortrows:badCol");
    }
}

keel::Tuple<Value, Value>
sortRowsImpl(const Value &x, const keel::i32 *cols, keel::usize nCols, keel::Allocator *mr)
{
    validateSortRowsArgs(x, cols, nCols);

    if (x.type() == ValueType::COMPLEX_SINGLE) {
        const keel::usize R = x.dims().rows();
        const keel::usize C = x.dims().cols();
        if (R == 0u)
            return keel::make_tuple(x, Value::matrix(0u, 1u, ValueType::DOUBLE, mr));
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto perm = scratch.alloc_slice<keel::usize>(R);
        keel::vmath::sortrows_perm_c32(
            x.complexSingleData(), R, C,
            keel::ArrayRef<keel::i32>(cols, nCols), perm.data());
        auto out = Value::matrixUninit(R, C, ValueType::COMPLEX_SINGLE, mr);
        keel::vmath::gather_rows_colmajor(
            x.complexSingleData(), R, C, perm.data(), R, out.complexSingleDataMut());
        auto idx = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
        keel::vmath::indices_0_to_1_f64(perm.data(), idx.doubleDataMut(), R);
        return keel::make_tuple(keel::move(out), keel::move(idx));
    }
    if (x.type() == ValueType::COMPLEX) {
        const keel::usize R = x.dims().rows();
        const keel::usize C = x.dims().cols();
        if (R == 0)
            return keel::make_tuple(x, Value::matrix(0, 1, ValueType::DOUBLE, mr));
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto perm = scratch.alloc_slice<keel::usize>(R);
        keel::vmath::sortrows_perm_c64(
            x.complexData(), R, C,
            keel::ArrayRef<keel::i32>(cols, nCols), perm.data());
        auto out = Value::matrixUninit(R, C, ValueType::COMPLEX, mr);
        keel::vmath::gather_rows_colmajor(
            x.complexData(), R, C, perm.data(), R, out.complexDataMut());
        auto idx = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
        keel::vmath::indices_0_to_1_f64(perm.data(), idx.doubleDataMut(), R);
        return keel::make_tuple(keel::move(out), keel::move(idx));
    }

    Value m = sys::toDoubleArray(x, mr);
    const keel::usize R = m.dims().rows();
    const keel::usize C = m.dims().cols();
    if (R == 0)
        return keel::make_tuple(keel::move(m), Value::matrix(0, 1, ValueType::DOUBLE, mr));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = scratch.alloc_slice<keel::usize>(R);
    keel::vmath::sortrows_perm_f64(
        m.doubleData(), R, C,
        keel::ArrayRef<keel::i32>(cols, nCols), perm.data(), scratch.allocator());

    auto sorted = Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    keel::vmath::gather_rows_colmajor(m.doubleData(), R, C, perm.data(), R, sorted.doubleDataMut());
    auto idx = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
    keel::vmath::indices_0_to_1_f64(perm.data(), idx.doubleDataMut(), R);
    return keel::make_tuple(keel::move(sorted), keel::move(idx));
}

keel::Tuple<Value, Value>
sortComplex(const Value &x, keel::i32 dim, bool descend, NanPlace nanPlace, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const keel::i32 sortDim1 = (dim >= 1) ? keel::min(dim, 3) : ((R > 1u) ? 1 : (C > 1u) ? 2 : 3);
    const auto ext = (sortDim1 <= x.dims().ndim())
        ? numkit::sys::bnoExtentForDim(x.dims(), sortDim1)
        : numkit::sys::BnoExtent{x.numel(), 1u, 1u};

    auto r = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, x.type(), mr)
                             : Value::matrixUninit(R, C, x.type(), mr);
    auto idx = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                               : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::sort_complex_bno(
            x.complexSingleData(), ext.B, ext.N, ext.O, descend, toVmathNanPlace(nanPlace),
            r.complexSingleDataMut(), idx.doubleDataMut());
    } else {
        keel::vmath::sort_complex_bno(
            x.complexData(), ext.B, ext.N, ext.O, descend, toVmathNanPlace(nanPlace),
            r.complexDataMut(), idx.doubleDataMut());
    }
    return keel::make_tuple(keel::move(r), keel::move(idx));
}

} // namespace

Value peaks(keel::usize n, keel::Allocator *mr)
{
    if (n == 0) return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto Z = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::peaks_surface(mutMatView<keel::f64>(Z.doubleDataMut(), n, n));
    return Z;
}

void peaks(const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize n = 49u;
    if (!nOpt.isUnset()) {
        const keel::f64 dn = nOpt.toScalar();
        if (dn < 0.0 || dn > 1.0e9 || keel::is_nan(dn))
            throw Error("peaks: n must be a non-negative integer",
                        0, 0, "peaks", "", "numkit:peaks:badN");
        n = keel::as<keel::usize>(dn);
    }
    if (outs.size() <= 1u) {
        if (!outs.empty())
            outs[0] = peaks(n, mr);
        return;
    }
    if (n == 0u) {
        Value empty = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < outs.size(); ++i)
            outs[i] = empty;
        return;
    }
    Value v = (n == 1u) ? Value::scalar(0.0, mr) : linspace(-3.0, 3.0, n, mr);
    auto [X, Y] = meshgrid(v, v, mr);
    outs[0] = keel::move(X);
    outs[1] = keel::move(Y);
    if (outs.size() >= 3u)
        outs[2] = peaks(n, mr);
}

Value diag(const Value &x, keel::Allocator *mr)
{
    return diag(x, 0, mr);
}

Value diag(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRING ||
        t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE)
        throw Error("diag: inputs must be numeric, char, or logical",
                    0, 0, "diag", "", "numkit:diag:badType");

    switch (t) {
    case ValueType::DOUBLE:         return diagDispatchTyped<keel::f64>(x, k, t, mr);
    case ValueType::SINGLE:         return diagDispatchTyped<keel::f32>(x, k, t, mr);
    case ValueType::COMPLEX:        return diagDispatchTyped<keel::c64>(x, k, t, mr);
    case ValueType::COMPLEX_SINGLE: return diagDispatchTyped<keel::c32>(x, k, t, mr);
    case ValueType::INT8:    return diagDispatchTyped<keel::i8>(x, k, t, mr);
    case ValueType::INT16:   return diagDispatchTyped<keel::i16>(x, k, t, mr);
    case ValueType::INT32:   return diagDispatchTyped<keel::i32>(x, k, t, mr);
    case ValueType::INT64:   return diagDispatchTyped<keel::i64>(x, k, t, mr);
    case ValueType::UINT8:   return diagDispatchTyped<keel::u8>(x, k, t, mr);
    case ValueType::UINT16:  return diagDispatchTyped<keel::u16>(x, k, t, mr);
    case ValueType::UINT32:  return diagDispatchTyped<keel::u32>(x, k, t, mr);
    case ValueType::UINT64:  return diagDispatchTyped<keel::u64>(x, k, t, mr);
    case ValueType::LOGICAL: return diagDispatchTyped<keel::u8>(x, k, t, mr);
    case ValueType::CHAR:    return diagDispatchTyped<char>(x, k, t, mr);
    default:
        throw Error("diag: inputs must be numeric, char, or logical",
                    0, 0, "diag", "", "numkit:diag:badType");
    }
}

Value diag(const Value &x, const Value &k, keel::Allocator *mr)
{
    keel::i32 kVal = 0;
    if (!k.isUnset()) {
        const keel::i64 kv = argcheck::expectedInteger(
            argcheck::expectedReal(k, 2, "k", "diag"), 2, "k", "diag");
        kVal = keel::as<keel::i32>(kv);
    }
    return numkit::narrowComplex(diag(x, kVal, mr), mr);
}

Value sortValues(const Value &x, keel::i32 dim, bool descend,
                 NanPlace nanPlace, keel::Allocator *mr)
{
    if (x.isScalar())
        return x;
    if (x.isComplex()) {
        auto [sortedC, idxUnused] = sortComplex(x, dim, descend, nanPlace, mr);
        (void)idxUnused;
        return sortedC;
    }

    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const keel::i32 sortDim1 = (dim >= 1) ? keel::min(dim, 3) : ((R > 1u) ? 1 : (C > 1u) ? 2 : 3);
    const auto ext = (sortDim1 <= x.dims().ndim())
        ? numkit::sys::bnoExtentForDim(x.dims(), sortDim1)
        : numkit::sys::BnoExtent{x.numel(), 1u, 1u};

    const ValueType vt = x.type();
    auto r = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, vt, mr)
                             : Value::matrixUninit(R, C, vt, mr);
    if (x.numel() == 0)
        return r;
    if (ext.N <= 1u) {
        keel::mem_copy(r.rawDataMut(), x.rawData(), x.numel() * elementSize(vt));
        return r;
    }

    const auto nanOrd = toVmathNanPlace(nanPlace);
    const keel::u32 workers = sortWorkers();
    switch (vt) {
    case ValueType::DOUBLE:  keel::vmath::sort_values_bno<keel::f64>(x.doubleData(),  ext.B, ext.N, ext.O, descend, nanOrd, r.doubleDataMut(),  workers); return r;
    case ValueType::SINGLE:  keel::vmath::sort_values_bno<keel::f32>(x.singleData(),  ext.B, ext.N, ext.O, descend, nanOrd, r.singleDataMut(),  workers); return r;
    case ValueType::INT8:    keel::vmath::sort_values_bno<keel::i8> (x.int8Data(),    ext.B, ext.N, ext.O, descend, nanOrd, r.int8DataMut(),    workers); return r;
    case ValueType::INT16:   keel::vmath::sort_values_bno<keel::i16>(x.int16Data(),   ext.B, ext.N, ext.O, descend, nanOrd, r.int16DataMut(),   workers); return r;
    case ValueType::INT32:   keel::vmath::sort_values_bno<keel::i32>(x.int32Data(),   ext.B, ext.N, ext.O, descend, nanOrd, r.int32DataMut(),   workers); return r;
    case ValueType::INT64:   keel::vmath::sort_values_bno<keel::i64>(x.int64Data(),   ext.B, ext.N, ext.O, descend, nanOrd, r.int64DataMut(),   workers); return r;
    case ValueType::UINT8:   keel::vmath::sort_values_bno<keel::u8> (x.uint8Data(),   ext.B, ext.N, ext.O, descend, nanOrd, r.uint8DataMut(),   workers); return r;
    case ValueType::UINT16:  keel::vmath::sort_values_bno<keel::u16>(x.uint16Data(),  ext.B, ext.N, ext.O, descend, nanOrd, r.uint16DataMut(),  workers); return r;
    case ValueType::UINT32:  keel::vmath::sort_values_bno<keel::u32>(x.uint32Data(),  ext.B, ext.N, ext.O, descend, nanOrd, r.uint32DataMut(),  workers); return r;
    case ValueType::UINT64:  keel::vmath::sort_values_bno<keel::u64>(x.uint64Data(),  ext.B, ext.N, ext.O, descend, nanOrd, r.uint64DataMut(),  workers); return r;
    case ValueType::LOGICAL: keel::vmath::sort_values_bno<keel::u8> (x.logicalData(), ext.B, ext.N, ext.O, descend, nanOrd, r.logicalDataMut(), workers); return r;
    case ValueType::CHAR:
        keel::vmath::sort_values_bno<CharStorage>(
            reinterpret_cast<const CharStorage *>(x.charData()),
            ext.B, ext.N, ext.O, descend, nanOrd,
            reinterpret_cast<CharStorage *>(r.charDataMut()), workers);
        return r;
    default: {
        auto [s, idxUnused] = sort(x, dim, descend, nanPlace, mr);
        (void)idxUnused;
        return s;
    }
    }
}

keel::Tuple<Value, Value> sort(const Value &x, keel::i32 dim, bool descend,
                               NanPlace nanPlace, keel::Allocator *mr)
{
    if (x.isScalar())
        return keel::make_tuple(x, Value::scalar(1.0, mr));
    if (x.isComplex())
        return sortComplex(x, dim, descend, nanPlace, mr);

    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const keel::i32 sortDim1 = (dim >= 1) ? keel::min(dim, 3) : ((R > 1u) ? 1 : (C > 1u) ? 2 : 3);
    const auto ext = (sortDim1 <= x.dims().ndim())
        ? numkit::sys::bnoExtentForDim(x.dims(), sortDim1)
        : numkit::sys::BnoExtent{x.numel(), 1u, 1u};

    auto r = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                             : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    auto idx = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                               : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    if (x.numel() == 0)
        return keel::make_tuple(keel::move(r), keel::move(idx));

    keel::vmath::sort_with_indices_bno_f64(
        x.doubleData(), ext.B, ext.N, ext.O, descend, toVmathNanPlace(nanPlace),
        r.doubleDataMut(), idx.doubleDataMut(), sortWorkers());
    return keel::make_tuple(keel::move(r), keel::move(idx));
}

keel::Tuple<Value, Value> sortrows(const Value &x, keel::Allocator *mr)
{
    return sortRowsImpl(x, nullptr, 0, mr);
}

keel::Tuple<Value, Value> sortrows(const Value &x, keel::ArrayRef<keel::i32> cols, keel::Allocator *mr)
{
    return sortRowsImpl(x, cols.data(), cols.size(), mr);
}

void sort(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 dim = -1;
    bool descend = false;
    NanPlace nanPlace = NanPlace::Auto;
    auto lower = [](keel::StringRef sv) {
        keel::String s = keel::String::from(sv);
        for (keel::usize idx = 0u; idx < s.size(); ++idx)
            s[idx] = keel::to_ascii_lower(s[idx]);
        return s;
    };
    for (keel::usize i = 0u; i < opts.size(); ++i) {
        if (opts[i].isEmpty()) continue;
        if (opts[i].isText()) {
            const keel::String d = lower(opts[i].toString());
            if (d == "descend") descend = true;
            else if (d == "ascend") descend = false;
            else if (d == "missingplacement" && i + 1u < opts.size()) {
                const keel::String v = lower(opts[i + 1u].toString());
                nanPlace = (v == "first") ? NanPlace::First
                         : (v == "last")  ? NanPlace::Last
                                          : NanPlace::Auto;
                ++i;
            }
        } else {
            dim = argcheck::dimArg(opts[i], "sort");
        }
    }
    const ValueType vt = x.type();
    if (outs.size() <= 1u) {
        if (vt == ValueType::DOUBLE || vt == ValueType::SINGLE ||
            isIntegerType(vt) || vt == ValueType::LOGICAL ||
            vt == ValueType::CHAR || vt == ValueType::COMPLEX || vt == ValueType::COMPLEX_SINGLE) {
            if (!outs.empty())
                outs[0] = sortValues(x, dim, descend, nanPlace, mr);
            return;
        }
    }
    if (isIntegerType(vt) || vt == ValueType::LOGICAL || vt == ValueType::CHAR) {
        Value xd = sys::toDoubleArray(x, mr);
        auto [sortedD, idxD] = sort(xd, dim, descend, nanPlace, mr);
        if (outs.size() > 0u) outs[0] = sys::narrowDoubleToType(sortedD, vt, mr);
        if (outs.size() > 1u) outs[1] = keel::move(idxD);
        return;
    }
    auto [sorted, idx] = sort(x, dim, descend, nanPlace, mr);
    if (outs.size() > 0u) outs[0] = keel::move(sorted);
    if (outs.size() > 1u) outs[1] = keel::move(idx);
}

void sortrows(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> cols(scratch.allocator());

    auto dirDescend = [](keel::StringRef sv) -> bool {
        keel::String s = keel::String::from(sv);
        for (keel::usize idx = 0u; idx < s.size(); ++idx)
            s[idx] = keel::to_ascii_lower(s[idx]);
        if (s == "ascend") return false;
        if (s == "descend") return true;
        throw Error("sortrows: direction must be 'ascend' or 'descend'",
                    0, 0, "sortrows", "", "numkit:sortrows:badDirection");
    };
    auto collectDirs = [&](const Value &v, keel::Array<keel::u8> &out) {
        if (v.type() == ValueType::CELL ||
            (v.type() == ValueType::STRING && v.numel() > 1u)) {
            const auto &vec = v.cellDataVec();
            for (const auto &e : vec)
                out.push_back(dirDescend(e.toString()) ? 1u : 0u);
        } else {
            out.push_back(dirDescend(v.toString()) ? 1u : 0u);
        }
    };
    auto isDirArg = [](const Value &v) {
        return v.isText() || v.isCell();
    };

    if (!opts.empty() && !opts[0].isEmpty()) {
        const auto &c = opts[0];
        if (isDirArg(c)) {
            const keel::usize C = x.dims().cols();
            keel::Array<keel::u8> dirs(scratch.allocator());
            collectDirs(c, dirs);
            if (dirs.size() == 1u) {
                const bool d = dirs[0] != 0u;
                for (keel::usize k = 1u; k <= C; ++k)
                    cols.push_back(d ? -keel::as<keel::i32>(k) : keel::as<keel::i32>(k));
            } else {
                if (dirs.size() != C)
                    throw Error("sortrows: number of directions must match the "
                                "number of columns",
                                0, 0, "sortrows", "", "numkit:sortrows:dirCount");
                for (keel::usize k = 0u; k < C; ++k)
                    cols.push_back(dirs[k] ? -keel::as<keel::i32>(k + 1u)
                                           : keel::as<keel::i32>(k + 1u));
            }
        } else {
            const keel::ArrayRef<keel::f64> cv = c.viewDouble(scratch);
            cols.reserve(cv.size());
            for (keel::usize i = 0u; i < cv.size(); ++i) {
                const keel::f64 v = cv[i];
                if (v != keel::floor(v))
                    throw Error("sortrows: column index must be an integer",
                                0, 0, "sortrows", "", "numkit:sortrows:badCol");
                cols.push_back(keel::as<keel::i32>(v));
            }
            if (opts.size() >= 2u && !opts[1].isEmpty()) {
                if (!isDirArg(opts[1]))
                    throw Error("sortrows: direction must be 'ascend' or 'descend'",
                                0, 0, "sortrows", "", "numkit:sortrows:badDirection");
                keel::Array<keel::u8> dirs(scratch.allocator());
                collectDirs(opts[1], dirs);
                if (dirs.size() == 1u) {
                    const bool d = dirs[0] != 0u;
                    for (auto &cc : cols) {
                        const keel::i32 a = (cc < 0) ? -cc : cc;
                        cc = d ? -a : a;
                    }
                } else {
                    if (dirs.size() != cols.size())
                        throw Error("sortrows: number of directions must match "
                                    "the number of sort columns",
                                    0, 0, "sortrows", "", "numkit:sortrows:dirCount");
                    for (keel::usize i = 0u; i < cols.size(); ++i) {
                        const keel::i32 a = (cols[i] < 0) ? -cols[i] : cols[i];
                        cols[i] = dirs[i] ? -a : a;
                    }
                }
            }
        }
    }
    auto [sorted, idx] = sortrows(x, keel::ArrayRef<keel::i32>(cols.data(), cols.size()), mr);
    if (outs.size() > 0u) outs[0] = keel::move(sorted);
    if (outs.size() > 1u) outs[1] = keel::move(idx);
}

Value find(const Value &x, keel::Allocator *mr)
{
    if (!x.isLogical() && x.type() != ValueType::DOUBLE)
        return find(x, 0u, false, mr);

    const keel::usize n = x.numel();
    const keel::usize cnt = x.isLogical()
        ? keel::vmath::count_nonzero<keel::u8>(x.logicalData(), n)
        : keel::vmath::count_nonzero<keel::f64>(x.doubleData(), n);
    const bool rowResult = !x.dims().is3D() && x.dims().rows() == 1;
    auto r = rowResult ? Value::matrixUninit(1u, cnt, ValueType::DOUBLE, mr)
                       : Value::matrixUninit(cnt, 1u, ValueType::DOUBLE, mr);
    if (cnt > 0u) {
        if (x.isLogical())
            keel::vmath::write_nonzero_1based_u8(x.logicalData(), n, r.doubleDataMut());
        else
            keel::vmath::write_nonzero_1based_f64(x.doubleData(), n, r.doubleDataMut());
    }
    return r;
}

Value find(const Value &x, keel::usize k, bool fromLast, keel::Allocator *mr)
{
    if (k == 0u && (x.isLogical() || x.type() == ValueType::DOUBLE))
        return find(x, mr);
    Value out;
    find(x, k, fromLast, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void find(const Value &x, keel::usize k, bool fromLast, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;

    if (outs.size() == 1u && k == 0u && (x.isLogical() || x.type() == ValueType::DOUBLE)) {
        outs[0] = find(x, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> lin(scratch.allocator());
    detail::forEachNonzero(x, [&](keel::usize i) { lin.push_back(i); });

    keel::usize start = 0u;
    keel::usize count = lin.size();
    if (k > 0u && k < lin.size()) {
        count = k;
        start = fromLast ? (lin.size() - k) : 0u;
    }

    const keel::usize R = x.dims().rows() == 0u ? 1u : x.dims().rows();
    const bool rowResult = !x.dims().is3D() && x.dims().rows() == 1u;
    auto mk = [&](ValueType t) {
        return rowResult ? Value::matrix(1u, count, t, mr)
                         : Value::matrix(count, 1u, t, mr);
    };

    if (outs.size() == 1u) {
        Value r = mk(ValueType::DOUBLE);
        keel::f64 *rd = r.doubleDataMut();
        for (keel::usize t = 0u; t < count; ++t)
            rd[t] = keel::as<keel::f64>(lin[start + t] + 1u);
        outs[0] = keel::move(r);
        return;
    }

    Value rowV = mk(ValueType::DOUBLE);
    Value colV = mk(ValueType::DOUBLE);
    keel::f64 *rd = rowV.doubleDataMut();
    keel::f64 *cd = colV.doubleDataMut();
    for (keel::usize t = 0u; t < count; ++t) {
        const keel::usize i = lin[start + t];
        rd[t] = keel::as<keel::f64>(i % R + 1u);
        cd[t] = keel::as<keel::f64>(i / R + 1u);
    }
    outs[0] = keel::move(rowV);
    outs[1] = keel::move(colV);

    if (outs.size() >= 3u) {
        if (x.type() == ValueType::COMPLEX) {
            Value valV = mk(ValueType::COMPLEX);
            const keel::c64 *src = x.complexData();
            keel::c64 *vd = valV.complexDataMut();
            for (keel::usize t = 0u; t < count; ++t) vd[t] = src[lin[start + t]];
            outs[2] = keel::move(valV);
        } else if (x.type() == ValueType::COMPLEX_SINGLE) {
            Value valV = mk(ValueType::COMPLEX_SINGLE);
            const keel::c32 *src = x.complexSingleData();
            keel::c32 *vd = valV.complexSingleDataMut();
            for (keel::usize t = 0u; t < count; ++t) vd[t] = src[lin[start + t]];
            outs[2] = keel::move(valV);
        } else {
            Value valV = mk(ValueType::DOUBLE);
            keel::f64 *vd = valV.doubleDataMut();
            const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
            for (keel::usize t = 0u; t < count; ++t) vd[t] = xv[lin[start + t]];
            outs[2] = keel::move(valV);
        }
    }
}

void find(const Value &x, const Value &k, const Value &dir, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const bool haveK = !k.isUnset() && !k.isEmpty();
    keel::usize kReq = 0u;
    if (haveK) {
        if (k.numel() != 1u)
            throw Error("find: Second argument must be a positive scalar integer.",
                        0, 0, "find", "", "numkit:find:badK");
        const keel::f64 kd = k.toScalar();
        if (!keel::is_finite(kd) || kd < 1.0 || kd != keel::floor(kd))
            throw Error("find: Second argument must be a positive scalar integer.",
                        0, 0, "find", "", "numkit:find:badK");
        kReq = keel::as<keel::usize>(kd);
    }
    bool fromLast = false;
    if (!dir.isUnset() && !dir.isEmpty()) {
        if (!dir.isText())
            throw Error("find: third argument must be 'first' or 'last'",
                        0, 0, "find", "", "numkit:find:badDir");
        keel::String d = dir.toString();
        for (char &ch : d)
            if (ch >= 'A' && ch <= 'Z') ch = keel::as<char>(ch + 32);
        if (d == "last") fromLast = true;
        else if (d == "first") fromLast = false;
        else
            throw Error("find: third argument must be 'first' or 'last'",
                        0, 0, "find", "", "numkit:find:badDir");
    }
    const keel::usize kArg = haveK ? kReq : 0u;
    if (outs.size() <= 1u) {
        outs[0] = find(x, kArg, fromLast, mr);
        return;
    }
    const keel::usize nOut = keel::min<keel::usize>(outs.size(), 3u);
    find(x, kArg, fromLast, keel::MutArrayRef<Value>(outs.data(), nOut), mr);
}

} // namespace numkit::builtin
