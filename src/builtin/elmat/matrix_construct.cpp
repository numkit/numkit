// toolboxes/builtin/src/lang/arrays/matrix.cpp

#include <keel/core.h>
#include <keel/tuple.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <keel/string.h>
#include <keel/algo.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/math.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::builtin {

namespace {

template <typename T>
inline keel::MutMatRef<T> mutMatView(T *ptr, keel::usize r, keel::usize c) noexcept
{
    return keel::MutMatRef<T>(keel::MutArrayRef<T>(ptr, r * c), r, c);
}

} // namespace

// ════════════════════════════════════════════════════════════════════════
// Public API
// ════════════════════════════════════════════════════════════════════════

// ── Constructors ──────────────────────────────────────────────────────
Value zeros(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    return createMatrix({rows, cols, pages}, ValueType::DOUBLE, mr);
}

Value ones(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    auto m = createMatrix({rows, cols, pages}, ValueType::DOUBLE, mr);
    keel::f64 *p = m.doubleDataMut();
    for (keel::usize i = 0; i < m.numel(); ++i)
        p[i] = 1.0;
    return m;
}

// ND overloads: caller passes a flat dim list. For nd <= 3 these just
// route to the legacy 2D/3D ctors via createMatrixND; nd > 3 hits the
// Value::matrixND ctor and the SBO Dims storage.
Value zerosND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr)
{
    return createMatrixND(dims, nDims, ValueType::DOUBLE, mr);
}

Value onesND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr)
{
    auto m = createMatrixND(dims, nDims, ValueType::DOUBLE, mr);
    keel::f64 *p = m.doubleDataMut();
    for (keel::usize i = 0; i < m.numel(); ++i)
        p[i] = 1.0;
    return m;
}

Value eye(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    auto m = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < keel::min(rows, cols); ++i)
        m.elem(i, i) = 1.0;
    return m;
}


// NOTE: inv / linsolve migrated to toolboxes/linalg (properties.cpp, solvers.cpp).
//       pageinv migrated to toolboxes/linalg (page_ops.cpp).
//       The internal helpers laSolveWrap / fillIdentity went with them.

// NOTE: SVD (one-sided Jacobi) migrated to toolboxes/linalg/src/decompositions.cpp.
// Block below kept disabled until removal.

// Characteristic polynomial `poly_of_matrix` lives in `modules/linalg` (`numkit::linalg::poly_of_matrix`).

// Below: dead code, kept until cleanup. All migrated to toolboxes/linalg.

// NOTE: pinv / orth / null_basis migrated to toolboxes/linalg/src/
// pseudo_subspace.cpp (group 4 of the toolboxes/linalg extraction).
// Block below kept disabled until cleanup pass.

keel::Tuple<Value, Value> topkrowsImpl(
    const Value &x, keel::usize k, keel::ArrayRef<keel::i32> colsIn,
    keel::ArrayRef<bool> descIn, keel::StringRef comparisonMethod,
    bool wantIndices, keel::Allocator *mr)
{
    if (x.dims().ndim() != 2)
        throw Error("topkrows: input must be a 2D matrix",
                    0, 0, "topkrows", "", "numkit:topkrows:notMatrix");

    const keel::usize m = keel::as<keel::usize>(x.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(x.dims().dim(1));
    const keel::usize kk = keel::min(k, m);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool isAuto = comparisonMethod.empty() || comparisonMethod.equals_ignore_ascii_case("auto");
    const bool isReal = comparisonMethod.equals_ignore_ascii_case("real");
    const bool isAbs  = comparisonMethod.equals_ignore_ascii_case("abs");
    if (!isAuto && !isReal && !isAbs)
        throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                    0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");

    keel::Array<keel::usize> cols(scratch.allocator());
    keel::Array<keel::u8> desc(scratch.allocator());
    bool anyNegCol = false;
    if (colsIn.empty()) {
        cols.reserve(n);
        for (keel::usize j = 0; j < n; ++j) cols.push_back(j);
    } else {
        cols.reserve(colsIn.size());
        for (keel::i32 rawCol : colsIn) {
            if (rawCol == 0)
                throw Error("topkrows: column index out of range",
                            0, 0, "topkrows", "", "numkit:topkrows:badCol");
            const keel::i32 absCol = (rawCol < 0) ? -rawCol : rawCol;
            if (rawCol < 0) anyNegCol = true;
            const keel::usize col0 = keel::as<keel::usize>(absCol) - 1u;
            if (col0 >= n)
                throw Error("topkrows: column index out of range",
                            0, 0, "topkrows", "", "numkit:topkrows:badCol");
            cols.push_back(col0);
        }
    }

    if (descIn.size() == 1u) {
        desc.assign(cols.size(), descIn[0] ? 1u : 0u);
    } else if (descIn.empty()) {
        if (anyNegCol && !colsIn.empty()) {
            desc.reserve(cols.size());
            for (keel::i32 rawCol : colsIn)
                desc.push_back(rawCol < 0 ? 0u : 1u);
        } else {
            desc.assign(cols.size(), 1u); // default descend
        }
    } else if (descIn.size() == cols.size()) {
        desc.reserve(cols.size());
        for (bool d : descIn) desc.push_back(d ? 1u : 0u);
    } else {
        throw Error("topkrows: direction must be a scalar or match the "
                    "length of col",
                    0, 0, "topkrows", "", "numkit:topkrows:dirSize");
    }

    auto out = (n == 0u) ? Value::matrix(kk, 0u, x.type(), mr)
                         : Value::matrixUninit(kk, n, x.type(), mr);

    if (kk == 0u) {
        Value emptyIdx = wantIndices ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr) : Value();
        return keel::make_tuple(keel::move(out), keel::move(emptyIdx));
    }

    auto perm = scratch.alloc_slice<keel::usize>(kk);
    if (n == 0u) {
        for (keel::usize i = 0; i < kk; ++i) perm[i] = i;
    } else if (x.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::topkrows_perm_c32(
            x.complexSingleData(), m, n, kk,
            keel::ArrayRef<keel::usize>(cols.data(), cols.size()),
            keel::ArrayRef<keel::u8>(desc.data(), desc.size()),
            isReal, perm.data(), scratch.allocator());
    } else if (x.isComplex() || isAbs) {
        const bool compareRealFirst = isReal || (isAuto && !x.isComplex());
        const keel::ArrayRef<keel::c64> acv = x.viewComplex(scratch);
        keel::vmath::topkrows_perm_c64(
            acv.data(), m, n, kk,
            keel::ArrayRef<keel::usize>(cols.data(), cols.size()),
            keel::ArrayRef<keel::u8>(desc.data(), desc.size()),
            compareRealFirst, perm.data(), scratch.allocator());
    } else {
        const keel::ArrayRef<keel::f64> av = x.viewDouble(scratch);
        keel::vmath::topkrows_perm_f64(
            av.data(), m, n, kk,
            keel::ArrayRef<keel::usize>(cols.data(), cols.size()),
            keel::ArrayRef<keel::u8>(desc.data(), desc.size()),
            perm.data(), scratch.allocator());
    }

    if (n > 0u) {
        const keel::usize *idxPtr = perm.data();
        switch (x.type()) {
        case ValueType::DOUBLE:         keel::vmath::gather_rows_colmajor(x.doubleData(),        m, n, idxPtr, kk, out.doubleDataMut());        break;
        case ValueType::SINGLE:         keel::vmath::gather_rows_colmajor(x.singleData(),        m, n, idxPtr, kk, out.singleDataMut());        break;
        case ValueType::UINT8:          keel::vmath::gather_rows_colmajor(x.uint8Data(),         m, n, idxPtr, kk, out.uint8DataMut());         break;
        case ValueType::UINT16:         keel::vmath::gather_rows_colmajor(x.uint16Data(),        m, n, idxPtr, kk, out.uint16DataMut());        break;
        case ValueType::UINT32:         keel::vmath::gather_rows_colmajor(x.uint32Data(),        m, n, idxPtr, kk, out.uint32DataMut());        break;
        case ValueType::UINT64:         keel::vmath::gather_rows_colmajor(x.uint64Data(),        m, n, idxPtr, kk, out.uint64DataMut());        break;
        case ValueType::INT8:           keel::vmath::gather_rows_colmajor(x.int8Data(),          m, n, idxPtr, kk, out.int8DataMut());          break;
        case ValueType::INT16:          keel::vmath::gather_rows_colmajor(x.int16Data(),         m, n, idxPtr, kk, out.int16DataMut());         break;
        case ValueType::INT32:          keel::vmath::gather_rows_colmajor(x.int32Data(),         m, n, idxPtr, kk, out.int32DataMut());         break;
        case ValueType::INT64:          keel::vmath::gather_rows_colmajor(x.int64Data(),         m, n, idxPtr, kk, out.int64DataMut());         break;
        case ValueType::LOGICAL:        keel::vmath::gather_rows_colmajor(x.logicalData(),       m, n, idxPtr, kk, out.logicalDataMut());       break;
        case ValueType::COMPLEX:        keel::vmath::gather_rows_colmajor(x.complexData(),       m, n, idxPtr, kk, out.complexDataMut());       break;
        case ValueType::COMPLEX_SINGLE: keel::vmath::gather_rows_colmajor(x.complexSingleData(), m, n, idxPtr, kk, out.complexSingleDataMut()); break;
        case ValueType::CHAR:           keel::vmath::gather_rows_colmajor(x.charData(),          m, n, idxPtr, kk, out.charDataMut());          break;
        default: {
            const keel::ArrayRef<keel::f64> av = x.viewDouble(scratch);
            keel::f64 *dst = out.doubleDataMut();
            for (keel::usize j = 0; j < n; ++j)
                for (keel::usize i = 0; i < kk; ++i)
                    dst[i + j * kk] = av[idxPtr[i] + j * m];
            break;
        }
        }
    }

    Value idxVal;
    if (wantIndices) {
        idxVal = Value::matrixUninit(kk, 1u, ValueType::DOUBLE, mr);
        keel::f64 *id = idxVal.doubleDataMut();
        for (keel::usize i = 0; i < kk; ++i)
            id[i] = keel::as<keel::f64>(perm[i] + 1u);
    }
    return keel::make_tuple(keel::move(out), keel::move(idxVal));
}

keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols,
                                   keel::ArrayRef<bool> desc, keel::Allocator *mr)
{
    return topkrowsImpl(x, k, cols, desc, "auto", true, mr);
}

keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols,
                                   keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod,
                                   keel::Allocator *mr)
{
    return topkrowsImpl(x, k, cols, desc, comparisonMethod, true, mr);
}

Value topkrowsValues(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols,
                     keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod,
                     keel::Allocator *mr)
{
    auto [vals, unusedIdx] = topkrowsImpl(x, k, cols, desc, comparisonMethod, false, mr);
    (void)unusedIdx;
    return keel::move(vals);
}

// ── Toeplitz / Hankel / Vandermonde / Companion ─────────────────────


Value toeplitz(const Value &cV, const Value &rV, keel::Allocator *mr)
{
    const bool single1 = rV.isEmpty();
    const bool anyCplx  = cV.isComplex() || (!single1 && rV.isComplex());
    const bool anySingle =
        (cV.type() == ValueType::SINGLE || cV.type() == ValueType::COMPLEX_SINGLE ||
         (!single1 && (rV.type() == ValueType::SINGLE || rV.type() == ValueType::COMPLEX_SINGLE)));

    const keel::usize m = cV.numel();
    const keel::usize n = single1 ? m : rV.numel();
    if (m == 0 || n == 0)
        throw Error("toeplitz: inputs must be non-empty",
                    0, 0, "toeplitz", "", "numkit:toeplitz:empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyCplx) {
        auto c = cV.viewComplex(scratch);
        keel::ArrayRef<keel::c64> r{};
        if (!single1) r = rV.viewComplex(scratch);
        auto M = Value::matrixUninit(m, n, ValueType::COMPLEX, mr);
        keel::linalg::toeplitz_complex(
            c, r, single1, mutMatView<keel::c64>(M.complexDataMut(), m, n));
        return anySingle ? sys::narrowDoubleToSingle(M, mr) : M;
    }

    const keel::ArrayRef<keel::f64> c = cV.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> r = single1 ? keel::ArrayRef<keel::f64>{} : rV.viewDouble(scratch);
    if (anySingle) {
        auto M = Value::matrixUninit(m, n, ValueType::SINGLE, mr);
        keel::linalg::toeplitz_f64_to_f32(
            c, r, mutMatView<keel::f32>(static_cast<keel::f32 *>(M.rawDataMut()), m, n));
        return M;
    }
    auto M = Value::matrixUninit(m, n, ValueType::DOUBLE, mr);
    keel::linalg::toeplitz(c, r, mutMatView<keel::f64>(M.doubleDataMut(), m, n));
    return M;
}

Value hankel(const Value &cV, const Value &rV, keel::Allocator *mr)
{
    const bool single1 = rV.isEmpty();
    const bool anyCplx  = cV.isComplex() || (!single1 && rV.isComplex());
    const bool anySingle =
        (cV.type() == ValueType::SINGLE || cV.type() == ValueType::COMPLEX_SINGLE ||
         (!single1 && (rV.type() == ValueType::SINGLE || rV.type() == ValueType::COMPLEX_SINGLE)));

    const keel::usize m = cV.numel();
    const keel::usize n = single1 ? m : rV.numel();
    if (m == 0 || n == 0)
        throw Error("hankel: inputs must be non-empty",
                    0, 0, "hankel", "", "numkit:hankel:empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyCplx) {
        auto c = cV.viewComplex(scratch);
        keel::ArrayRef<keel::c64> r = single1 ? keel::ArrayRef<keel::c64>{} : rV.viewComplex(scratch);
        auto M = Value::matrixUninit(m, n, ValueType::COMPLEX, mr);
        keel::linalg::hankel_complex(
            c, r, mutMatView<keel::c64>(M.complexDataMut(), m, n));
        return anySingle ? sys::narrowDoubleToSingle(M, mr) : M;
    }

    const keel::ArrayRef<keel::f64> c = cV.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> r = single1 ? keel::ArrayRef<keel::f64>{} : rV.viewDouble(scratch);
    if (anySingle) {
        auto M = Value::matrixUninit(m, n, ValueType::SINGLE, mr);
        keel::linalg::hankel_f64_to_f32(
            c, r, mutMatView<keel::f32>(static_cast<keel::f32 *>(M.rawDataMut()), m, n));
        return M;
    }
    auto M = Value::matrixUninit(m, n, ValueType::DOUBLE, mr);
    keel::linalg::hankel(c, r, mutMatView<keel::f64>(M.doubleDataMut(), m, n));
    return M;
}

Value vander(const Value &vV, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> v = vV.viewDouble(scratch);
    const keel::usize n = v.size();
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::vandermonde(v, mutMatView<keel::f64>(M.doubleDataMut(), n, n));
    return M;
}

Value compan(const Value &pV, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> p = pV.viewDouble(scratch);
    const keel::usize pn = p.size();
    if (pn < 2)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    const keel::usize n = pn - 1;
    auto M = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    const keel::Error err = keel::linalg::companion(
        p, mutMatView<keel::f64>(M.doubleDataMut(), n, n));
    if (!err.is_ok())
        throw Error("compan: leading coefficient must be non-zero",
                    0, 0, "compan", "", "numkit:compan:zeroLead");
    return M;
}

// ── Pascal / Hilbert / Wilkinson / Hadamard / Rosser ────────────────

Value pascal(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::pascal_symmetric(mutMatView<keel::f64>(M.doubleDataMut(), n, n));
    return M;
}

Value hilb(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::hilbert(mutMatView<keel::f64>(M.doubleDataMut(), n, n));
    return M;
}

Value invhilb(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::inv_hilbert(mutMatView<keel::f64>(M.doubleDataMut(), n, n));
    return M;
}

Value wilkinson(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::wilkinson(mutMatView<keel::f64>(M.doubleDataMut(), n, n));
    return M;
}

Value hadamard(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    const keel::Error err = keel::linalg::hadamard(
        mutMatView<keel::f64>(M.doubleDataMut(), n, n));
    if (!err.is_ok())
        throw Error("hadamard: n, n/12, or n/20 must be a power of 2",
                    0, 0, "hadamard", "", "numkit:hadamard:badN");
    return M;
}

Value rosser(keel::Allocator *mr)
{
    auto M = Value::matrixUninit(8u, 8u, ValueType::DOUBLE, mr);
    keel::linalg::rosser(mutMatView<keel::f64>(M.doubleDataMut(), 8u, 8u));
    return M;
}

Value magic(keel::usize N, keel::Allocator *mr)
{
    if (N == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(N, N, ValueType::DOUBLE, mr);
    keel::linalg::magic_square(mutMatView<keel::f64>(m.doubleDataMut(), N, N), mr);
    return m;
}

// ── Shape queries ────────────────────────────────────────────────────
Value size(const Value &x, keel::Allocator *mr)
{
    const auto &dims = x.dims();
    // Output ndim: at least 2 (reference engine convention — a row vector reports
    // [1, n], not [n]). Otherwise the actual rank, including any extra
    // dims past 3.
    const keel::i32 n = keel::max(2, dims.ndim());
    auto sv = Value::matrix(1, n, ValueType::DOUBLE, mr);
    keel::f64 *out = sv.doubleDataMut();
    for (keel::i32 i = 0; i < n; ++i)
        out[i] = keel::as<keel::f64>(dims.dim(i));
    return sv;
}

Value size(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return Value::scalar(keel::as<keel::f64>(x.dims().dimSize(dim - 1)), mr);
}

keel::Tuple<Value, Value> sizePair(const Value &x, keel::Allocator *mr)
{
    const auto &dims = x.dims();
    return keel::make_tuple(
        Value::scalar(keel::as<keel::f64>(dims.rows()), mr),
        Value::scalar(keel::as<keel::f64>(dims.cols()), mr));
}

Value length(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty() || x.numel() == 0)
        return Value::scalar(0.0, mr);
    const auto &dims = x.dims();
    const keel::f64 len = keel::as<keel::f64>(keel::max({dims.rows(), dims.cols(), dims.pages()}));
    return Value::scalar(len, mr);
}

Value numel(const Value &x, keel::Allocator *mr)
{
    return Value::scalar(keel::as<keel::f64>(x.numel()), mr);
}

Value ndims(const Value &x, keel::Allocator *mr)
{
    return Value::scalar(keel::as<keel::f64>(x.dims().ndims()), mr);
}


} // namespace numkit::builtin
