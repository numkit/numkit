// toolboxes/builtin/src/lang/arrays/matrix.cpp

#include <keel/core.h>
#include <keel/tuple.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/linalg.h>
#include <keel/linalg/blas3.h>
#include <keel/math.h>
#include <keel/radix_sort.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <keel/atomic.h>
#include <keel/bits.h>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/sys/reductions.hpp>
#include <numkit/sys/coercions.hpp>
#include <numkit/builtin/ops.hpp>  // transposeNC()

namespace numkit::builtin {

namespace {

template <typename T>
Value pageTransposeT(const Value &x, ValueType ty, bool conjugate, keel::Allocator *mr)
{
    const auto &d = x.dims();
    const keel::usize M = d.rows(), N = d.cols();
    const keel::usize P = d.is3D() ? d.pages() : 1u;

    auto out = (P == 1u)
        ? Value::matrixUninit(N, M, ty, mr)
        : Value::matrix3dUninit(N, M, P, ty, mr);
    if (M == 0u || N == 0u || P == 0u)
        return out;

    if constexpr (keel::IsSame<T, keel::c64>) {
        keel::linalg::blas::transpose_pages_complex_3d<keel::c64>(
            x.complexData(), out.complexDataMut(), M, N, P, conjugate);
    } else if constexpr (keel::IsSame<T, keel::c32>) {
        keel::linalg::blas::transpose_pages_complex_3d<keel::c32>(
            x.complexSingleData(), out.complexSingleDataMut(), M, N, P, conjugate);
    } else {
        (void)conjugate;
        keel::linalg::blas::transpose_pages_bytes_3d(
            x.rawData(), out.rawDataMut(), M, N, P, sizeof(T));
    }
    return out;
}

Value pageTransposeAny(const Value &x, bool conjugate, keel::Allocator *mr)
{
    switch (x.type()) {
    case ValueType::DOUBLE:         return pageTransposeT<keel::f64>(x, ValueType::DOUBLE, conjugate, mr);
    case ValueType::SINGLE:         return pageTransposeT<keel::f32>(x, ValueType::SINGLE, conjugate, mr);
    case ValueType::COMPLEX:        return pageTransposeT<keel::c64>(x, ValueType::COMPLEX, conjugate, mr);
    case ValueType::COMPLEX_SINGLE: return pageTransposeT<keel::c32>(x, ValueType::COMPLEX_SINGLE, conjugate, mr);
    case ValueType::INT8:           return pageTransposeT<keel::i8>(x, ValueType::INT8, conjugate, mr);
    case ValueType::INT16:          return pageTransposeT<keel::i16>(x, ValueType::INT16, conjugate, mr);
    case ValueType::INT32:          return pageTransposeT<keel::i32>(x, ValueType::INT32, conjugate, mr);
    case ValueType::INT64:          return pageTransposeT<keel::i64>(x, ValueType::INT64, conjugate, mr);
    case ValueType::UINT8:          return pageTransposeT<keel::u8>(x, ValueType::UINT8, conjugate, mr);
    case ValueType::UINT16:         return pageTransposeT<keel::u16>(x, ValueType::UINT16, conjugate, mr);
    case ValueType::UINT32:         return pageTransposeT<keel::u32>(x, ValueType::UINT32, conjugate, mr);
    case ValueType::UINT64:         return pageTransposeT<keel::u64>(x, ValueType::UINT64, conjugate, mr);
    case ValueType::LOGICAL:        return pageTransposeT<keel::u8>(x, ValueType::LOGICAL, conjugate, mr);
    default:
        throw Error("pagetranspose: unsupported input type",
                    0, 0, "pagetranspose", "", "numkit:pagetranspose:badType");
    }
}

template <typename T>
inline keel::linalg::MatrixTranspose toPageBlasTrans(TranspOp tr) noexcept
{
    if (tr == TranspOp::None) return keel::linalg::MatrixTranspose::NoTrans;
    if constexpr (keel::IsSame<T, keel::c64> || keel::IsSame<T, keel::c32>) {
        return (tr == TranspOp::CTranspose) ? keel::linalg::MatrixTranspose::ConjTrans
                                            : keel::linalg::MatrixTranspose::Trans;
    } else {
        return keel::linalg::MatrixTranspose::Trans;
    }
}

template <typename T> constexpr ValueType pagemtimesElemMType();
template <> constexpr ValueType pagemtimesElemMType<keel::f64>() { return ValueType::DOUBLE;         }
template <> constexpr ValueType pagemtimesElemMType<keel::f32>() { return ValueType::SINGLE;         }
template <> constexpr ValueType pagemtimesElemMType<keel::c64>() { return ValueType::COMPLEX;        }
template <> constexpr ValueType pagemtimesElemMType<keel::c32>() { return ValueType::COMPLEX_SINGLE; }

template <typename T>
Value pagemtimesImpl(const Value &x, TranspOp tx, const Value &y, TranspOp ty, keel::Allocator *mr)
{
    const auto &xd = x.dims();
    const auto &yd = y.dims();
    const keel::i32 xnd = xd.ndim();
    const keel::i32 ynd = yd.ndim();
    if (xnd < 2 || ynd < 2)
        throw Error("pagemtimes: each input must have at least 2 dimensions",
                    0, 0, "pagemtimes", "", "numkit:pagemtimes:rank");

    const keel::usize xRowDim = xd.dim(0), xColDim = xd.dim(1);
    const keel::usize yRowDim = yd.dim(0), yColDim = yd.dim(1);

    const keel::usize M  = (tx == TranspOp::None) ? xRowDim : xColDim;
    const keel::usize Kx = (tx == TranspOp::None) ? xColDim : xRowDim;
    const keel::usize Ky = (ty == TranspOp::None) ? yRowDim : yColDim;
    const keel::usize N  = (ty == TranspOp::None) ? yColDim : yRowDim;
    if (Kx != Ky)
        throw Error("pagemtimes: inner matrix dimensions must agree",
                    0, 0, "pagemtimes", "", "numkit:pagemtimes:innerdim");
    const keel::usize K = Kx;

    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    const keel::i32 xb = keel::max(0, xnd - 2);
    const keel::i32 yb = keel::max(0, ynd - 2);
    const keel::i32 outBatchNd = keel::max(xb, yb);
    keel::usize xBatch[kMaxNd], yBatch[kMaxNd], outBatch[kMaxNd];
    for (keel::i32 i = 0; i < outBatchNd; ++i) {
        xBatch[i] = (i < xb) ? xd.dim(2 + i) : 1u;
        yBatch[i] = (i < yb) ? yd.dim(2 + i) : 1u;
        if (xBatch[i] != yBatch[i] && xBatch[i] != 1u && yBatch[i] != 1u)
            throw Error("pagemtimes: batch dimensions must broadcast "
                        "(each axis must match or be 1)",
                        0, 0, "pagemtimes", "", "numkit:pagemtimes:dimagree");
        outBatch[i] = keel::max(xBatch[i], yBatch[i]);
    }

    keel::usize batchN = 1u;
    for (keel::i32 i = 0; i < outBatchNd; ++i) batchN *= outBatch[i];

    const keel::i32 outNd = 2 + outBatchNd;
    keel::usize outDimArr[kMaxNd];
    outDimArr[0] = M;
    outDimArr[1] = N;
    for (keel::i32 i = 0; i < outBatchNd; ++i) outDimArr[2 + i] = outBatch[i];
    const Dims outDimsObj(outDimArr, outNd);
    if (M == 0u || N == 0u || K == 0u || batchN == 0u)
        return createForDims(outDimsObj, pagemtimesElemMType<T>(), mr);

    auto z = numkit::createForDimsUninit(outDimsObj, pagemtimesElemMType<T>(), mr);
    T *zData = static_cast<T *>(z.rawDataMut());

    keel::ArenaTemp viewScratch = keel::get_scratch(mr);
    auto getTypedPtr = [&](const Value &v) -> const T * {
        if constexpr (keel::IsSame<T, keel::c64>) return v.viewComplex(viewScratch).data();
        else if constexpr (keel::IsSame<T, keel::c32>) return v.viewComplexSingle(viewScratch).data();
        else if constexpr (keel::IsSame<T, keel::f32>) return v.viewSingle(viewScratch).data();
        else return v.viewDouble(viewScratch).data();
    };
    const T *xp = getTypedPtr(x);
    const T *yp = getTypedPtr(y);
    const keel::usize lda = keel::max<keel::usize>(xRowDim, 1u);
    const keel::usize ldb = keel::max<keel::usize>(yRowDim, 1u);
    const keel::usize nb = keel::as<keel::usize>(outBatchNd);
    keel::linalg::blas::gemm_batched_nd<T>(
        toPageBlasTrans<T>(tx), toPageBlasTrans<T>(ty),
        M, N, K,
        xp, lda, keel::ArrayRef<keel::usize>(xBatch, nb),
        yp, ldb, keel::ArrayRef<keel::usize>(yBatch, nb),
        zData, M, keel::ArrayRef<keel::usize>(outBatch, nb));
    return z;
}

} // namespace


// ── Shape transformations ────────────────────────────────────────────
namespace {
// reshape's compute-side contract — the one violation a keel::usize-taking
// C++ caller can still make: the element count must not change. First
// line of every reshape entry (bugs/closed/lang/
// reshape-size-arg-validation.md). `dimsDesc` names the requested shape
// ("5x5") so the message carries both element counts.
void validateReshapeArgs(const Value &x, keel::ArrayRef<keel::usize> dims)
{
    keel::usize newNumel = 1;
    keel::String dimsDesc;
    for (keel::usize i = 0; i < dims.size(); ++i) {
        newNumel *= dims[i];
        if (i) dimsDesc.push_back('x');
        keel::format_into(dimsDesc, "{}", dims[i]);
    }
    if (newNumel != x.numel())
        throw Error(keel::format("reshape: cannot reshape {} elements into {} ({} elements): the "
                                 "element count must not change — use [] to infer "
                                 "one dimension.",
                                 x.numel(), dimsDesc, newNumel),
                    0, 0, "reshape", "", "numkit:reshape:elementCountMismatch");
}
} // namespace

Value reshape(const Value &x, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    const keel::usize shape[3] = {rows, cols, pages};
    validateReshapeArgs(x, keel::ArrayRef<keel::usize>(shape, pages > 0 ? 3 : 2));

    DimsArg d{rows, cols, pages};

    // OBJECT arrays store per-element state, column-major — reshape just
    // changes the shape (element order preserved), like CELL.
    if (x.isObject()) {
        Dims nd = (d.pages > 0) ? Dims(d.rows, d.cols, d.pages) : Dims(d.rows, d.cols);
        return x.objectReshape(nd, mr);
    }

    // CELL and STRING store element-wise, not in the raw buffer — memcpy
    // wouldn't copy Value members.
    if (x.type() == ValueType::CELL || x.type() == ValueType::STRING) {
        const bool is3D = d.pages > 0;
        Value r = (x.type() == ValueType::CELL)
            ? (is3D ? Value::cell3D(d.rows, d.cols, d.pages)
                    : Value::cell(d.rows, d.cols))
            : (is3D ? Value::stringArray3D(d.rows, d.cols, d.pages)
                    : Value::stringArray(d.rows, d.cols));
        auto &src = x.cellDataVec();
        auto &dst = r.cellDataVec();
        for (keel::usize i = 0; i < src.size() && i < dst.size(); ++i)
            dst[i] = src[i];
        return r;
    }

    Dims newDims = (d.pages > 0) ? Dims(d.rows, d.cols, d.pages) : Dims(d.rows, d.cols);
    return x.reshapeDims(newDims, mr);
}

// ND reshape. Same elem-count check, then route to matrixND for nd > 3.
// CELL/STRING ND not supported yet (matches the 2D/3D behaviour: only
// CELL/STRING currently handles 2D and 3D shapes via cell3D/stringArray3D).
Value reshapeND(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr)
{
    const keel::usize nDims = dims.size();
    validateReshapeArgs(x, dims);
    return x.reshapeDims(Dims(dims.data(), keel::as<keel::i32>(nDims)), mr);
}

Value reshape(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr)
{
    return reshapeND(x, dims, mr);
}

namespace {

keel::Array<keel::usize> parseReshapeDims(const Value &x, keel::ArrayRef<Value> sizeArgs,
                                          keel::ArenaTemp &scratch)
{
    keel::Array<keel::usize> dims(scratch.allocator());
    if (sizeArgs.size() == 1u && !sizeArgs[0].isScalar() && !sizeArgs[0].isEmpty()) {
        argcheck::reshapeSizeReal(sizeArgs[0], "reshape");
        const keel::ArrayRef<keel::f64> sv = sizeArgs[0].viewDouble(scratch);
        dims.reserve(sv.size());
        for (keel::usize i = 0u; i < sv.size(); ++i)
            dims.push_back(argcheck::reshapeSize(sv[i], "reshape"));
    } else {
        const keel::usize dimCount = sizeArgs.size();
        dims.assign(dimCount, 1u);
        keel::i32 inferPos = -1;
        keel::usize knownProd = 1u;
        for (keel::usize i = 0u; i < dimCount; ++i) {
            if (sizeArgs[i].isEmpty()) {
                if (inferPos >= 0)
                    throw Error("reshape: only one size dimension may be "
                                "inferred with []; found a second one.",
                                0, 0, "reshape", "", "numkit:reshape:multipleInferred");
                inferPos = keel::as<keel::i32>(i);
            } else {
                dims[i] = argcheck::reshapeSize(
                    argcheck::reshapeSizeArg(sizeArgs[i], "reshape"), "reshape");
                knownProd *= dims[i];
            }
        }
        if (inferPos >= 0) {
            if (knownProd == 0u || x.numel() % knownProd != 0u)
                throw Error(keel::format("reshape: product of known dimensions ({}) "
                                         "does not divide the total number of elements ({}).",
                                         knownProd, x.numel()),
                            0, 0, "reshape", "", "numkit:reshape:notDivisible");
            dims[inferPos] = x.numel() / knownProd;
        }
    }
    stripTrailingOnes(dims);
    return dims;
}

} // namespace

Value reshape(const Value &x, const Value &dim1, keel::ArrayRef<Value> moreDims, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> sizeArgs(scratch.allocator());
    sizeArgs.reserve(1u + moreDims.size());
    sizeArgs.push_back(dim1);
    for (const auto &d : moreDims)
        sizeArgs.push_back(d);
    keel::Array<keel::usize> dims = parseReshapeDims(x, sizeArgs.as_ref(), scratch);
    return reshape(x, keel::ArrayRef<keel::usize>(dims.data(), dims.size()), mr);
}

// ── pagetranspose / pagectranspose ───────────────────────────────────

Value pagetranspose(const Value &x, keel::Allocator *mr)
{
    return pageTransposeAny(x, /*conjugate=*/false, mr);
}

Value pagectranspose(const Value &x, keel::Allocator *mr)
{
    return pageTransposeAny(x, /*conjugate=*/true, mr);
}

// ── sphere / cylinder / ellipsoid ───────────────────────────────────
Surface3 sphere(keel::usize n, keel::Allocator *mr)
{
    const keel::usize m = n + 1;
    auto X = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    auto Y = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    auto Z = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    keel::linalg::sphere_grid(
        n,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(X.doubleDataMut(), m * m), m, m),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Y.doubleDataMut(), m * m), m, m),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Z.doubleDataMut(), m * m), m, m));
    return { keel::move(X), keel::move(Y), keel::move(Z) };
}

Surface3 cylinder(const Value &R, keel::usize n, keel::Allocator *mr)
{
    const keel::usize rows = R.numel();
    if (rows == 0) {
        auto Z = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        return { Z, Z, Z };
    }

    const keel::usize cols = n + 1;
    auto X = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
    auto Y = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
    auto Z = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> rv = R.viewDouble(scratch);
    keel::linalg::cylinder_grid(
        rv, n,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(X.doubleDataMut(), rows * cols), rows, cols),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Y.doubleDataMut(), rows * cols), rows, cols),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Z.doubleDataMut(), rows * cols), rows, cols));
    return { keel::move(X), keel::move(Y), keel::move(Z) };
}

Surface3 ellipsoid(keel::f64 xc, keel::f64 yc, keel::f64 zc, keel::f64 xr, keel::f64 yr, keel::f64 zr, keel::usize n, keel::Allocator *mr)
{
    const keel::usize m = n + 1;
    auto X = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    auto Y = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    auto Z = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    keel::linalg::ellipsoid_grid(
        xc, yc, zc, xr, yr, zr, n,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(X.doubleDataMut(), m * m), m, m),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Y.doubleDataMut(), m * m), m, m),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Z.doubleDataMut(), m * m), m, m));
    return { keel::move(X), keel::move(Y), keel::move(Z) };
}

void sphere(const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize n = 20u;
    if (!nOpt.isUnset())
        n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(nOpt, 1, "n", "sphere"), 1, "n", "sphere"));
    auto s = sphere(n, mr);
    if (outs.size() > 0u) outs[0] = keel::move(s.X);
    if (outs.size() > 1u) outs[1] = keel::move(s.Y);
    if (outs.size() > 2u) outs[2] = keel::move(s.Z);
}

void cylinder(const Value &rOrN, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize n = 20u;
    Value R;
    if (rOrN.isUnset()) {
        R = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        R.doubleDataMut()[0] = 1.0;
        R.doubleDataMut()[1] = 1.0;
    } else if (rOrN.isScalar() && nOpt.isUnset()) {
        n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(rOrN, 1, "n", "cylinder"), 1, "n", "cylinder"));
        R = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        R.doubleDataMut()[0] = 1.0;
        R.doubleDataMut()[1] = 1.0;
    } else {
        R = rOrN;
        if (!nOpt.isUnset())
            n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
                argcheck::expectedReal(nOpt, 2, "n", "cylinder"), 2, "n", "cylinder"));
    }
    auto s = cylinder(R, n, mr);
    if (outs.size() > 0u) outs[0] = keel::move(s.X);
    if (outs.size() > 1u) outs[1] = keel::move(s.Y);
    if (outs.size() > 2u) outs[2] = keel::move(s.Z);
}

void ellipsoid(const Value &xc, const Value &yc, const Value &zc,
               const Value &xr, const Value &yr, const Value &zr,
               const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize n = 20u;
    if (!nOpt.isUnset())
        n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(nOpt, 7, "n", "ellipsoid"), 7, "n", "ellipsoid"));
    auto s = ellipsoid(xc.toScalar(), yc.toScalar(), zc.toScalar(),
                       xr.toScalar(), yr.toScalar(), zr.toScalar(), n, mr);
    if (outs.size() > 0u) outs[0] = keel::move(s.X);
    if (outs.size() > 1u) outs[1] = keel::move(s.Y);
    if (outs.size() > 2u) outs[2] = keel::move(s.Z);
}

// ── peaks ────────────────────────────────────────────────────────────
// ── pagemtimes: page-wise matrix multiply ──────────────────────────────
//
// reference engine R2020b+ batched matmul. Treats axes 1-2 of each operand as the
// matrix (M×K, K×N) and axes ≥3 as a batch index. Output batch shape is
// the NumPy broadcast of the two batch shapes. Supports DOUBLE and
// SINGLE (mixed → SINGLE, matching reference engine's promotion rule).
//
//   Z = pagemtimes(X, Y)                     // tx = ty = None
//   Z = pagemtimes(X, "transpose", Y, "none")
//
// 'transpose' / 'ctranspose' transpose each X (or Y) page before
// multiply. For real input the two flags are identical (no imaginary
// component to conjugate). 2D × 2D collapses to ordinary matmul. One
// operand may be 2D (broadcast across the other's batch dims).


Value pagemtimes(const Value &x, const Value &y, keel::Allocator *mr)
{
    return pagemtimes(x, TranspOp::None, y, TranspOp::None, mr);
}

Value pagemtimes(const Value &x, TranspOp tx, const Value &y, TranspOp ty, keel::Allocator *mr)
{
    // reference engine type promotion: COMPLEX wins over real; SINGLE wins over
    // DOUBLE. Integer/logical/char inputs are rejected — pagemtimes
    // requires floating or complex inputs.
    if (!isFloatType(x.type()) || !isFloatType(y.type()))
        throw Error("pagemtimes: inputs must be 'single', 'double', or complex",
                     0, 0, "pagemtimes", "", "numkit:pagemtimes:type");
    if (x.isComplex() || y.isComplex()) {
        const bool outSingle = (x.type() == ValueType::COMPLEX_SINGLE || x.type() == ValueType::SINGLE ||
                                y.type() == ValueType::COMPLEX_SINGLE || y.type() == ValueType::SINGLE);
        return outSingle ? pagemtimesImpl<keel::c32>(x, tx, y, ty, mr)
                         : pagemtimesImpl<keel::c64>(x, tx, y, ty, mr);
    }
    if (x.type() == ValueType::SINGLE || y.type() == ValueType::SINGLE)
        return pagemtimesImpl<keel::f32>(x, tx, y, ty, mr);
    return pagemtimesImpl<keel::f64>(x, tx, y, ty, mr);
}

Value pagemtimes(const Value &x, const Value &a1, const Value &a2, const Value &a3, keel::Allocator *mr)
{
    if (a2.isUnset() && a3.isUnset())
        return pagemtimes(x, a1, mr);
    if (!a2.isUnset() && !a3.isUnset()) {
        auto parseFlag = [](const Value &v) -> TranspOp {
            if (!v.isText())
                throw Error("pagemtimes: transpose flag must be a string",
                            0, 0, "pagemtimes", "", "numkit:pagemtimes:flagType");
            const keel::String s = v.toString();
            if (s == "none")       return TranspOp::None;
            if (s == "transpose")  return TranspOp::Transpose;
            if (s == "ctranspose") return TranspOp::CTranspose;
            throw Error(keel::format("pagemtimes: invalid transpose flag '{}' "
                                     "(expected 'none', 'transpose', or 'ctranspose')", s),
                        0, 0, "pagemtimes", "", "numkit:pagemtimes:invalidFlag");
        };
        return pagemtimes(x, parseFlag(a1), a2, parseFlag(a3), mr);
    }
    throw Error("pagemtimes: expected 2 or 4 arguments",
                0, 0, "pagemtimes", "", "numkit:pagemtimes:nargin");
}


} // namespace numkit::builtin
