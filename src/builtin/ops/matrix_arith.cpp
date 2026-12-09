#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/builtin/ops.hpp>
#include <numkit/sys/coercions.hpp>
#include <keel/ref.h>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {


namespace {
inline Value narrowIfReal(const Value &val, keel::Allocator *mr)
{
    if (val.type() == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *cd = val.complexSingleData();
        const keel::usize num = val.numel();
        for (keel::usize i = 0u; i < num; ++i) {
            if (keel::abs(cd[i].imag()) > 1e-6f * (1.0f + keel::abs(cd[i].real())))
                return val;
        }
        if (num == 0u)
            return Value::like(val, ValueType::SINGLE, mr);
        Value out = Value::likeUninit(val, ValueType::SINGLE, mr);
        keel::vmath::real<keel::c32>(cd, out.singleDataMut(), num);
        return out;
    }
    if (val.type() != ValueType::COMPLEX) return val;
    const keel::c64 *cd = val.complexData();
    const keel::usize num = val.numel();
    for (keel::usize i = 0; i < num; ++i) {
        if (keel::abs(cd[i].imag()) > 1e-14 * (1.0 + keel::abs(cd[i].real())))
            return val;
    }
    if (val.isScalar())
        return Value::scalar(num > 0 ? cd[0].real() : 0.0, mr);
    if (num == 0)
        return Value::like(val, ValueType::DOUBLE, mr);
    Value out = Value::likeUninit(val, ValueType::DOUBLE, mr);
    keel::vmath::real(cd, out.doubleDataMut(), num);
    return out;
}

template <typename T>
Value squareSolve(const T *A_ptr, const T *B_ptr, keel::usize n, keel::usize k,
                  ValueType outType, keel::Allocator *mr, keel::ArenaTemp &arena)
{
    Value X = (outType == ValueType::COMPLEX)
        ? Value::complexMatrixUninit(n, k, mr)
        : Value::matrixUninit(n, k, ValueType::DOUBLE, mr);
    T *X_ptr = X.dataMut<T>();
    if (n == 0 || k == 0)
        return X;

    auto A_work = arena.alloc_slice<T>(n * n);
    keel::copy_n(A_ptr, n * n, A_work.data());
    keel::copy_n(B_ptr, n * k, X_ptr);
    auto piv = arena.alloc_slice<keel::i32>(n);

    const bool nonsingular = keel::linalg::lapack::lu_factor_general<T>(
        n, n, A_work.data(), n, piv.data());

    keel::linalg::lapack::row_permute<T>(k, X_ptr, n, 0, n, piv.data(), 1);
    keel::linalg::blas::trsm<T>(keel::linalg::MatrixSide::Left, keel::linalg::MatrixUplo::Lower,
                                keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixDiag::Unit,
                                n, k, T(1), A_work.data(), n, X_ptr, n);

    if (nonsingular) {
        keel::linalg::blas::trsm<T>(keel::linalg::MatrixSide::Left, keel::linalg::MatrixUplo::Upper,
                                    keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixDiag::NonUnit,
                                    n, k, T(1), A_work.data(), n, X_ptr, n);
        return X;
    }

    // Reference engine behavior for an exactly singular square solve A \ B:
    // partial-pivoting LU continues past zero pivots (leaving U(j,j) == 0)
    // and backward substitution divides by U(j,j) under IEEE-754 arithmetic,
    // yielding an Inf/NaN-filled solution instead of throwing.
    const T *U = A_work.data();
    for (keel::usize r = 0; r < k; ++r) {
        T *x_col = X_ptr + r * n;
        for (keel::usize j = n; j-- > 0;) {
            x_col[j] /= U[j + j * n];
            const T xj = x_col[j];
            if (xj != T(0)) {
                for (keel::usize i = 0; i < j; ++i) {
                    const T uij = U[i + j * n];
                    if (uij != T(0))
                        x_col[i] -= uij * xj;
                }
            }
        }
    }
    return X;
}

Value matrixSolve(const Value &A, const Value &B, const char *opname, keel::Allocator *mr)
{
    // Integer-class matrices reach here only when both operands are
    // integer matrices (scalar expansion was tried first) — the
    // reference rejects that as a separate integer-linear-algebra class.
    for (const Value *op : {&A, &B}) {
        const ValueType t = op->type();
        if (!isIntegerType(t))
            continue;
        const Dims &d = op->dims();
        throw Error(keel::format("{}: integer matrices are not"
                    " solved directly — convert with double() (got a {}x{} {} array).",
                    opname, d.dim(0), d.dim(1), mtypeName(t)),
                    0, 0, opname, "",
                    keel::format("numkit:{}:integerUnsupported", opname));
    }
    const keel::usize m  = A.dims().rows();
    const keel::usize n  = A.dims().cols();
    const keel::usize bm = B.dims().rows();
    const keel::usize k  = B.dims().cols();
    if (bm != m)
        throw Error(keel::format("{}: matrix dimensions must agree", opname),
                    0, 0, opname, "", keel::format("numkit:{}:dim", opname));
    if (m < n)
        throw Error(keel::format("{}: underdetermined (wide A, m<n) not yet supported", opname),
                    0, 0, opname, "",
                    keel::format("numkit:{}:wide", opname));

    keel::ArenaTemp arena = keel::get_scratch(mr);

    if (A.isComplex() || B.isComplex()) {
        auto Av = A.viewComplex(arena);
        auto Bv = B.viewComplex(arena);
        if (m == n) {
            Value X = squareSolve<keel::c64>(Av.data(), Bv.data(), n, k, ValueType::COMPLEX, mr, arena);
            return narrowIfReal(X, mr);
        }
        Value X = Value::complexMatrixUninit(n, k, mr);
        if (!keel::linalg::lapack::la_solve(m, n, k, Av.data(), m, Bv.data(), m,
                                            X.complexDataMut(), n, arena.allocator())) {
            throw Error(keel::format("{}: matrix is singular or rank-deficient", opname),
                        0, 0, opname, "",
                        keel::format("numkit:{}:singular", opname));
        }
        return narrowIfReal(X, mr);
    }

    auto Av = A.viewDouble(arena);
    auto Bv = B.viewDouble(arena);
    if (m == n) {
        return squareSolve<keel::f64>(Av.data(), Bv.data(), n, k, ValueType::DOUBLE, mr, arena);
    }
    Value X = Value::matrixUninit(n, k, ValueType::DOUBLE, mr);
    if (!keel::linalg::lapack::la_solve(m, n, k, Av.data(), m, Bv.data(), m,
                                        X.doubleDataMut(), n, arena.allocator())) {
        throw Error(keel::format("{}: matrix is singular or rank-deficient", opname),
                    0, 0, opname, "",
                    keel::format("numkit:{}:singular", opname));
    }
    return X;
}

} // namespace
namespace {

inline keel::linalg::MatrixTranspose toBlasTransReal(keel::u8 tr) noexcept
{
    return (tr == 0u) ? keel::linalg::MatrixTranspose::NoTrans : keel::linalg::MatrixTranspose::Trans;
}

inline keel::linalg::MatrixTranspose toBlasTransCx(keel::u8 tr) noexcept
{
    if (tr == 1u) return keel::linalg::MatrixTranspose::Trans;
    if (tr == 2u) return keel::linalg::MatrixTranspose::ConjTrans;
    return keel::linalg::MatrixTranspose::NoTrans;
}

inline Value applyExplicitTransposeIfNeeded(const Value &v, keel::u8 tr, keel::Allocator *p)
{
    if (tr == 1u) return transpose(v, p);
    if (tr == 2u) return ctranspose(v, p);
    return v;
}

} // namespace


Value mtimesTransposed(const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr)
{
    keel::Allocator *p = mr;

    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mtimesTransposed(a.isLogical() ? sys::toDoubleArray(a, p) : a, transA,
                                b.isLogical() ? sys::toDoubleArray(b, p) : b, transB, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mtimesTransposed(a.isChar() ? sys::toDoubleArray(a, p) : a, transA,
                                b.isChar() ? sys::toDoubleArray(b, p) : b, transB, p);

    if ((a.dims().is3D() || b.dims().is3D() || a.dims().ndim() > 2 || b.dims().ndim() > 2)
        && !a.isScalar() && !b.isScalar()) {
        if (transA != 0u || transB != 0u) {
            // reference engine: transpose/ctranspose throws its own ND error before mtimes
            Value ta = applyExplicitTransposeIfNeeded(a, transA, p);
            Value tb = applyExplicitTransposeIfNeeded(b, transB, p);
            return mtimesTransposed(ta, 0u, tb, 0u, p);
        }
        throw Error("MTIMES is not supported for N-D arrays",
                     0, 0, "mtimes", "", "numkit:mtimes:notSupportedND");
    }

    if (a.isScalar() || b.isScalar()) {
        if (transA != 0u || transB != 0u) {
            Value ta = applyExplicitTransposeIfNeeded(a, transA, p);
            Value tb = applyExplicitTransposeIfNeeded(b, transB, p);
            return mtimesTransposed(ta, 0u, tb, 0u, p);
        }
        if (a.isEmpty() || b.isEmpty())
            return emptyArithResult(a, b, p);
        if (a.isComplex() || b.isComplex()
            || (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE)
            || isIntegerType(a.type()) || isIntegerType(b.type()))
            return times(a, b, p);
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return x * y; }, p);
    }
    const keel::usize aR = a.dims().rows(), aC = a.dims().cols();
    const keel::usize bR = b.dims().rows(), bC = b.dims().cols();
    const keel::usize M  = (transA == 0u) ? aR : aC;
    const keel::usize Ka = (transA == 0u) ? aC : aR;
    const keel::usize Kb = (transB == 0u) ? bR : bC;
    const keel::usize N  = (transB == 0u) ? bC : bR;
    if (Ka != Kb)
        throw Error("Inner matrix dimensions must agree", 0, 0, "mtimes", "", "numkit:innerdim");
    const keel::usize K = Ka;

    if (a.isComplex() || b.isComplex()) {
        const bool outSingle = a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                               b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE;
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, p);
        keel::ArenaTemp scratch = keel::get_scratch(p);
        if (outSingle) {
            const keel::ArrayRef<keel::c32> av = a.viewComplexSingle(scratch);
            const keel::ArrayRef<keel::c32> bv = b.viewComplexSingle(scratch);
            auto r = Value::complexSingleMatrixUninit(M, N, p);
            keel::linalg::blas::gemm<keel::c32>(toBlasTransCx(transA), toBlasTransCx(transB),
                                                M, N, K,
                                                keel::c32(1.0f, 0.0f), av.data(), aR,
                                                bv.data(), bR,
                                                keel::c32(0.0f, 0.0f), r.complexSingleDataMut(), M);
            if (keel::vmath::all_imag_zero(r.complexSingleData(), M * N))
                return narrowComplex(keel::move(r), p);
            return r;
        }
        const keel::ArrayRef<keel::c64> av = a.viewComplex(scratch);
        const keel::ArrayRef<keel::c64> bv = b.viewComplex(scratch);
        auto r = Value::complexMatrixUninit(M, N, p);
        keel::linalg::blas::gemm<keel::c64>(toBlasTransCx(transA), toBlasTransCx(transB),
                                            M, N, K,
                                            keel::c64(1.0, 0.0), av.data(), aR,
                                            bv.data(), bR,
                                            keel::c64(0.0, 0.0), r.complexDataMut(), M);
        if (keel::vmath::all_imag_zero(r.complexData(), M * N))
            return narrowComplex(keel::move(r), p);
        return r;
    }

    if ((a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) &&
        (a.type() == ValueType::SINGLE || a.type() == ValueType::DOUBLE) &&
        (b.type() == ValueType::SINGLE || b.type() == ValueType::DOUBLE)) {
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, ValueType::SINGLE, p);
        auto r = Value::matrixUninit(M, N, ValueType::SINGLE, p);
        keel::f32 *rd = r.singleDataMut();
        if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
            keel::linalg::blas::gemm<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                                M, N, K,
                                                1.0f, a.singleData(), aR,
                                                b.singleData(), bR,
                                                0.0f, rd, M);
            return r;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::f32> afScratch(scratch.allocator()), bfScratch(scratch.allocator());
        const keel::f32 *afPtr = nullptr;
        if (a.type() == ValueType::SINGLE) {
            afPtr = a.singleData();
        } else {
            const keel::usize na = aR * aC;
            afScratch.resize(na);
            const keel::f64 *ad = a.doubleData();
            for (keel::usize i = 0; i < na; ++i) afScratch[i] = keel::as<keel::f32>(ad[i]);
            afPtr = afScratch.data();
        }
        const keel::f32 *bfPtr = nullptr;
        if (b.type() == ValueType::SINGLE) {
            bfPtr = b.singleData();
        } else {
            const keel::usize nb = bR * bC;
            bfScratch.resize(nb);
            const keel::f64 *bd = b.doubleData();
            for (keel::usize i = 0; i < nb; ++i) bfScratch[i] = keel::as<keel::f32>(bd[i]);
            bfPtr = bfScratch.data();
        }
        keel::linalg::blas::gemm<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                            M, N, K,
                                            1.0f, afPtr, aR,
                                            bfPtr, bR,
                                            0.0f, rd, M);
        return r;
    }

    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, ValueType::DOUBLE, p);
        auto r = Value::matrixUninit(M, N, ValueType::DOUBLE, p);
        keel::linalg::blas::gemm<keel::f64>(toBlasTransReal(transA), toBlasTransReal(transB),
                                            M, N, K,
                                            1.0, a.doubleData(), aR,
                                            b.doubleData(), bR,
                                            0.0, r.doubleDataMut(), M);
        return r;
    }
    throw Error("Unsupported types for *", 0, 0, "mtimes", "", "numkit:mtimes:unsupportedTypes");
}

Value mtimesAccumulate(Value &acc, bool isAdd,
                       const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    // Fast in-place GEMM `acc = acc +/- op(A) * op(B)` when `acc` is a uniquely-owned
    // 2D matrix of matching shape and type (DOUBLE, SINGLE, or COMPLEX) and aliases neither a nor b.
    if (!a.isScalar() && !b.isScalar() && !acc.isScalar()
        && a.dims().ndim() == 2 && b.dims().ndim() == 2 && acc.dims().ndim() == 2
        && acc.hasHeap() && acc.heapRefCount() == 1) {
        const keel::usize aR = a.dims().rows(), aC = a.dims().cols();
        const keel::usize bR = b.dims().rows(), bC = b.dims().cols();
        const keel::usize M  = (transA == 0u) ? aR : aC;
        const keel::usize Ka = (transA == 0u) ? aC : aR;
        const keel::usize Kb = (transB == 0u) ? bR : bC;
        const keel::usize N  = (transB == 0u) ? bC : bR;
        if (Ka == Kb && M > 0u && N > 0u && Ka > 0u
            && acc.dims().rows() == M && acc.dims().cols() == N
            && (!a.hasHeap() || acc.rawData() != a.rawData())
            && (!b.hasHeap() || acc.rawData() != b.rawData())) {
            const keel::usize K = Ka;
            if (acc.type() == ValueType::DOUBLE
                && a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
                keel::linalg::blas::gemm<keel::f64>(toBlasTransReal(transA), toBlasTransReal(transB),
                                                    M, N, K,
                                                    isAdd ? 1.0 : -1.0, a.doubleData(), aR,
                                                    b.doubleData(), bR,
                                                    1.0, acc.doubleDataMut(), M);
                return keel::move(acc);
            }
            if (acc.type() == ValueType::SINGLE
                && a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
                keel::linalg::blas::gemm<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                                    M, N, K,
                                                    isAdd ? 1.0f : -1.0f, a.singleData(), aR,
                                                    b.singleData(), bR,
                                                    1.0f, acc.singleDataMut(), M);
                return keel::move(acc);
            }
            if (acc.type() == ValueType::COMPLEX
                && a.type() == ValueType::COMPLEX && b.type() == ValueType::COMPLEX) {
                keel::linalg::blas::gemm<keel::c64>(toBlasTransCx(transA), toBlasTransCx(transB),
                                                    M, N, K,
                                                    keel::c64(isAdd ? 1.0 : -1.0, 0.0), a.complexData(), aR,
                                                    b.complexData(), bR,
                                                    keel::c64(1.0, 0.0), acc.complexDataMut(), M);
                if (keel::vmath::all_imag_zero(acc.complexData(), M * N))
                    return narrowComplex(keel::move(acc), p);
                return keel::move(acc);
            }
            if (acc.type() == ValueType::COMPLEX_SINGLE
                && a.type() == ValueType::COMPLEX_SINGLE && b.type() == ValueType::COMPLEX_SINGLE) {
                keel::linalg::blas::gemm<keel::c32>(toBlasTransCx(transA), toBlasTransCx(transB),
                                                    M, N, K,
                                                    keel::c32(isAdd ? 1.0f : -1.0f, 0.0f), a.complexSingleData(), aR,
                                                    b.complexSingleData(), bR,
                                                    keel::c32(1.0f, 0.0f), acc.complexSingleDataMut(), M);
                if (keel::vmath::all_imag_zero(acc.complexSingleData(), M * N))
                    return narrowComplex(keel::move(acc), p);
                return keel::move(acc);
            }
        }
    }
    Value prod = mtimesTransposed(a, transA, b, transB, p);
    return isAdd ? plus(acc, prod, p) : minus(acc, prod, p);
}

Value mtimes(const Value &a, const Value &b, keel::Allocator *mr)
{
    return mtimesTransposed(a, 0u, b, 0u, mr);
}


Value mrdivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    // Non-numeric operands (string/cell/struct scalars included) are
    // rejected before any fast path — the reference's mustBeNumeric-
    // CharOrLogical class (probed R2025b).
    argcheck::require(a, "mrdivide", "A", 1, argcheck::kNumericLogicalChar);
    argcheck::require(b, "mrdivide", "B", 2, argcheck::kNumericLogicalChar);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mrdivide(a.isLogical() ? sys::toDoubleArray(a, p) : a,
                        b.isLogical() ? sys::toDoubleArray(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mrdivide(a.isChar() ? sys::toDoubleArray(a, p) : a,
                        b.isChar() ? sys::toDoubleArray(b, p) : b, p);
    // Integer operands divide elementwise only with scalar expansion;
    // matrix/matrix integer division is matrix solve, which the reference
    // rejects as a separate integer-linear-algebra class — fall through
    // to matrixSolve's gate instead of silently dividing elementwise.
    if (a.isScalar() || b.isScalar()) {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return keel::sat_div_round(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    if (b.isScalar()) {
        if (a.isComplex() || b.isComplex()
            || (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE))
            return rdivide(a, b, p);
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    if (a.isScalar() && !b.isScalar()) {
        if (b.dims().ndim() > 2)
            return rdivide(a, b, p);
        if (b.dims().cols() != 1) {
            throw Error("mrdivide: matrix dimensions must agree",
                        0, 0, "mrdivide", "", "numkit:mrdivide:dim");
        }
    }
    Value Bt = ctranspose(b, p);
    Value At = ctranspose(a, p);
    // Solve X = (B'\A')' directly with mrdivide's own voice (operands
    // are non-scalar matrices here, so this is exactly mldivide's tail).
    Value Y  = matrixSolve(Bt, At, "mrdivide", p);
    return ctranspose(Y, p);
}

Value mldivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    // Non-numeric operands (string/cell/struct scalars included) are
    // rejected before any fast path — the reference's mustBeNumeric-
    // CharOrLogical class (probed R2025b).
    argcheck::require(a, "mldivide", "A", 1, argcheck::kNumericLogicalChar);
    argcheck::require(b, "mldivide", "B", 2, argcheck::kNumericLogicalChar);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mldivide(a.isLogical() ? sys::toDoubleArray(a, p) : a,
                        b.isLogical() ? sys::toDoubleArray(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mldivide(a.isChar() ? sys::toDoubleArray(a, p) : a,
                        b.isChar() ? sys::toDoubleArray(b, p) : b, p);
    if (a.isScalar() && b.isScalar()) {
        if (a.isComplex() || b.isComplex()) {
            const bool outSingle = (a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                                    b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE);
            const keel::c64 ca = a.toComplex();
            const keel::c64 cb = b.toComplex();
            const keel::c64 res = cb / ca;
            if (outSingle) {
                return narrowIfReal(
                    Value::complexSingleScalar(keel::as<keel::f32>(res.real()),
                                               keel::as<keel::f32>(res.imag()), p), p);
            }
            return narrowIfReal(Value::complexScalar(res.real(), res.imag(), p), p);
        }
        return Value::scalar(b.toScalar() / a.toScalar(), p);
    }
    if (a.isScalar() && !b.isScalar()) {
        if (a.isComplex() || b.isComplex())
            return rdivide(b, a, p);
        return elementwiseDouble(b, a, [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    return matrixSolve(a, b, "mldivide", p);
}

} // namespace numkit::builtin
