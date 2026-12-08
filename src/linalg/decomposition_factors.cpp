#include "decomposition_factors.hpp"

namespace numkit::linalg::detail::decomp_impl {

namespace {

template <typename T>
T elemConj(T v) noexcept
{
    if constexpr (keel::linalg::ComplexScalar<T>)
        return keel::conj(v);
    else
        return v;
}

template <typename T>
bool elemIsNaN(T v) noexcept
{
    if constexpr (keel::linalg::ComplexScalar<T>)
        return keel::is_nan(v.real()) || keel::is_nan(v.imag());
    else
        return keel::is_nan(v);
}

template <typename T>
bool elemIsFinite(T v) noexcept
{
    if constexpr (keel::linalg::ComplexScalar<T>)
        return keel::is_finite(v.real()) && keel::is_finite(v.imag());
    else
        return keel::is_finite(v);
}

template <typename T>
bool isDiagonalBuf(const T *A, keel::usize n) noexcept
{
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = 0; i < n; ++i) {
            if (i != j && A[i + j * n] != 0.0)
                return false;
        }
    }
    return true;
}

template <typename T>
bool isUpperHessenbergBuf(const T *A, keel::usize n) noexcept
{
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = j + 2; i < n; ++i) {
            if (A[i + j * n] != 0.0)
                return false;
        }
    }
    return true;
}

template <typename T>
bool isHermitianBuf(const T *A, keel::usize n) noexcept
{
    for (keel::usize j = 0; j < n; ++j) {
        if constexpr (keel::linalg::ComplexScalar<T>) {
            if (A[j + j * n].imag() != 0.0)
                return false;
        }
        for (keel::usize i = j + 1; i < n; ++i) {
            const T aij = A[i + j * n];
            const T aji = elemConj(A[j + i * n]);
            if (aij != aji)
                return false;
        }
    }
    return true;
}

} // namespace

template <typename T>
bool factorPermutedTriangular(const T *A, keel::usize n,
                              keel::Array<keel::usize> &rowPerm,
                              keel::Array<keel::usize> &colPerm,
                              keel::Array<T> &Tmat,
                              keel::Allocator *scratchAlloc)
{
    rowPerm.resize(n);
    colPerm.resize(n);
    Tmat.resize(n * n);
    if (n == 0)
        return true;

    keel::Array<keel::usize> rowDeg(n, scratchAlloc);
    keel::Array<keel::usize> colDeg(n, scratchAlloc);
    keel::Array<keel::u8> rowUsed(n, scratchAlloc);
    keel::Array<keel::u8> colUsed(n, scratchAlloc);
    keel::fill(rowDeg.begin(), rowDeg.end(), keel::usize(0));
    keel::fill(colDeg.begin(), colDeg.end(), keel::usize(0));
    keel::fill(rowUsed.begin(), rowUsed.end(), keel::u8(0));
    keel::fill(colUsed.begin(), colUsed.end(), keel::u8(0));

    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = 0; i < n; ++i) {
            if (A[i + j * n] != 0.0) {
                ++rowDeg[i];
                ++colDeg[j];
            }
        }
    }

    for (keel::usize step = 0; step < n; ++step) {
        keel::usize chosenCol = n;
        for (keel::usize j = 0; j < n; ++j) {
            if (!colUsed[j] && colDeg[j] <= 1) {
                chosenCol = j;
                if (colDeg[j] == 1)
                    break;
            }
        }
        if (chosenCol == n)
            return false;

        keel::usize chosenRow = n;
        if (colDeg[chosenCol] == 1) {
            for (keel::usize i = 0; i < n; ++i) {
                if (!rowUsed[i] && A[i + chosenCol * n] != 0.0) {
                    chosenRow = i;
                    break;
                }
            }
        } else {
            // Column is all-zero among remaining rows: pick the densest remaining row
            // so all of its nonzeros land strictly above the diagonal.
            keel::usize bestDeg = 0;
            bool haveAny = false;
            for (keel::usize i = 0; i < n; ++i) {
                if (!rowUsed[i] && (!haveAny || rowDeg[i] > bestDeg)) {
                    chosenRow = i;
                    bestDeg = rowDeg[i];
                    haveAny = true;
                }
            }
        }
        if (chosenRow == n)
            return false;

        rowPerm[step] = chosenRow;
        colPerm[step] = chosenCol;
        rowUsed[chosenRow] = 1;
        colUsed[chosenCol] = 1;

        for (keel::usize j = 0; j < n; ++j) {
            if (!colUsed[j] && A[chosenRow + j * n] != 0.0) {
                if (colDeg[j] > 0)
                    --colDeg[j];
            }
        }
        for (keel::usize i = 0; i < n; ++i) {
            if (!rowUsed[i] && A[i + chosenCol * n] != 0.0) {
                if (rowDeg[i] > 0)
                    --rowDeg[i];
            }
        }
    }

    // Assemble T = P * A * Q and explicitly verify upper-triangularity.
    for (keel::usize c = 0; c < n; ++c) {
        const keel::usize origC = colPerm[c];
        for (keel::usize r = 0; r < n; ++r) {
            const T val = A[rowPerm[r] + origC * n];
            if (r > c && val != 0.0)
                return false;
            Tmat[r + c * n] = val;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Core raw-buffer solve kernels (op(A) * X = B, column-major)
// ---------------------------------------------------------------------------

template <typename T>
const keel::Array<T> &factorData1(const DecompositionFactors &f) noexcept
{
    if constexpr (keel::linalg::ComplexScalar<T>)
        return f.data1C;
    else
        return f.data1R;
}

template <typename T>
const keel::Array<T> &factorData2(const DecompositionFactors &f) noexcept
{
    if constexpr (keel::linalg::ComplexScalar<T>)
        return f.data2C;
    else
        return f.data2R;
}

template <typename T>
const keel::Array<T> &factorDiag(const DecompositionFactors &f) noexcept
{
    if constexpr (keel::linalg::ComplexScalar<T>)
        return f.vecC;
    else
        return f.vecR;
}

template <typename T>
void solveLUCore(const T *lu, const keel::usize *perm, keel::usize n,
                 bool conjTrans, const T *B, keel::usize nrhs, T *X,
                 keel::Allocator *scratchAlloc)
{
    using namespace keel::linalg;
    if (!conjTrans) {
        // P * A = L * U  =>  L * U * X = P * B
        for (keel::usize col = 0; col < nrhs; ++col) {
            const T *bcol = B + col * n;
            T *xcol = X + col * n;
            for (keel::usize i = 0; i < n; ++i)
                xcol[i] = bcol[perm[i]];
        }
        blas::trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans,
                   MatrixDiag::Unit, n, nrhs, T(1), lu, n, X, n);
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans,
                   MatrixDiag::NonUnit, n, nrhs, T(1), lu, n, X, n);
    } else {
        // A' = U' * L' * P  =>  U' * L' * (P * X) = B
        keel::Array<T> Y(n * nrhs, scratchAlloc);
        keel::copy(B, B + n * nrhs, Y.begin());
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans,
                   MatrixDiag::NonUnit, n, nrhs, T(1), lu, n, Y.data(), n);
        blas::trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::ConjTrans,
                   MatrixDiag::Unit, n, nrhs, T(1), lu, n, Y.data(), n);
        for (keel::usize col = 0; col < nrhs; ++col) {
            const T *ycol = Y.data() + col * n;
            T *xcol = X + col * n;
            for (keel::usize i = 0; i < n; ++i)
                xcol[perm[i]] = ycol[i];
        }
    }
}

template <typename T>
void solveFactorsTyped(const DecompositionFactors &f, bool conjTrans,
                       const T *B, keel::usize nrhs, T *X,
                       keel::Allocator *scratchAlloc)
{
    using namespace keel::linalg;
    const keel::usize m = f.rows;
    const keel::usize n = f.cols;

    switch (f.kind) {
    case DecompKind::LU:
    case DecompKind::Banded:
    case DecompKind::Hessenberg: {
        const auto &lu = factorData1<T>(f);
        solveLUCore<T>(lu.data(), f.perm1.data(), n, conjTrans, B, nrhs, X, scratchAlloc);
        return;
    }
    case DecompKind::Chol: {
        // A = R' * R is Hermitian => op(A) = A for both NoTrans and ConjTrans.
        const auto &R = factorData1<T>(f);
        keel::copy(B, B + n * nrhs, X);
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans,
                   MatrixDiag::NonUnit, n, nrhs, T(1), R.data(), n, X, n);
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans,
                   MatrixDiag::NonUnit, n, nrhs, T(1), R.data(), n, X, n);
        return;
    }
    case DecompKind::LDL: {
        if (f.ldlUsesLUFallback) {
            const auto &lu = factorData1<T>(f);
            solveLUCore<T>(lu.data(), f.perm1.data(), n, conjTrans, B, nrhs, X, scratchAlloc);
            return;
        }
        // A = L * diag(D) * L' is Hermitian => op(A) = A.
        const auto &L = factorData1<T>(f);
        keel::copy(B, B + n * nrhs, X);
        blas::trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::NoTrans,
                   MatrixDiag::Unit, n, nrhs, T(1), L.data(), n, X, n);
        for (keel::usize col = 0; col < nrhs; ++col) {
            T *xcol = X + col * n;
            for (keel::usize i = 0; i < n; ++i)
                xcol[i] = xcol[i] / T(f.vecR[i]);
        }
        blas::trsm(MatrixSide::Left, MatrixUplo::Lower, MatrixTranspose::ConjTrans,
                   MatrixDiag::Unit, n, nrhs, T(1), L.data(), n, X, n);
        return;
    }
    case DecompKind::Triangular: {
        const auto &tri = factorData1<T>(f);
        keel::copy(B, B + n * nrhs, X);
        const MatrixUplo uplo = f.isUpper ? MatrixUplo::Upper : MatrixUplo::Lower;
        const MatrixTranspose tr = conjTrans ? MatrixTranspose::ConjTrans : MatrixTranspose::NoTrans;
        blas::trsm(MatrixSide::Left, uplo, tr, MatrixDiag::NonUnit, n, nrhs, T(1), tri.data(), n, X, n);
        return;
    }
    case DecompKind::PermutedTriangular: {
        const auto &tri = factorData1<T>(f);
        keel::Array<T> Y(n * nrhs, scratchAlloc);
        if (!conjTrans) {
            // P * A * Q = T  =>  T * (Q' * X) = P * B
            for (keel::usize col = 0; col < nrhs; ++col) {
                const T *bcol = B + col * n;
                T *ycol = Y.data() + col * n;
                for (keel::usize i = 0; i < n; ++i)
                    ycol[i] = bcol[f.perm1[i]];
            }
            blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans,
                       MatrixDiag::NonUnit, n, nrhs, T(1), tri.data(), n, Y.data(), n);
            for (keel::usize col = 0; col < nrhs; ++col) {
                const T *ycol = Y.data() + col * n;
                T *xcol = X + col * n;
                for (keel::usize i = 0; i < n; ++i)
                    xcol[f.perm2[i]] = ycol[i];
            }
        } else {
            // A' = Q * T' * P'  =>  T' * (P' * X) = Q' * B
            for (keel::usize col = 0; col < nrhs; ++col) {
                const T *bcol = B + col * n;
                T *ycol = Y.data() + col * n;
                for (keel::usize i = 0; i < n; ++i)
                    ycol[i] = bcol[f.perm2[i]];
            }
            blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::ConjTrans,
                       MatrixDiag::NonUnit, n, nrhs, T(1), tri.data(), n, Y.data(), n);
            for (keel::usize col = 0; col < nrhs; ++col) {
                const T *ycol = Y.data() + col * n;
                T *xcol = X + col * n;
                for (keel::usize i = 0; i < n; ++i)
                    xcol[f.perm1[i]] = ycol[i];
            }
        }
        return;
    }
    case DecompKind::Diagonal: {
        const auto &diag = factorDiag<T>(f);
        for (keel::usize col = 0; col < nrhs; ++col) {
            const T *bcol = B + col * n;
            T *xcol = X + col * n;
            for (keel::usize i = 0; i < n; ++i) {
                const T di = conjTrans ? elemConj(diag[i]) : diag[i];
                xcol[i] = bcol[i] / di;
            }
        }
        return;
    }
    case DecompKind::QR: {
        // Only called when !conjTrans (caller guards QRmldivideTransp).
        // A * P = Q * R  =>  R(0:r-1,0:r-1) * Y(0:r-1,:) = (Q' * B)(0:r-1,:)
        const auto &Q = factorData1<T>(f);
        const auto &R = factorData2<T>(f);
        const keel::usize r = f.numRank;
        keel::fill(X, X + n * nrhs, T(0));
        if (r == 0 || m == 0)
            return;
        keel::Array<T> C(m * nrhs, scratchAlloc);
        blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans,
                   m, nrhs, m, T(1), Q.data(), m, B, m, T(0), C.data(), m);
        blas::trsm(MatrixSide::Left, MatrixUplo::Upper, MatrixTranspose::NoTrans,
                   MatrixDiag::NonUnit, r, nrhs, T(1), R.data(), m, C.data(), m);
        for (keel::usize col = 0; col < nrhs; ++col) {
            const T *ccol = C.data() + col * m;
            T *xcol = X + col * n;
            for (keel::usize i = 0; i < r; ++i)
                xcol[f.perm1[i]] = ccol[i];
        }
        return;
    }
    case DecompKind::COD: {
        // A = U * diag(S) * V'
        const auto &U = factorData1<T>(f);
        const auto &V = factorData2<T>(f);
        const keel::usize r = f.numRank;
        const keel::usize outRows = conjTrans ? m : n;
        keel::fill(X, X + outRows * nrhs, T(0));
        if (r == 0)
            return;
        keel::Array<T> C(r * nrhs, scratchAlloc);
        if (!conjTrans) {
            // X = V(:,0:r-1) * diag(1/S) * U(:,0:r-1)' * B
            blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans,
                       r, nrhs, m, T(1), U.data(), m, B, m, T(0), C.data(), r);
            for (keel::usize col = 0; col < nrhs; ++col) {
                T *ccol = C.data() + col * r;
                for (keel::usize i = 0; i < r; ++i)
                    ccol[i] = ccol[i] / T(f.vecR[i]);
            }
            blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                       n, nrhs, r, T(1), V.data(), n, C.data(), r, T(0), X, n);
        } else {
            // A' = V * diag(S) * U'  =>  X = U(:,0:r-1) * diag(1/S) * V(:,0:r-1)' * B
            blas::gemm(MatrixTranspose::ConjTrans, MatrixTranspose::NoTrans,
                       r, nrhs, n, T(1), V.data(), n, B, n, T(0), C.data(), r);
            for (keel::usize col = 0; col < nrhs; ++col) {
                T *ccol = C.data() + col * r;
                for (keel::usize i = 0; i < r; ++i)
                    ccol[i] = ccol[i] / T(f.vecR[i]);
            }
            blas::gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
                       m, nrhs, r, T(1), U.data(), m, C.data(), r, T(0), X, m);
        }
        return;
    }
    }
}

// ---------------------------------------------------------------------------
// 1-norm & rcond estimation using already-cached square factors
// ---------------------------------------------------------------------------

template <typename T>
keel::f64 oneNormMat(const T *A, keel::usize m, keel::usize n, bool &hasNaNOut) noexcept
{
    hasNaNOut = false;
    keel::f64 maxCol = 0.0;
    for (keel::usize j = 0; j < n; ++j) {
        keel::f64 s = 0.0;
        for (keel::usize i = 0; i < m; ++i) {
            const T v = A[i + j * m];
            if (elemIsNaN(v)) {
                hasNaNOut = true;
                return keel::kNaN;
            }
            s += keel::abs(v);
        }
        if (s > maxCol)
            maxCol = s;
    }
    return maxCol;
}

template <typename T>
keel::f64 estimateRcondSquare(const DecompositionFactors &f, keel::f64 anorm, bool hasNaN,
                              keel::Allocator *scratchAlloc)
{
    const keel::usize n = f.rows;
    if (n == 0)
        return keel::kInf;
    if (hasNaN)
        return keel::kNaN;
    if (f.isSingular || anorm == 0.0 || !keel::is_finite(anorm))
        return 0.0;

    if (f.kind == DecompKind::Diagonal) {
        const auto &diag = factorDiag<T>(f);
        keel::f64 mn = keel::kInf;
        keel::f64 mx = 0.0;
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 a = keel::abs(diag[i]);
            if (keel::is_nan(a))
                return keel::kNaN;
            if (a < mn) mn = a;
            if (a > mx) mx = a;
        }
        if (mx == 0.0 || mn == 0.0 || !keel::is_finite(mx))
            return 0.0;
        return mn / mx;
    }

    // Exact ||A^{-1}||_1 for small matrices (n <= 64), Hager-Higham 1-norm estimator for larger.
    if (n <= 64) {
        keel::Array<T> Imat(n * n, scratchAlloc);
        keel::Array<T> Inv(n * n, scratchAlloc);
        keel::fill(Imat.begin(), Imat.end(), T(0));
        for (keel::usize i = 0; i < n; ++i)
            Imat[i + i * n] = T(1);
        solveFactorsTyped<T>(f, /*conjTrans=*/false, Imat.data(), n, Inv.data(), scratchAlloc);
        bool invNaN = false;
        const keel::f64 invNorm = oneNormMat<T>(Inv.data(), n, n, invNaN);
        if (invNaN || !keel::is_finite(invNorm) || invNorm == 0.0)
            return 0.0;
        return 1.0 / (anorm * invNorm);
    }

    // Higham (1988) / LAPACK dlacon-style 1-norm estimator for ||A^{-1}||_1 (O(n^2)).
    keel::Array<T> x(n, scratchAlloc);
    keel::Array<T> v(n, scratchAlloc);
    keel::Array<T> xi(n, scratchAlloc);
    keel::Array<T> z(n, scratchAlloc);
    const keel::f64 invN = 1.0 / keel::as<keel::f64>(n);
    for (keel::usize i = 0; i < n; ++i)
        x[i] = T(invN);

    solveFactorsTyped<T>(f, /*conjTrans=*/false, x.data(), 1, v.data(), scratchAlloc);
    keel::f64 est = 0.0;
    for (keel::usize i = 0; i < n; ++i) {
        if (!elemIsFinite(v[i]))
            return 0.0;
        est += keel::abs(v[i]);
    }
    if (est == 0.0)
        return 0.0;

    keel::usize lastJ = n;
    for (keel::usize iter = 0; iter < 5; ++iter) {
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 av = keel::abs(v[i]);
            xi[i] = (av > 0.0) ? (v[i] / T(av)) : T(1);
        }
        solveFactorsTyped<T>(f, /*conjTrans=*/true, xi.data(), 1, z.data(), scratchAlloc);
        keel::f64 maxZ = -1.0;
        keel::usize maxJ = 0;
        keel::f64 zDotX = 0.0;
        for (keel::usize i = 0; i < n; ++i) {
            if (!elemIsFinite(z[i]))
                return 0.0;
            const keel::f64 az = keel::abs(z[i]);
            if (az > maxZ) {
                maxZ = az;
                maxJ = i;
            }
            if constexpr (keel::linalg::ComplexScalar<T>)
                zDotX += z[i].real() * x[i].real() + z[i].imag() * x[i].imag();
            else
                zDotX += z[i] * x[i];
        }
        if (maxZ <= zDotX || maxJ == lastJ)
            break;
        lastJ = maxJ;
        keel::fill(x.begin(), x.end(), T(0));
        x[maxJ] = T(1);
        solveFactorsTyped<T>(f, /*conjTrans=*/false, x.data(), 1, v.data(), scratchAlloc);
        keel::f64 newEst = 0.0;
        for (keel::usize i = 0; i < n; ++i) {
            if (!elemIsFinite(v[i]))
                return 0.0;
            newEst += keel::abs(v[i]);
        }
        if (newEst <= est)
            break;
        est = newEst;
    }

    // Final alternating probe (catches pathological upper-triangular matrices).
    const keel::f64 denom = (n > 1) ? keel::as<keel::f64>(n - 1) : 1.0;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 sign = (i % 2 == 0) ? 1.0 : -1.0;
        x[i] = T(sign * (1.0 + keel::as<keel::f64>(i) / denom));
    }
    solveFactorsTyped<T>(f, /*conjTrans=*/false, x.data(), 1, v.data(), scratchAlloc);
    keel::f64 altSum = 0.0;
    for (keel::usize i = 0; i < n; ++i) {
        if (!elemIsFinite(v[i]))
            return 0.0;
        altSum += keel::abs(v[i]);
    }
    const keel::f64 altEst = 2.0 * altSum / (3.0 * keel::as<keel::f64>(n));
    if (altEst > est)
        est = altEst;

    if (!keel::is_finite(est) || est == 0.0)
        return 0.0;
    return 1.0 / (anorm * est);
}

// ---------------------------------------------------------------------------
// Factorization builder (templated on f64 / c64)
// ---------------------------------------------------------------------------

template <typename T>
keel::Arc<DecompositionFactors> buildFactorsTyped(const T *A, keel::usize m, keel::usize n,
                                                  bool isSingle, DecompKind kind,
                                                  TriFlag triFlag, bool hasUserRankTol,
                                                  keel::f64 userRankTol, keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto f = keel::make_arc_in<DecompositionFactors>(a);
    f->kind = kind;
    f->rows = m;
    f->cols = n;
    f->isComplex = keel::linalg::ComplexScalar<T>;
    f->isSingle = isSingle;
    f->isUpper = (triFlag != TriFlag::Lower);

    keel::ArenaTemp scratch = keel::get_scratch(a);
    const keel::f64 eps = isSingle
        ? keel::as<keel::f64>(keel::Limits<keel::f32>::kEpsilon)
        : keel::Limits<keel::f64>::kEpsilon;

    auto &d1 = [&]() -> keel::Array<T> & {
        if constexpr (keel::linalg::ComplexScalar<T>) return f->data1C;
        else return f->data1R;
    }();
    auto &d2 = [&]() -> keel::Array<T> & {
        if constexpr (keel::linalg::ComplexScalar<T>) return f->data2C;
        else return f->data2R;
    }();

    // Helper: compute LU factorization of square matrix src (n x n).
    auto factorLU = [&](const T *src) {
        d1.resize(n * n);
        f->perm1.resize(n);
        if (n == 0)
            return;
        keel::copy(src, src + n * n, d1.begin());
        keel::Array<keel::i32> piv(n, scratch.allocator());
        keel::MutMatRef<T> d1Mat(d1.as_mut_ref(), n, n);
        bool nonsing = keel::linalg::lu_factor(d1Mat, piv.as_mut_ref()).is_ok();
        if (!nonsing) {
            keel::copy(src, src + n * n, d1.begin());
            nonsing = keel::linalg::lu_factor_general(d1Mat, piv.as_mut_ref()).is_ok();
        }
        for (keel::usize i = 0; i < n; ++i)
            f->perm1[i] = i;
        for (keel::usize k = 0; k < n; ++k)
            keel::swap(f->perm1[k], f->perm1[keel::as<keel::usize>(piv[k])]);
        f->isSingular = !nonsing;
        for (keel::usize i = 0; i < n; ++i) {
            if (d1[i + i * n] == 0.0)
                f->isSingular = true;
        }
    };

    switch (kind) {
    case DecompKind::LU:
    case DecompKind::Banded:
    case DecompKind::Hessenberg: {
        if (m != n) {
            throw Error("decomposition: input matrix must be square for this decomposition type",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidASquare");
        }
        if (kind == DecompKind::Hessenberg && !isUpperHessenbergBuf(A, n)) {
            throw Error("decomposition: Hessenberg decomposition requires a matrix that is upper triangular with one lower subdiagonal",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForHessenberg");
        }
        factorLU(A);
        bool hasNaN = false;
        const keel::f64 anorm = oneNormMat<T>(A, n, n, hasNaN);
        f->hasRcond = true;
        f->rcondVal = estimateRcondSquare<T>(*f, anorm, hasNaN, scratch.allocator());
        return f;
    }

    case DecompKind::Chol: {
        if (m != n) {
            throw Error("decomposition: Cholesky decomposition requires a square matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForCholSquare");
        }
        d1.resize(n * n);
        if (n == 0) {
            f->hasRcond = true;
            f->rcondVal = keel::kInf;
            return f;
        }
        // Build Hermitianized matrix from chosen triangle (default: upper).
        const bool useLower = (triFlag == TriFlag::Lower);
        keel::Array<T> H(n * n, scratch.allocator());
        for (keel::usize j = 0; j < n; ++j) {
            const T djj = A[j + j * n];
            if constexpr (keel::linalg::ComplexScalar<T>) {
                if (djj.imag() != 0.0 || djj.real() <= 0.0 || !elemIsFinite(djj)) {
                    throw Error("decomposition: Cholesky decomposition requires a Hermitian positive-definite matrix",
                                0, 0, "decomposition", "", "numkit:decomposition:InvalidAForCholSPD");
                }
            } else {
                if (djj <= 0.0 || !elemIsFinite(djj)) {
                    throw Error("decomposition: Cholesky decomposition requires a symmetric positive-definite matrix",
                                0, 0, "decomposition", "", "numkit:decomposition:InvalidAForCholSPD");
                }
            }
            H[j + j * n] = djj;
            for (keel::usize i = j + 1; i < n; ++i) {
                const T val = useLower ? A[i + j * n] : elemConj(A[j + i * n]);
                H[i + j * n] = val;
                H[j + i * n] = elemConj(val);
            }
        }
        if (!keel::linalg::cholesky_upper(keel::MatRef<T>(H.as_ref(), n, n),
                                          keel::MutMatRef<T>(d1.as_mut_ref(), n, n)).is_ok()) {
            throw Error("decomposition: Cholesky decomposition requires a symmetric positive-definite matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForCholSPD");
        }
        bool hasNaN = false;
        const keel::f64 anorm = oneNormMat<T>(H.data(), n, n, hasNaN);
        f->hasRcond = true;
        f->rcondVal = estimateRcondSquare<T>(*f, anorm, hasNaN, scratch.allocator());
        return f;
    }

    case DecompKind::LDL: {
        if (m != n) {
            throw Error("decomposition: LDL decomposition requires a square matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForLDLSquare");
        }
        if (n == 0) {
            f->hasRcond = true;
            f->rcondVal = keel::kInf;
            return f;
        }
        keel::Array<T> H(n * n, scratch.allocator());
        if (triFlag == TriFlag::None) {
            if (!isHermitianBuf(A, n)) {
                throw Error("decomposition: LDL decomposition requires a symmetric/Hermitian matrix",
                            0, 0, "decomposition", "", "numkit:decomposition:InvalidAForLDL");
            }
            keel::copy(A, A + n * n, H.begin());
        } else {
            const bool useUpper = (triFlag == TriFlag::Upper);
            for (keel::usize j = 0; j < n; ++j) {
                if constexpr (keel::linalg::ComplexScalar<T>)
                    H[j + j * n] = keel::c64(A[j + j * n].real(), 0.0);
                else
                    H[j + j * n] = A[j + j * n];
                for (keel::usize i = j + 1; i < n; ++i) {
                    const T val = useUpper ? elemConj(A[j + i * n]) : A[i + j * n];
                    H[i + j * n] = val;
                    H[j + i * n] = elemConj(val);
                }
            }
        }

        d1.resize(n * n);
        f->vecR.resize(n);
        const keel::Error ldlErr = keel::linalg::ldl_factor(
            keel::MatRef<T>(H.as_ref(), n, n),
            keel::MutMatRef<T>(d1.as_mut_ref(), n, n),
            f->vecR.as_mut_ref(),
            scratch.allocator());
        if (!ldlErr.is_ok()) {
            // Indefinite matrix requiring 2x2 Bunch-Kaufman pivot — fall back cleanly to LU on H.
            f->ldlUsesLUFallback = true;
            f->vecR.clear();
            factorLU(H.data());
        } else {
            for (keel::usize i = 0; i < n; ++i) {
                if (f->vecR[i] == 0.0)
                    f->isSingular = true;
            }
        }
        bool hasNaN = false;
        const keel::f64 anorm = oneNormMat<T>(H.data(), n, n, hasNaN);
        f->hasRcond = true;
        f->rcondVal = estimateRcondSquare<T>(*f, anorm, hasNaN, scratch.allocator());
        return f;
    }

    case DecompKind::Triangular: {
        if (m != n) {
            throw Error("decomposition: triangular decomposition requires a square matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForTriangular");
        }
        if (n == 0) {
            f->hasRcond = true;
            f->rcondVal = keel::kInf;
            return f;
        }
        bool upper = true;
        if (triFlag == TriFlag::Upper) {
            upper = true;
        } else if (triFlag == TriFlag::Lower) {
            upper = false;
        } else {
            if (isUpperTriBuf(A, n)) {
                upper = true;
            } else if (isLowerTriBuf(A, n)) {
                upper = false;
            } else {
                throw Error("decomposition: input matrix must be square triangular (or specify 'upper'/'lower')",
                            0, 0, "decomposition", "", "numkit:decomposition:InvalidAForTriangular");
            }
        }
        f->isUpper = upper;
        d1.resize(n * n);
        keel::fill(d1.begin(), d1.end(), T(0));
        for (keel::usize j = 0; j < n; ++j) {
            const keel::usize rStart = upper ? 0 : j;
            const keel::usize rEnd   = upper ? (j + 1) : n;
            for (keel::usize i = rStart; i < rEnd; ++i)
                d1[i + j * n] = A[i + j * n];
            if (d1[j + j * n] == 0.0)
                f->isSingular = true;
        }
        bool hasNaN = false;
        const keel::f64 anorm = oneNormMat<T>(d1.data(), n, n, hasNaN);
        f->hasRcond = true;
        f->rcondVal = estimateRcondSquare<T>(*f, anorm, hasNaN, scratch.allocator());
        return f;
    }

    case DecompKind::PermutedTriangular: {
        if (m != n) {
            throw Error("decomposition: permutedTriangular decomposition requires a square matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForPermTriang");
        }
        if (!factorPermutedTriangular<T>(A, n, f->perm1, f->perm2, d1, scratch.allocator())) {
            throw Error("decomposition: input matrix must be a permutation of a square triangular matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForPermTriang");
        }
        for (keel::usize i = 0; i < n; ++i) {
            if (d1[i + i * n] == 0.0)
                f->isSingular = true;
        }
        bool hasNaN = false;
        const keel::f64 anorm = oneNormMat<T>(A, n, n, hasNaN);
        f->hasRcond = true;
        f->rcondVal = estimateRcondSquare<T>(*f, anorm, hasNaN, scratch.allocator());
        return f;
    }

    case DecompKind::Diagonal: {
        if (m != n || !isDiagonalBuf(A, n)) {
            throw Error("decomposition: input matrix must be square diagonal",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForDiagonal");
        }
        auto &diag = [&]() -> keel::Array<T> & {
            if constexpr (keel::linalg::ComplexScalar<T>) return f->vecC;
            else return f->vecR;
        }();
        diag.resize(n);
        for (keel::usize i = 0; i < n; ++i) {
            diag[i] = A[i + i * n];
            if (diag[i] == 0.0)
                f->isSingular = true;
        }
        bool hasNaN = false;
        const keel::f64 anorm = oneNormMat<T>(A, n, n, hasNaN);
        f->hasRcond = true;
        f->rcondVal = estimateRcondSquare<T>(*f, anorm, hasNaN, scratch.allocator());
        return f;
    }

    case DecompKind::QR: {
        f->hasRank = true;
        const keel::usize k = keel::min(m, n);
        d1.resize(m * m);
        d2.resize(m * n);
        f->perm1.resize(n);
        if (k == 0) {
            for (keel::usize j = 0; j < n; ++j)
                f->perm1[j] = j;
            f->numRank = 0;
            f->rankTol = hasUserRankTol ? userRankTol : 0.0;
            return f;
        }
        (void)keel::linalg::qr_pivoted(
            keel::MatRef<T>(keel::ArrayRef<T>(A, m * n), m, n),
            keel::MutMatRef<T>(d1.as_mut_ref(), m, m),
            keel::MutMatRef<T>(d2.as_mut_ref(), m, n),
            f->perm1.as_mut_ref(),
            scratch.allocator());
        const keel::f64 r00 = keel::abs(d2[0]);
        const keel::f64 tol = hasUserRankTol
            ? userRankTol
            : (keel::as<keel::f64>(keel::max(m, n)) * eps * r00);
        f->rankTol = tol;
        keel::usize r = 0;
        for (keel::usize i = 0; i < k; ++i) {
            if (keel::abs(d2[i + i * m]) > tol)
                ++r;
        }
        f->numRank = r;
        return f;
    }

    case DecompKind::COD: {
        f->hasRank = true;
        const keel::usize k = keel::min(m, n);
        d1.resize(m * m);
        d2.resize(n * n);
        f->vecR.resize(k);
        if (k == 0) {
            f->numRank = 0;
            f->rankTol = hasUserRankTol ? userRankTol : 0.0;
            return f;
        }
        (void)keel::linalg::svd_full(
            keel::MatRef<T>(keel::ArrayRef<T>(A, m * n), m, n),
            keel::MutMatRef<T>(d1.as_mut_ref(), m, m),
            f->vecR.as_mut_ref(),
            keel::MutMatRef<T>(d2.as_mut_ref(), n, n),
            scratch.allocator());
        const keel::f64 s0 = f->vecR[0];
        const keel::f64 tol = hasUserRankTol
            ? userRankTol
            : (keel::as<keel::f64>(keel::max(m, n)) * eps * s0);
        f->rankTol = tol;
        keel::usize r = 0;
        for (keel::usize i = 0; i < k; ++i) {
            if (f->vecR[i] > tol)
                ++r;
        }
        f->numRank = r;
        return f;
    }
    }
    return f;
}


template void solveFactorsTyped<keel::f64>(const DecompositionFactors &, bool, const keel::f64 *, keel::usize, keel::f64 *, keel::Allocator *);
template void solveFactorsTyped<keel::c64>(const DecompositionFactors &, bool, const keel::c64 *, keel::usize, keel::c64 *, keel::Allocator *);
template keel::Arc<DecompositionFactors> buildFactorsTyped<keel::f64>(const keel::f64 *, keel::usize, keel::usize, bool, DecompKind, TriFlag, bool, keel::f64, keel::Allocator *);
template keel::Arc<DecompositionFactors> buildFactorsTyped<keel::c64>(const keel::c64 *, keel::usize, keel::usize, bool, DecompKind, TriFlag, bool, keel::f64, keel::Allocator *);

} // namespace numkit::linalg::detail::decomp_impl
