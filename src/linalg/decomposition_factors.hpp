#pragma once
// src/linalg/decomposition_factors.hpp
//
// Shared cached factorization types and entrypoints for `decomposition`
// (LU, Cholesky, LDL, QR, COD, triangular, permutedTriangular, banded,
// hessenberg, diagonal).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/utf8.h>

#include <numkit/core/engine.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>

namespace numkit::linalg::detail::decomp_impl {

enum class DecompKind : keel::u8 {
    LU = 0,
    Chol,
    LDL,
    QR,
    COD,
    Triangular,
    PermutedTriangular,
    Banded,
    Hessenberg,
    Diagonal,
};

// Immutable cached factorization shared across value copies (O(1) clone).
struct DecompositionFactors {
    DecompKind kind = DecompKind::Triangular;
    keel::usize rows = 0;
    keel::usize cols = 0;
    bool isComplex = false;
    bool isSingle = false;
    bool isUpper = true;
    bool ldlUsesLUFallback = false;
    bool hasRcond = false;
    bool hasRank = false;
    bool isSingular = false;

    keel::Array<keel::f64> data1R;
    keel::Array<keel::f64> data2R;
    keel::Array<keel::c64> data1C;
    keel::Array<keel::c64> data2C;
    keel::Array<keel::f64> vecR;
    keel::Array<keel::c64> vecC;
    keel::Array<keel::usize> perm1;
    keel::Array<keel::usize> perm2;

    keel::f64 rcondVal = keel::kInf;
    keel::f64 rankTol = 0.0;
    keel::usize numRank = 0;
};

// ---------------------------------------------------------------------------
// Structure predicates on column-major buffers
// ---------------------------------------------------------------------------

template <typename T>
inline bool isUpperTriBuf(const T *A, keel::usize n) noexcept
{
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = j + 1; i < n; ++i) {
            if (A[i + j * n] != 0.0)
                return false;
        }
    }
    return true;
}

template <typename T>
inline bool isLowerTriBuf(const T *A, keel::usize n) noexcept
{
    for (keel::usize j = 1; j < n; ++j) {
        for (keel::usize i = 0; i < j; ++i) {
            if (A[i + j * n] != 0.0)
                return false;
        }
    }
    return true;
}

enum class TriFlag : keel::u8 { None = 0, Upper, Lower };

template <typename T>
void solveFactorsTyped(const DecompositionFactors &f, bool conjTrans,
                       const T *B, keel::usize nrhs, T *X,
                       keel::Allocator *scratchAlloc);

template <typename T>
keel::Arc<DecompositionFactors> buildFactorsTyped(const T *A, keel::usize m, keel::usize n,
                                                  bool isSingle, DecompKind kind,
                                                  TriFlag triFlag, bool hasUserRankTol,
                                                  keel::f64 userRankTol, keel::Allocator *mr);

} // namespace numkit::linalg::detail::decomp_impl
