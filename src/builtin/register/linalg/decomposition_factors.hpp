#pragma once
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
// src/builtin/register/linalg/decomposition_class.cpp
//
// Native C++ BuiltinClass for `decomposition` — cached matrix factorizations
// (LU, Cholesky, LDL, QR, COD, triangular, permutedTriangular, banded,
// hessenberg, diagonal) with O(1) copy-on-write value semantics for scaling,
// conjugate transpose, and CheckCondition mutations.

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

namespace numkit::linalg::detail {


namespace decomp_impl {
inline constexpr const char *kDecompClass = "decomposition";
inline constexpr keel::f64 kDoubleEps = 2.2204460492503131e-16;
inline constexpr keel::f64 kSingleEps = 1.1920928955078125e-7;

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

inline const char *kindName(DecompKind k) noexcept
{
    switch (k) {
    case DecompKind::LU:                 return "lu";
    case DecompKind::Chol:               return "chol";
    case DecompKind::LDL:                return "ldl";
    case DecompKind::QR:                 return "qr";
    case DecompKind::COD:                return "cod";
    case DecompKind::Triangular:         return "triangular";
    case DecompKind::PermutedTriangular: return "permutedTriangular";
    case DecompKind::Banded:             return "banded";
    case DecompKind::Hessenberg:         return "hessenberg";
    case DecompKind::Diagonal:           return "diagonal";
    }
    return "lu";
}

inline bool asciiEqualNoCase(keel::StringRef a, keel::StringRef b) noexcept
{
    if (a.size() != b.size())
        return false;
    for (keel::usize i = 0; i < a.size(); ++i) {
        if (keel::to_ascii_lower(a[i]) != keel::to_ascii_lower(b[i]))
            return false;
    }
    return true;
}

template <typename T>
inline constexpr bool kIsComplex = false;

template <>
inline constexpr bool kIsComplex<keel::c64> = true;

inline keel::Allocator *ctxAllocator(CallContext &ctx) noexcept
{
    return ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
}

template <typename T>
inline keel::f64 elemAbs(T v) noexcept
{
    return keel::abs(v);
}

template <typename T>
inline T elemConj(T v) noexcept
{
    if constexpr (kIsComplex<T>)
        return keel::conj(v);
    else
        return v;
}

template <typename T>
inline bool elemIsZero(T v) noexcept
{
    if constexpr (kIsComplex<T>)
        return v.real() == 0.0 && v.imag() == 0.0;
    else
        return v == 0.0;
}

template <typename T>
inline bool elemIsNaN(T v) noexcept
{
    if constexpr (kIsComplex<T>)
        return keel::is_nan(v.real()) || keel::is_nan(v.imag());
    else
        return keel::is_nan(v);
}

template <typename T>
inline bool elemIsFinite(T v) noexcept
{
    if constexpr (kIsComplex<T>)
        return keel::is_finite(v.real()) && keel::is_finite(v.imag());
    else
        return keel::is_finite(v);
}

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

    keel::f64 rcondVal = keel::Limits<keel::f64>::infinity();
    keel::f64 rankTol = 0.0;
    keel::usize numRank = 0;
};

struct DecompositionPayload final : NativePayload {
    keel::Arc<const DecompositionFactors> factors;
    bool isConjTrans = false;
    keel::c64 scaleFactor{1.0, 0.0};
    bool scaleIsComplex = false;
    bool checkCondition = true;

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = alloc ? alloc : keel::default_allocator();
        auto cp = keel::make_arc_in<DecompositionPayload>(a);
        cp->factors = factors;
        cp->isConjTrans = isConjTrans;
        cp->scaleFactor = scaleFactor;
        cp->scaleIsComplex = scaleIsComplex;
        cp->checkCondition = checkCondition;
        return cp;
    }
};

inline const DecompositionPayload &requireDecompConst(const Value &v, const char *caller)
{
    if (v.isObject() && v.objectClassNameRef() == kDecompClass) {
        if (const auto *st = v.objectStateConst(); st && st->native) {
            if (const auto *p = dynamic_cast<const DecompositionPayload *>(st->native.get()))
                return *p;
        }
    }
    auto msg = keel::format("{}: invalid decomposition object", caller);
    throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidObject");
}

inline DecompositionPayload &requireDecompMut(Value &v, const char *caller)
{
    if (v.isObject() && v.objectClassNameRef() == kDecompClass) {
        if (auto *st = v.objectStateMut(); st && st->native) {
            if (auto *p = dynamic_cast<DecompositionPayload *>(st->native.get()))
                return *p;
        }
    }
    auto msg = keel::format("{}: invalid decomposition object", caller);
    throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidObject");
}

inline bool isDecompObject(const Value &v) noexcept
{
    return v.isObject() && v.objectClassNameRef() == kDecompClass;
}

inline Value makeDecompValue(keel::Arc<DecompositionPayload> payload, keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object(kDecompClass, keel::move(st), /*isHandle=*/false, a);
}

inline Value cloneWithChanges(const DecompositionPayload &src,
                       bool isConjTrans,
                       keel::c64 scaleFactor,
                       bool scaleIsComplex,
                       bool checkCondition,
                       keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto p = keel::make_arc_in<DecompositionPayload>(a);
    p->factors = src.factors;
    p->isConjTrans = isConjTrans;
    p->scaleFactor = scaleFactor;
    p->scaleIsComplex = scaleIsComplex;
    p->checkCondition = checkCondition;
    return makeDecompValue(keel::move(p), a);
}

inline bool isIllConditionedFactors(const DecompositionFactors &f) noexcept
{
    if (f.hasRank) {
        const keel::usize k = keel::min(f.rows, f.cols);
        return k > 0 && f.numRank < k;
    }
    if (f.rows == 0 || f.cols == 0)
        return false;
    if (f.isSingular)
        return true;
    const keel::f64 eps = f.isSingle ? kSingleEps : kDoubleEps;
    return keel::is_nan(f.rcondVal) || f.rcondVal < eps;
}

// ---------------------------------------------------------------------------
// Structure predicates on column-major buffers
// ---------------------------------------------------------------------------

template <typename T>
bool isUpperTriBuf(const T *A, keel::usize n) noexcept
{
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = j + 1; i < n; ++i) {
            if (!elemIsZero(A[i + j * n]))
                return false;
        }
    }
    return true;
}

template <typename T>
bool isLowerTriBuf(const T *A, keel::usize n) noexcept
{
    for (keel::usize j = 1; j < n; ++j) {
        for (keel::usize i = 0; i < j; ++i) {
            if (!elemIsZero(A[i + j * n]))
                return false;
        }
    }
    return true;
}

template <typename T>
bool isDiagonalBuf(const T *A, keel::usize n) noexcept
{
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = 0; i < n; ++i) {
            if (i != j && !elemIsZero(A[i + j * n]))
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
            if (!elemIsZero(A[i + j * n]))
                return false;
        }
    }
    return true;
}

template <typename T>
bool isHermitianBuf(const T *A, keel::usize n) noexcept
{
    for (keel::usize j = 0; j < n; ++j) {
        if constexpr (kIsComplex<T>) {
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

} // namespace decomp_impl
} // namespace numkit::linalg::detail
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
