#include "decomposition_factors.hpp"

#include <keel/arena.h>

namespace numkit::linalg::detail {
using namespace decomp_impl;
namespace {

inline constexpr const char *kDecompClass = "decomposition";

const char *kindName(DecompKind k) noexcept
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

keel::Allocator *ctxAllocator(CallContext &ctx) noexcept
{
    return ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
}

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

const DecompositionPayload &requireDecompConst(const Value &v, const char *caller)
{
    if (v.isObject() && v.objectClassNameRef() == kDecompClass) {
        if (const auto *st = v.objectStateConst(); st && st->native)
            return *static_cast<const DecompositionPayload *>(st->native.get());
    }
    auto msg = keel::format("{}: invalid decomposition object", caller);
    throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidObject");
}

DecompositionPayload &requireDecompMut(Value &v, const char *caller)
{
    if (v.isObject() && v.objectClassNameRef() == kDecompClass) {
        if (auto *st = v.objectStateMut(); st && st->native)
            return *static_cast<DecompositionPayload *>(st->native.get());
    }
    auto msg = keel::format("{}: invalid decomposition object", caller);
    throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidObject");
}

bool isDecompObject(const Value &v) noexcept
{
    return v.isObject() && v.objectClassNameRef() == kDecompClass;
}

Value makeDecompValue(keel::Arc<DecompositionPayload> payload, keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object(kDecompClass, keel::move(st), /*isHandle=*/false, a);
}

Value cloneWithChanges(const DecompositionPayload &src,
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

bool isIllConditionedFactors(const DecompositionFactors &f) noexcept
{
    if (f.hasRank) {
        const keel::usize k = keel::min(f.rows, f.cols);
        return k > 0 && f.numRank < k;
    }
    if (f.rows == 0 || f.cols == 0)
        return false;
    if (f.isSingular)
        return true;
    const keel::f64 eps = f.isSingle
        ? keel::as<keel::f64>(keel::Limits<keel::f32>::kEpsilon)
        : keel::Limits<keel::f64>::kEpsilon;
    return keel::is_nan(f.rcondVal) || f.rcondVal < eps;
}

// ---------------------------------------------------------------------------
// Constructor argument parsing
// ---------------------------------------------------------------------------

bool tryParseDecompType(keel::StringRef s, DecompKind &outKind, bool &isAuto) noexcept
{
    isAuto = false;
    if (s.equals_ignore_ascii_case("auto"))               { isAuto = true; return true; }
    if (s.equals_ignore_ascii_case("lu"))                 { outKind = DecompKind::LU; return true; }
    if (s.equals_ignore_ascii_case("chol"))               { outKind = DecompKind::Chol; return true; }
    if (s.equals_ignore_ascii_case("ldl"))                { outKind = DecompKind::LDL; return true; }
    if (s.equals_ignore_ascii_case("qr"))                 { outKind = DecompKind::QR; return true; }
    if (s.equals_ignore_ascii_case("cod"))                { outKind = DecompKind::COD; return true; }
    if (s.equals_ignore_ascii_case("triangular"))         { outKind = DecompKind::Triangular; return true; }
    if (s.equals_ignore_ascii_case("permutedTriangular")) { outKind = DecompKind::PermutedTriangular; return true; }
    if (s.equals_ignore_ascii_case("banded"))             { outKind = DecompKind::Banded; return true; }
    if (s.equals_ignore_ascii_case("hessenberg"))         { outKind = DecompKind::Hessenberg; return true; }
    if (s.equals_ignore_ascii_case("diagonal"))           { outKind = DecompKind::Diagonal; return true; }
    return false;
}

bool isKnownOptionName(keel::StringRef s) noexcept
{
    return s.is_one_of_ignore_ascii_case({
        "CheckCondition", "RankTolerance", "BandDensity",
        "LDLPivotTolerance", "LUPivotTolerance"});
}

bool extractLogicalScalar(const Value &v, const char *optName, const char *caller)
{
    if (v.numel() != 1) {
        auto msg = keel::format("{}: '{}' must be a scalar logical value", caller, optName);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
    }
    if (v.isLogical())
        return v.logicalData()[0] != 0;
    if (v.isNumeric() && !v.isComplex()) {
        const keel::f64 x = v.toScalar();
        if (keel::is_nan(x)) {
            auto msg = keel::format("{}: '{}' must not be NaN", caller, optName);
            throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
        }
        return x != 0.0;
    }
    auto msg = keel::format("{}: '{}' must be a scalar logical value", caller, optName);
    throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
}

keel::f64 extractRealScalarOption(const Value &v, const char *optName,
                                  keel::f64 lo, keel::f64 hi, const char *caller)
{
    if (v.numel() != 1 || !v.isNumeric() || v.isComplex()) {
        auto msg = keel::format("{}: '{}' must be a real numeric scalar", caller, optName);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
    }
    const keel::f64 x = v.toScalar();
    if (keel::is_nan(x) || x < lo || x > hi) {
        auto msg = keel::format("{}: '{}' out of valid range", caller, optName);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
    }
    return x;
}

Value constructDecomposition(keel::ArrayRef<Value> args, CallContext &ctx)
{
    keel::Allocator *mr = ctxAllocator(ctx);
    if (args.empty()) {
        auto f = buildFactorsTyped<keel::f64>(nullptr, 0, 0, /*isSingle=*/false,
                                              DecompKind::Triangular, TriFlag::None,
                                              /*hasUserRankTol=*/false, 0.0, mr);
        auto p = keel::make_arc_in<DecompositionPayload>(mr);
        p->factors = keel::move(f);
        return makeDecompValue(keel::move(p), mr);
    }

    const Value &A = args[0];
    const ValueType vt = A.type();
    if ((vt != ValueType::DOUBLE && vt != ValueType::SINGLE && vt != ValueType::COMPLEX)
        || A.dims().ndim() > 2) {
        throw Error("decomposition: first input A must be a 2-D floating-point (double or single) matrix",
                    0, 0, "decomposition", "", "numkit:decomposition:InvalidA");
    }

    const keel::usize m = A.dims().rows();
    const keel::usize n = A.dims().cols();
    const bool isSingle = (vt == ValueType::SINGLE);
    const bool isComplex = (vt == ValueType::COMPLEX);

    bool isAuto = true;
    DecompKind kind = DecompKind::LU;
    TriFlag triFlag = TriFlag::None;
    bool checkCondition = true;
    bool hasUserRankTol = false;
    keel::f64 userRankTol = 0.0;

    keel::usize idx = 1;
    if (idx < args.size()) {
        if (!args[idx].isText()) {
            throw Error("decomposition: optional arguments must be type/flag text or Name-Value pairs",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidOption");
        }
        const keel::String s1 = args[idx].toString();
        if (tryParseDecompType(s1, kind, isAuto)) {
            ++idx;
            if (idx < args.size() && args[idx].isText()) {
                const keel::String s2 = args[idx].toString();
                if (s2.is_one_of_ignore_ascii_case({"upper", "lower"})) {
                    if (isAuto || (kind != DecompKind::Triangular && kind != DecompKind::Chol && kind != DecompKind::LDL)) {
                        auto msg = keel::format(
                            "decomposition: '{}' flag is only supported for 'triangular', 'chol', or 'ldl'",
                            s2);
                        throw Error(msg.c_str(), 0, 0, "decomposition", "",
                                    "numkit:decomposition:unrecognizedStringChoice");
                    }
                    triFlag = s2.equals_ignore_ascii_case("upper") ? TriFlag::Upper : TriFlag::Lower;
                    ++idx;
                }
            }
        } else if (!isKnownOptionName(s1)) {
            auto msg = keel::format("decomposition: unrecognized decomposition type or option '{}'", s1);
            throw Error(msg.c_str(), 0, 0, "decomposition", "",
                        "numkit:decomposition:unrecognizedStringChoice");
        }
    }

    if ((args.size() - idx) % 2 != 0) {
        throw Error("decomposition: Name-Value arguments must appear in pairs",
                    0, 0, "decomposition", "", "numkit:decomposition:invalidNameValue");
    }

    for (; idx < args.size(); idx += 2) {
        if (!args[idx].isText()) {
            throw Error("decomposition: Name-Value parameter name must be text",
                        0, 0, "decomposition", "", "numkit:decomposition:invalidNameValue");
        }
        const keel::String name = args[idx].toString();
        const Value &val = args[idx + 1];
        if (name.equals_ignore_ascii_case("CheckCondition")) {
            checkCondition = extractLogicalScalar(val, "CheckCondition", "decomposition");
        } else if (name.equals_ignore_ascii_case("RankTolerance")) {
            userRankTol = extractRealScalarOption(val, "RankTolerance", 0.0,
                                                  keel::kInf, "decomposition");
            hasUserRankTol = true;
        } else if (name.equals_ignore_ascii_case("BandDensity")) {
            (void)extractRealScalarOption(val, "BandDensity", 0.0, 1.0, "decomposition");
        } else if (name.equals_ignore_ascii_case("LDLPivotTolerance")) {
            (void)extractRealScalarOption(val, "LDLPivotTolerance", 0.0, 0.5, "decomposition");
        } else if (name.equals_ignore_ascii_case("LUPivotTolerance")) {
            (void)extractRealScalarOption(val, "LUPivotTolerance", 0.0, 1.0, "decomposition");
        } else {
            auto msg = keel::format("decomposition: unknown parameter '{}'", name);
            throw Error(msg.c_str(), 0, 0, "decomposition", "", "numkit:decomposition:unknownParameter");
        }
    }

    // Resolve 'auto' type based on matrix shape & structure.
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (isComplex) {
        const keel::c64 *data = A.complexData();
        if (isAuto) {
            if (m != n) {
                kind = DecompKind::QR;
            } else if (m == 0 || isUpperTriBuf(data, n) || isLowerTriBuf(data, n)) {
                kind = DecompKind::Triangular;
            } else {
                kind = DecompKind::LU;
            }
        }
        auto f = buildFactorsTyped<keel::c64>(data, m, n, isSingle, kind, triFlag,
                                              hasUserRankTol, userRankTol, mr);
        auto p = keel::make_arc_in<DecompositionPayload>(mr);
        p->factors = keel::move(f);
        p->checkCondition = checkCondition;
        return makeDecompValue(keel::move(p), mr);
    }

    const keel::f64 *realPtr = nullptr;
    keel::Array<keel::f64> widened(scratch.allocator());
    if (vt == ValueType::DOUBLE) {
        realPtr = A.doubleData();
    } else {
        // SINGLE -> widen to f64 for computation.
        widened.resize(m * n);
        const keel::f32 *sp = A.singleData();
        for (keel::usize i = 0; i < m * n; ++i)
            widened[i] = keel::as<keel::f64>(sp[i]);
        realPtr = widened.data();
    }

    if (isAuto) {
        if (m != n) {
            kind = DecompKind::QR;
        } else if (m == 0 || isUpperTriBuf(realPtr, n) || isLowerTriBuf(realPtr, n)) {
            kind = DecompKind::Triangular;
        } else {
            kind = DecompKind::LU;
        }
    }

    auto f = buildFactorsTyped<keel::f64>(realPtr, m, n, isSingle, kind, triFlag,
                                          hasUserRankTol, userRankTol, mr);
    auto p = keel::make_arc_in<DecompositionPayload>(mr);
    p->factors = keel::move(f);
    p->checkCondition = checkCondition;
    return makeDecompValue(keel::move(p), mr);
}

// ---------------------------------------------------------------------------
// High-level solve drivers (mldivide / mrdivide)
// ---------------------------------------------------------------------------

void emitIllConditionedWarningIfNeeded(const DecompositionPayload &p, CallContext &ctx)
{
    if (!p.checkCondition || !ctx.engine)
        return;
    const auto &f = *p.factors;
    if (!isIllConditionedFactors(f))
        return;
    auto *eng = static_cast<Engine *>(ctx.engine);
    if (f.hasRank) {
        auto msg = keel::format("Rank deficient, rank = {}, tol = {:.6e}.", f.numRank, f.rankTol);
        eng->setLastWarn(msg, "numkit:decomposition:rankDeficientMatrix");
    } else {
        auto msg = keel::format("Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND = {:.6e}.",
                                f.rcondVal);
        eng->setLastWarn(msg, "numkit:decomposition:nearlySingularMatrix");
    }
}

// Solve op(A) * X = B (without applying ScaleFactor yet).
// B is (opRows x nrhs), returns X (opCols x nrhs) in raw buffer or Value.
Value solveRawValue(const DecompositionPayload &p, bool effectiveConjTrans,
                    const Value &B, bool wantComplex, bool wantSingle,
                    keel::Allocator *mr)
{
    const auto &f = *p.factors;
    const keel::usize opRows = effectiveConjTrans ? f.cols : f.rows;
    const keel::usize opCols = effectiveConjTrans ? f.rows : f.cols;
    const keel::usize nrhs = B.dims().cols();

    if (opCols == 0 || nrhs == 0) {
        const ValueType outType = wantComplex ? ValueType::COMPLEX
                                : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::matrix(opCols, nrhs, outType, mr);
    }
    if (opRows == 0) {
        const ValueType outType = wantComplex ? ValueType::COMPLEX
                                : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        Value out = Value::matrix(opCols, nrhs, outType, mr);
        if (outType == ValueType::COMPLEX) {
            keel::fill(out.complexDataMut(), out.complexDataMut() + opCols * nrhs, keel::c64(0.0, 0.0));
        } else if (outType == ValueType::SINGLE) {
            keel::fill(out.singleDataMut(), out.singleDataMut() + opCols * nrhs, keel::f32(0.0f));
        } else {
            keel::fill(out.doubleDataMut(), out.doubleDataMut() + opCols * nrhs, 0.0);
        }
        return out;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (!f.isComplex && !B.isComplex()) {
        // Real factors + real RHS.
        keel::Array<keel::f64> Bbuf(opRows * nrhs, scratch.allocator());
        B.copyAsDouble(Bbuf.as_mut_ref());
        keel::Array<keel::f64> Xbuf(opCols * nrhs, scratch.allocator());
        solveFactorsTyped<keel::f64>(f, effectiveConjTrans, Bbuf.data(), nrhs, Xbuf.data(), scratch.allocator());

        if (wantComplex) {
            Value out = Value::complexMatrix(opCols, nrhs, mr);
            keel::c64 *dst = out.complexDataMut();
            for (keel::usize i = 0; i < opCols * nrhs; ++i)
                dst[i] = keel::c64(Xbuf[i], 0.0);
            return out;
        }
        if (wantSingle) {
            Value out = Value::matrix(opCols, nrhs, ValueType::SINGLE, mr);
            keel::f32 *dst = out.singleDataMut();
            for (keel::usize i = 0; i < opCols * nrhs; ++i)
                dst[i] = keel::as<keel::f32>(Xbuf[i]);
            return out;
        }
        Value out = Value::matrix(opCols, nrhs, ValueType::DOUBLE, mr);
        keel::copy(Xbuf.begin(), Xbuf.end(), out.doubleDataMut());
        return out;
    }

    if (!f.isComplex && B.isComplex()) {
        // Real factors + complex RHS: solve real and imag parts separately with real factors!
        keel::Array<keel::f64> Bre(opRows * nrhs, scratch.allocator());
        keel::Array<keel::f64> Bim(opRows * nrhs, scratch.allocator());
        const keel::c64 *bp = B.complexData();
        for (keel::usize i = 0; i < opRows * nrhs; ++i) {
            Bre[i] = bp[i].real();
            Bim[i] = bp[i].imag();
        }
        keel::Array<keel::f64> Xre(opCols * nrhs, scratch.allocator());
        keel::Array<keel::f64> Xim(opCols * nrhs, scratch.allocator());
        solveFactorsTyped<keel::f64>(f, effectiveConjTrans, Bre.data(), nrhs, Xre.data(), scratch.allocator());
        solveFactorsTyped<keel::f64>(f, effectiveConjTrans, Bim.data(), nrhs, Xim.data(), scratch.allocator());

        Value out = Value::complexMatrix(opCols, nrhs, mr);
        keel::c64 *dst = out.complexDataMut();
        for (keel::usize i = 0; i < opCols * nrhs; ++i)
            dst[i] = keel::c64(Xre[i], Xim[i]);
        return out;
    }

    // Complex factors (with real or complex RHS).
    keel::Array<keel::c64> Bbuf(opRows * nrhs, scratch.allocator());
    B.copyAsComplex(Bbuf.as_mut_ref());
    Value out = Value::complexMatrix(opCols, nrhs, mr);
    solveFactorsTyped<keel::c64>(f, effectiveConjTrans, Bbuf.data(), nrhs,
                                 out.complexDataMut(), scratch.allocator());
    return out;
}

void applyInverseScaleInPlace(Value &X, keel::c64 alpha, bool alphaIsComplex, bool wantSingle)
{
    if (!alphaIsComplex && alpha.real() == 1.0)
        return;
    const keel::usize n = X.numel();
    if (n == 0)
        return;
    if (X.isComplex()) {
        keel::c64 *p = X.complexDataMut();
        for (keel::usize i = 0; i < n; ++i)
            p[i] = p[i] / alpha;
        return;
    }
    if (wantSingle && X.type() == ValueType::SINGLE) {
        keel::f32 *p = X.singleDataMut();
        const keel::f64 a = alpha.real();
        for (keel::usize i = 0; i < n; ++i)
            p[i] = keel::as<keel::f32>(keel::as<keel::f64>(p[i]) / a);
        return;
    }
    keel::f64 *p = X.doubleDataMut();
    const keel::f64 a = alpha.real();
    for (keel::usize i = 0; i < n; ++i)
        p[i] /= a;
}

Value conjTransposeMatrix(const Value &M, keel::Allocator *mr)
{
    const keel::usize r = M.dims().rows();
    const keel::usize c = M.dims().cols();
    if (M.isComplex()) {
        Value out = Value::complexMatrix(c, r, mr);
        const keel::c64 *src = M.complexData();
        keel::c64 *dst = out.complexDataMut();
        for (keel::usize j = 0; j < c; ++j) {
            for (keel::usize i = 0; i < r; ++i)
                dst[j + i * c] = keel::conj(src[i + j * r]);
        }
        return out;
    }
    if (M.type() == ValueType::SINGLE) {
        Value out = Value::matrix(c, r, ValueType::SINGLE, mr);
        const keel::f32 *src = M.singleData();
        keel::f32 *dst = out.singleDataMut();
        for (keel::usize j = 0; j < c; ++j) {
            for (keel::usize i = 0; i < r; ++i)
                dst[j + i * c] = src[i + j * r];
        }
        return out;
    }
    Value out = Value::matrix(c, r, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto src = M.viewDouble(scratch);
    for (keel::usize j = 0; j < c; ++j) {
        for (keel::usize i = 0; i < r; ++i)
            dst[j + i * c] = src[i + j * r];
    }
    return out;
}

void validateRhsMatrix(const Value &B, const char *caller)
{
    if (isDecompObject(B)) {
        auto msg = keel::format("{}: cannot divide a decomposition by another decomposition", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidSolve");
    }
    if (!B.isNumeric() && !B.isLogical()) {
        auto msg = keel::format("{}: matrix operand must be numeric or logical", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidRHS");
    }
    if (B.dims().ndim() > 2) {
        auto msg = keel::format("{}: matrix operand must be 2-D", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:Not2D");
    }
}

void extractScaleScalar(const Value &s, keel::c64 &valOut, bool &isComplexOut,
                        const char *caller, const char *errId)
{
    if (isDecompObject(s) || (!s.isNumeric() && !s.isLogical()) || s.numel() != 1) {
        auto msg = keel::format("{}: decomposition scaling requires a numeric scalar", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", errId);
    }
    valOut = s.toComplexScalar();
    isComplexOut = s.isComplex() && (valOut.imag() != 0.0);
}

Value doMldivide(const Value &lhs, const Value &rhs, CallContext &ctx)
{
    if (!isDecompObject(lhs)) {
        throw Error("mldivide: left operand must be a decomposition object",
                    0, 0, "mldivide", "", "numkit:decomposition:InvalidSolve");
    }
    validateRhsMatrix(rhs, "mldivide");
    const auto &p = requireDecompConst(lhs, "mldivide");
    const auto &f = *p.factors;

    if (f.kind == DecompKind::QR && p.isConjTrans) {
        throw Error("mldivide: backslash is not supported for conjugate-transposed 'qr' decomposition; use 'cod' or construct decomposition of the transposed matrix",
                    0, 0, "mldivide", "", "numkit:decomposition:QRmldivideTransp");
    }

    const keel::usize opRows = p.isConjTrans ? f.cols : f.rows;
    if (rhs.dims().rows() != opRows) {
        auto msg = keel::format("mldivide: matrix dimensions must agree (expected {} rows, got {})",
                                opRows, rhs.dims().rows());
        throw Error(msg.c_str(), 0, 0, "mldivide", "", "numkit:decomposition:DimMismatch");
    }

    emitIllConditionedWarningIfNeeded(p, ctx);

    const bool wantComplex = f.isComplex || p.scaleIsComplex || rhs.isComplex();
    const bool wantSingle = !wantComplex && (f.isSingle || rhs.type() == ValueType::SINGLE);
    Value X = solveRawValue(p, p.isConjTrans, rhs, wantComplex, wantSingle, ctxAllocator(ctx));
    const keel::c64 alpha = p.isConjTrans ? keel::conj(p.scaleFactor) : p.scaleFactor;
    applyInverseScaleInPlace(X, alpha, p.scaleIsComplex, wantSingle);
    return X;
}

Value doMrdivide(const Value &lhs, const Value &rhs, CallContext &ctx)
{
    keel::Allocator *mr = ctxAllocator(ctx);
    if (isDecompObject(lhs)) {
        // d / scalar
        const auto &p = requireDecompConst(lhs, "mrdivide");
        keel::c64 s{1.0, 0.0};
        bool sCpx = false;
        extractScaleScalar(rhs, s, sCpx, "mrdivide", "numkit:decomposition:InvalidDiv");
        const keel::c64 ns = p.scaleFactor / s;
        return cloneWithChanges(p, p.isConjTrans, ns, (ns.imag() != 0.0), p.checkCondition, mr);
    }

    // B / d: solve X * (alpha * op(A)) = B  <=>  op(A)' * Y = B', X = Y' / alpha
    validateRhsMatrix(lhs, "mrdivide");
    const auto &p = requireDecompConst(rhs, "mrdivide");
    const auto &f = *p.factors;

    if (f.kind == DecompKind::QR && !p.isConjTrans) {
        throw Error("mrdivide: forward slash is supported only for transposed 'qr' decomposition; use 'cod' or construct decomposition of the transposed matrix",
                    0, 0, "mrdivide", "", "numkit:decomposition:QRmrdivideTransp");
    }

    const keel::usize opCols = p.isConjTrans ? f.rows : f.cols;
    if (lhs.dims().cols() != opCols) {
        auto msg = keel::format("mrdivide: matrix dimensions must agree (expected {} columns, got {})",
                                opCols, lhs.dims().cols());
        throw Error(msg.c_str(), 0, 0, "mrdivide", "", "numkit:decomposition:DimMismatch");
    }

    emitIllConditionedWarningIfNeeded(p, ctx);

    const bool wantComplex = f.isComplex || p.scaleIsComplex || lhs.isComplex();
    const bool wantSingle = !wantComplex && (f.isSingle || lhs.type() == ValueType::SINGLE);
    Value Bh = conjTransposeMatrix(lhs, mr);
    Value Y = solveRawValue(p, !p.isConjTrans, Bh, wantComplex, wantSingle, mr);
    Value X = conjTransposeMatrix(Y, mr);
    const keel::c64 alpha = p.isConjTrans ? keel::conj(p.scaleFactor) : p.scaleFactor;
    applyInverseScaleInPlace(X, alpha, p.scaleIsComplex, wantSingle);
    return X;
}

Value doScaleMul(const Value &lhs, const Value &rhs, const char *caller, CallContext &ctx)
{
    const bool lhsIsD = isDecompObject(lhs);
    const bool rhsIsD = isDecompObject(rhs);
    if (lhsIsD && rhsIsD) {
        auto msg = keel::format("{}: cannot multiply two decomposition objects", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidMult");
    }
    const Value &dVal = lhsIsD ? lhs : rhs;
    const Value &sVal = lhsIsD ? rhs : lhs;
    const auto &p = requireDecompConst(dVal, caller);
    keel::c64 s{1.0, 0.0};
    bool sCpx = false;
    extractScaleScalar(sVal, s, sCpx, caller, "numkit:decomposition:InvalidMult");
    const keel::c64 ns = p.scaleFactor * s;
    return cloneWithChanges(p, p.isConjTrans, ns, (ns.imag() != 0.0), p.checkCondition, ctxAllocator(ctx));
}

Value doRdivide(const Value &lhs, const Value &rhs, CallContext &ctx)
{
    if (!isDecompObject(lhs)) {
        throw Error("rdivide: element-wise division requires decomposition on the left and a scalar on the right",
                    0, 0, "rdivide", "", "numkit:decomposition:InvalidDiv");
    }
    const auto &p = requireDecompConst(lhs, "rdivide");
    keel::c64 s{1.0, 0.0};
    bool sCpx = false;
    extractScaleScalar(rhs, s, sCpx, "rdivide", "numkit:decomposition:InvalidDiv");
    const keel::c64 ns = p.scaleFactor / s;
    return cloneWithChanges(p, p.isConjTrans, ns, (ns.imag() != 0.0), p.checkCondition, ctxAllocator(ctx));
}

Value doLdivide(const Value &lhs, const Value &rhs, CallContext &ctx)
{
    if (!isDecompObject(rhs)) {
        throw Error("ldivide: element-wise left division requires a scalar on the left and decomposition on the right",
                    0, 0, "ldivide", "", "numkit:decomposition:InvalidDiv");
    }
    const auto &p = requireDecompConst(rhs, "ldivide");
    keel::c64 s{1.0, 0.0};
    bool sCpx = false;
    extractScaleScalar(lhs, s, sCpx, "ldivide", "numkit:decomposition:InvalidDiv");
    const keel::c64 ns = p.scaleFactor / s;
    return cloneWithChanges(p, p.isConjTrans, ns, (ns.imag() != 0.0), p.checkCondition, ctxAllocator(ctx));
}

// ---------------------------------------------------------------------------
// Property accessors & display
// ---------------------------------------------------------------------------

Value makeScaleFactorValue(const DecompositionPayload &p, keel::Allocator *mr)
{
    if (p.scaleIsComplex)
        return Value::complexScalar(p.scaleFactor, mr);
    if (p.factors->isSingle) {
        Value out = Value::matrix(1, 1, ValueType::SINGLE, mr);
        out.singleDataMut()[0] = keel::as<keel::f32>(p.scaleFactor.real());
        return out;
    }
    return Value::scalar(p.scaleFactor.real(), mr);
}

bool propGetDecomp(const Value &self, keel::StringRef name, Value &out, CallContext &ctx)
{
    const auto &p = requireDecompConst(self, "decomposition");
    const auto &f = *p.factors;
    keel::Allocator *mr = ctxAllocator(ctx);

    if (name == "Type") {
        out = Value::fromString(kindName(f.kind), mr);
        return true;
    }
    if (name == "ScaleFactor") {
        out = makeScaleFactorValue(p, mr);
        return true;
    }
    if (name == "IsSparse") {
        out = Value::logicalScalar(false, mr);
        return true;
    }
    if (name == "IsReal") {
        out = Value::logicalScalar(!f.isComplex, mr);
        return true;
    }
    if (name == "MatrixSize") {
        Value sz = Value::matrix(1, 2, ValueType::DOUBLE, mr);
        sz.doubleDataMut()[0] = keel::as<keel::f64>(f.rows);
        sz.doubleDataMut()[1] = keel::as<keel::f64>(f.cols);
        out = keel::move(sz);
        return true;
    }
    if (name == "IsConjugateTransposed") {
        out = Value::logicalScalar(p.isConjTrans, mr);
        return true;
    }
    if (name == "Datatype") {
        out = Value::fromString(f.isSingle ? "single" : "double", mr);
        return true;
    }
    if (name == "CheckCondition") {
        out = Value::logicalScalar(p.checkCondition, mr);
        return true;
    }
    return false;
}

bool propSetDecomp(Value &self, keel::StringRef name, const Value &val, CallContext &ctx)
{
    (void)ctx;
    if (name == "CheckCondition") {
        const bool b = extractLogicalScalar(val, "CheckCondition", "decomposition");
        auto &p = requireDecompMut(self, "decomposition");
        p.checkCondition = b;
        return true;
    }
    if (name == "Type" || name == "ScaleFactor" || name == "IsSparse" || name == "IsReal"
        || name == "MatrixSize" || name == "IsConjugateTransposed" || name == "Datatype") {
        auto msg = keel::format("You cannot set the read-only property '{}' of decomposition.", name);
        throw Error(msg.c_str(), 0, 0, "decomposition", "", "numkit:decomposition:ReadOnlyProperty");
    }
    return false;
}

keel::String dispDecomp(const Value &self)
{
    if (self.objectCount() != 1)
        return {};
    const auto &p = requireDecompConst(self, "decomposition");
    const auto &f = *p.factors;
    keel::String scaleStr = p.scaleIsComplex
        ? keel::format("{:.6g}{:+.6g}i", p.scaleFactor.real(), p.scaleFactor.imag())
        : keel::format("{:.6g}", p.scaleFactor.real());
    return keel::format(
        "  decomposition with properties:\n\n"
        "                     Type: '{}'\n"
        "              ScaleFactor: {}\n"
        "                 IsSparse: 0\n"
        "                   IsReal: {}\n"
        "               MatrixSize: [{} {}]\n"
        "    IsConjugateTransposed: {}\n"
        "                 Datatype: '{}'\n"
        "           CheckCondition: {}\n",
        kindName(f.kind),
        scaleStr,
        f.isComplex ? 0 : 1,
        f.rows, f.cols,
        p.isConjTrans ? 1 : 0,
        f.isSingle ? "single" : "double",
        p.checkCondition ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Methods: rcond, rank, isIllConditioned, unary/binary operator methods
// ---------------------------------------------------------------------------

void methodRcond(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)nargout;
    argcheck::checkNargin(args.size(), 0, 0, "rcond");
    const auto &p = requireDecompConst(self, "rcond");
    const auto &f = *p.factors;
    if (!f.hasRcond) {
        auto msg = keel::format("rcond: reciprocal condition number is not supported for decomposition type '{}'",
                                kindName(f.kind));
        throw Error(msg.c_str(), 0, 0, "rcond", "", "numkit:decomposition:RcondNotSupported");
    }
    keel::Allocator *mr = ctxAllocator(ctx);
    if (f.isSingle) {
        Value out = Value::matrix(1, 1, ValueType::SINGLE, mr);
        out.singleDataMut()[0] = keel::as<keel::f32>(f.rcondVal);
        outs[0] = keel::move(out);
    } else {
        outs[0] = Value::scalar(f.rcondVal, mr);
    }
}

void methodRank(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)nargout;
    argcheck::checkNargin(args.size(), 0, 0, "rank");
    const auto &p = requireDecompConst(self, "rank");
    const auto &f = *p.factors;
    if (!f.hasRank) {
        auto msg = keel::format("rank: numerical rank is not supported for decomposition type '{}' (supported for 'qr' and 'cod')",
                                kindName(f.kind));
        throw Error(msg.c_str(), 0, 0, "rank", "", "numkit:decomposition:RankNotSupported");
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(f.numRank), ctxAllocator(ctx));
}

void methodIsIllConditioned(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                            keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)nargout;
    argcheck::checkNargin(args.size(), 0, 0, "isIllConditioned");
    const auto &p = requireDecompConst(self, "isIllConditioned");
    outs[0] = Value::logicalScalar(isIllConditionedFactors(*p.factors), ctxAllocator(ctx));
}

void opCtranspose(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                  keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)nargout;
    argcheck::checkNargin(args.size(), 0, 0, "ctranspose");
    const auto &p = requireDecompConst(self, "ctranspose");
    outs[0] = cloneWithChanges(p, !p.isConjTrans, p.scaleFactor, p.scaleIsComplex,
                               p.checkCondition, ctxAllocator(ctx));
}

void opTranspose(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)self;
    (void)args;
    (void)nargout;
    (void)outs;
    (void)ctx;
    throw Error("Transpose operator .' not supported for decomposition. Use the complex conjugate transpose operator ' instead.",
                0, 0, "transpose", "", "numkit:decomposition:TransposeNotSupported");
}

void opUminus(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
              keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)nargout;
    argcheck::checkNargin(args.size(), 0, 0, "uminus");
    const auto &p = requireDecompConst(self, "uminus");
    const keel::c64 ns(-p.scaleFactor.real(), -p.scaleFactor.imag());
    outs[0] = cloneWithChanges(p, p.isConjTrans, ns, p.scaleIsComplex,
                               p.checkCondition, ctxAllocator(ctx));
}

void opUplus(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
             keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)nargout;
    argcheck::checkNargin(args.size(), 0, 0, "uplus");
    const auto &p = requireDecompConst(self, "uplus");
    outs[0] = cloneWithChanges(p, p.isConjTrans, p.scaleFactor, p.scaleIsComplex,
                               p.checkCondition, ctxAllocator(ctx));
}

} // anonymous namespace

void register_decomposition(Engine &engine)
{
    BuiltinClass cls;
    cls.name = keel::String(kDecompClass);
    cls.isHandle = false;
    cls.isSealed = true;
    cls.construct = &constructDecomposition;
    cls.propGet = &propGetDecomp;
    cls.propSet = &propSetDecomp;
    cls.dispText = &dispDecomp;

    const char *kProps[] = {
        "Type",
        "ScaleFactor",
        "IsSparse",
        "IsReal",
        "MatrixSize",
        "IsConjugateTransposed",
        "Datatype",
        "CheckCondition",
    };
    for (const char *pn : kProps) {
        cls.propNames.push_back(keel::String(pn));
        PropMeta pm;
        pm.name = keel::String(pn);
        pm.getAccess = keel::String("public");
        pm.setAccess = keel::String((keel::StringRef(pn) == "CheckCondition") ? "public" : "private");
        cls.propMeta.push_back(keel::move(pm));
    }

    // Operators (`cls.ops` receives binary operands as args[0]=lhs, args[1]=rhs; unary as self).
    cls.ops.put(keel::String("mldivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)self; (void)nargout;
            argcheck::checkNargin(args.size(), 2, 2, "mldivide");
            outs[0] = doMldivide(args[0], args[1], ctx);
        });
    cls.ops.put(keel::String("mrdivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)self; (void)nargout;
            argcheck::checkNargin(args.size(), 2, 2, "mrdivide");
            outs[0] = doMrdivide(args[0], args[1], ctx);
        });
    cls.ops.put(keel::String("mtimes"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)self; (void)nargout;
            argcheck::checkNargin(args.size(), 2, 2, "mtimes");
            outs[0] = doScaleMul(args[0], args[1], "mtimes", ctx);
        });
    cls.ops.put(keel::String("times"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)self; (void)nargout;
            argcheck::checkNargin(args.size(), 2, 2, "times");
            outs[0] = doScaleMul(args[0], args[1], "times", ctx);
        });
    cls.ops.put(keel::String("rdivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)self; (void)nargout;
            argcheck::checkNargin(args.size(), 2, 2, "rdivide");
            outs[0] = doRdivide(args[0], args[1], ctx);
        });
    cls.ops.put(keel::String("ldivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)self; (void)nargout;
            argcheck::checkNargin(args.size(), 2, 2, "ldivide");
            outs[0] = doLdivide(args[0], args[1], ctx);
        });
    cls.ops.put(keel::String("ctranspose"), &opCtranspose);
    cls.ops.put(keel::String("transpose"),  &opTranspose);
    cls.ops.put(keel::String("uminus"),     &opUminus);
    cls.ops.put(keel::String("uplus"),      &opUplus);

    // Methods (`cls.methods` receives `self` as arg 0, remaining args in `args`).
    cls.methods.put(keel::String("rcond"),            &methodRcond);
    cls.methods.put(keel::String("rank"),             &methodRank);
    cls.methods.put(keel::String("isIllConditioned"), &methodIsIllConditioned);
    cls.methods.put(keel::String("ctranspose"),       &opCtranspose);
    cls.methods.put(keel::String("transpose"),        &opTranspose);
    cls.methods.put(keel::String("uminus"),           &opUminus);
    cls.methods.put(keel::String("uplus"),            &opUplus);
    cls.methods.put(keel::String("mldivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)nargout;
            argcheck::checkNargin(args.size(), 1, 1, "mldivide");
            outs[0] = doMldivide(self, args[0], ctx);
        });
    cls.methods.put(keel::String("mrdivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)nargout;
            argcheck::checkNargin(args.size(), 1, 1, "mrdivide");
            outs[0] = doMrdivide(self, args[0], ctx);
        });
    cls.methods.put(keel::String("mtimes"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)nargout;
            argcheck::checkNargin(args.size(), 1, 1, "mtimes");
            outs[0] = doScaleMul(self, args[0], "mtimes", ctx);
        });
    cls.methods.put(keel::String("times"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)nargout;
            argcheck::checkNargin(args.size(), 1, 1, "times");
            outs[0] = doScaleMul(self, args[0], "times", ctx);
        });
    cls.methods.put(keel::String("rdivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)nargout;
            argcheck::checkNargin(args.size(), 1, 1, "rdivide");
            outs[0] = doRdivide(self, args[0], ctx);
        });
    cls.methods.put(keel::String("ldivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            (void)nargout;
            argcheck::checkNargin(args.size(), 1, 1, "ldivide");
            outs[0] = doLdivide(self, args[0], ctx);
        });

    const char *kMethods[] = {
        "rcond", "rank", "isIllConditioned",
        "mldivide", "mrdivide", "mtimes", "times", "rdivide", "ldivide",
        "ctranspose", "transpose", "uminus", "uplus",
    };
    for (const char *mn : kMethods) {
        MethodMeta mm;
        mm.name = keel::String(mn);
        cls.methodMeta.push_back(keel::move(mm));
    }

    engine.registerClass(keel::move(cls));
}

} // namespace numkit::linalg::detail
