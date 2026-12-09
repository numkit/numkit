#pragma once
// bundle/src/register/fusion/fused_rules.cpp
//
// Concrete element-wise fusion rules (idiom → ops kernel). This is the ONLY
// place that knows specific idioms; core stays domain-free (it just iterates
// the registered FusionRule list). Adding an idiom = an ops kernel + a rule
// here — core/VM/compiler are never touched.
//
// Rules:
//   clamp[_min_outer]  max(lo,min(hi,x)) / min(hi,max(lo,x)) → fusedAffineClamp[MinOuter]
//   affine_add  (a.*x) + b / b + (a.*x) → fusedAffine(x, a, +b)
//   affine_sub  (a.*x) - b            → fusedAffine(x, a, -b)
//   axpby_add   (a.*x) + (b.*y)       → fusedAxpby(x, a, y, +b)
//   axpby_sub   (a.*x) - (b.*y)       → fusedAxpby(x, a, y, -b)
//   (affine_add/sub also fuse the implicit-1 forms a.*x±y / x±b.*y → fusedAxpby
//    with coeff 1; negprod handles `leaf - prod`: x - b.*y and c - a.*x.)
//   shift_scale_mul  (x-c).*s / s.*(x-c) → fusedShiftScaleMul(x, c, s)
//   shift_scale_div  (x-c)./d           → fusedShiftScaleDiv(x, c, d)
//   affine_clamp[_min_outer]  max/min(.. <inner> ..) → fusedAffineClamp[MinOuter]
//   abs_affine  abs(<inner>)          → fusedAbsAffine
//   abs_diff    abs(x - y) / abs(x-c) → fusedAbsDiff / fusedAbsAffine
//   {sqrt,floor,ceil,fix,round}_affine  f(<inner>)  → fusedUnaryAffine
//     (fix=trunc, round=half-away via CopySign+Trunc — NOT Highway's round-even)
//   sq_affine   (<inner>).^2          → fusedSqAffine
//   sq_diff     (x-y).^2 / (x-c).^2   → fusedSqDiff / fusedSqAffine
// (<inner> = any affine spelling via matchInner: a.*x±b, a.*x, x±c, -x; sq/abs
//  skip ShiftSub since their _diff rule owns leaf-leaf subtract.)
//   sqrt_sumsq   sqrt(x.^2 + y.^2)   → fusedSqrtSumSq(x, y)
//   soft_threshold  sign(x).*max(0,abs(x)-t) → fusedSoftThreshold(x, t)
//   {exp,expm1,log,log2,log10,sin,cos,tan,tanh,sinh,cosh,atan,asinh,asin,acos,
//    acosh,atanh,log1p}_affine  f(<inner>) → fusedTransAffine. Complex-promoting f
//    decline on the offending range: log* on inner<0, log1p on <-1, acosh on <1,
//    {asin,acos,atanh} on |inner|>1 (per-op produces the complex result). tan
//    mirrors nk's TanVec + per-block 1e6 fallback (always-real).
//   {sqrt,floor,ceil,exp,…}_div  f(x./d) / f((x-c)./d) → fused{Unary,Trans}ShiftDiv
//     (div is a distinct rounding from scale*x+offset → dedicated kernels)
//   sq_div / abs_div / affine_clamp_div[_min_outer]  (<div-arg>).^2 / abs(...) /
//     max(lo,min(hi,(x-c)./d)) → fused{Sq,Abs,AffineClamp}ShiftDiv
//
// A small shared matcher layer (the `is*` helpers) does the AST inspection so
// each rule's match closure stays a few lines; the execute closures share the
// runtime type/shape guard via bindAffineProduct.

#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/optional.h>
#include <keel/thread_pool.h>
#include <keel/complex.h>
#include <keel/vmath.h>
#include <numkit/core/engine.hpp>
#include <numkit/core/fusion_rule.hpp>
#include <numkit/core/ast.hpp>
#include <numkit/value/value.hpp>
#include <keel/linalg/blas3.h>
#include <keel/vmath_fused.h>
#include <numkit/value/value_factory.hpp> // numkit::createLikeUninit

namespace numkit {

namespace fusion_detail {

// ---- shared matcher / guard infra --------------------------------------

// Below this many elements the per-op path is fine and the dispatch isn't
// worth it — decline (fall back). Correctness is unaffected either way.
inline constexpr keel::usize kFusionMinElems = 1024;

// A leaf whose re-evaluation is free and side-effect-free, so that a declined
// kernel can fall back to the normal per-op path without re-running effects.
inline bool isPureLeaf(const ASTNode *n) {
    switch (n->type) {
        case NodeType::IDENTIFIER:
        case NodeType::NUMBER_LITERAL:
        case NodeType::IMAG_LITERAL:
        case NodeType::BOOL_LITERAL:
            return true;
        case NodeType::MATRIX_LITERAL:
            return n->children.empty();
        case NodeType::FIELD_ACCESS:  // s.f / a.b.c over a pure root
            return !n->children.empty() && isPureLeaf(n->children[0].get());
        case NodeType::UNARY_OP:      // -leaf (negation is pure + exact)
            return n->strValue == "-" && !n->children.empty() &&
                   isPureLeaf(n->children[0].get());
        default:
            return false;
    }
}

// CALL whose callee is a bare identifier → return that name node, else null.
inline const ASTNode *calleeName(const ASTNode *node) {
    if (node->type != NodeType::CALL || node->children.empty()) return nullptr;
    const ASTNode *callee = node->children[0].get();
    return callee->type == NodeType::IDENTIFIER ? callee : nullptr;
}

// Pure scalar/array subexpression safe to pre-evaluate once into a register for FUSE_EWISE
// (leaves, pure arithmetic, x(:), local subscript x(1), and pure math/reduction builtins).
inline bool isPureScalarOrFusableSubexpr(const ASTNode *n, keel::i32 depth = 0) {
    if (!n || depth > 8) return false;
    if (isPureLeaf(n)) return true;
    if (n->type == NodeType::COLON_EXPR) {
        for (const auto &ch : n->children)
            if (!isPureScalarOrFusableSubexpr(ch.get(), depth + 1))
                return false;
        return true;
    }
    if (n->type == NodeType::UNARY_OP && n->children.size() == 1) {
        const auto &op = n->strValue;
        if (op == "-" || op == "+" || op == "'" || op == ".'")
            return isPureScalarOrFusableSubexpr(n->children[0].get(), depth + 1);
        return false;
    }
    if (n->type == NodeType::BINARY_OP && n->children.size() == 2) {
        const auto &op = n->strValue;
        if (op == "+" || op == "-" || op == "*" || op == ".*" || op == "/" || op == "./")
            return isPureScalarOrFusableSubexpr(n->children[0].get(), depth + 1)
                && isPureScalarOrFusableSubexpr(n->children[1].get(), depth + 1);
        return false;
    }
    if (n->type == NodeType::INDEX && !n->children.empty() &&
        n->children[0]->type == NodeType::IDENTIFIER) {
        for (keel::usize k = 1; k < n->children.size(); ++k)
            if (!isPureScalarOrFusableSubexpr(n->children[k].get(), depth + 1))
                return false;
        return true;
    }
    if (n->type == NodeType::CALL && !n->children.empty()) {
        if (n->children.size() == 2 && n->children[1]->type == NodeType::COLON_EXPR &&
            n->children[1]->children.empty())
            return isPureLeaf(n->children[0].get());
        const ASTNode *fn = calleeName(n);
        if (!fn) return false;
        const auto &s = fn->strValue;
        if (s == "max" || s == "min" || s == "abs" || s == "sqrt" ||
            s == "floor" || s == "ceil" || s == "fix" || s == "round" ||
            s == "sum" || s == "mean" || s == "numel" || s == "length" || s == "size" || s == "eps" ||
            s == "reshape" || s == "real" || s == "imag" || s == "conj" || s == "angle" ||
            s == "sin" || s == "cos" || s == "exp") {
            for (keel::usize k = 1; k < n->children.size(); ++k)
                if (!isPureScalarOrFusableSubexpr(n->children[k].get(), depth + 1))
                    return false;
            return true;
        }
        // Also permit `v(idx)` when `v` is a local variable (validated by compiler's isKnownSubtree!)
        // and all subscript args are pure leaves/colons.
        bool allIdxLeaf = (n->children.size() >= 2);
        for (keel::usize k = 1; k < n->children.size() && allIdxLeaf; ++k) {
            const ASTNode *ak = n->children[k].get();
            if (!isPureLeaf(ak) && !(ak && ak->type == NodeType::COLON_EXPR && ak->children.empty()))
                allIdxLeaf = false;
        }
        if (allIdxLeaf)
            return true;
    }
    return false;
}

// node iff it is a binary operator `op` with two children, else null.
inline const ASTNode *asBinOp(const ASTNode *node, const char *op) {
    if (node->type == NodeType::BINARY_OP && node->children.size() == 2 &&
        node->strValue == op)
        return node;
    return nullptr;
}

// node iff it is a product (`.*` or `*`) of two pure leaves, else null. For a
// scalar coefficient `*` and `.*` are identical, and the execute guard rejects
// a non-scalar coefficient, so accepting both spellings here is safe.
inline const ASTNode *asPureProduct(const ASTNode *node) {
    if (node->type != NodeType::BINARY_OP || node->children.size() != 2)
        return nullptr;
    if (node->strValue != ".*" && node->strValue != "*") return nullptr;
    if (!isPureLeaf(node->children[0].get()) ||
        !isPureLeaf(node->children[1].get()))
        return nullptr;
    return node;
}

inline bool isRealDoubleScalar(const Value &v) {
    return v.isScalar() && v.type() == ValueType::DOUBLE && !v.isComplex();
}

inline bool asRealSingleScalar(const Value &v, keel::f32 &out) {
    if (!v.isScalar() || v.isComplex()) return false;
    if (v.type() == ValueType::DOUBLE) { out = keel::as<keel::f32>(v.toScalar()); return true; }
    if (v.type() == ValueType::SINGLE) { out = v.singleData()[0]; return true; }
    return false;
}

// A real-double array big enough to be worth fusing (the "x" of an idiom).
inline bool isFusibleArray(const Value &v) {
    return v.type() == ValueType::DOUBLE && !v.isComplex() &&
           v.numel() >= kFusionMinElems;
}

inline bool isFusibleSingleArray(const Value &v) {
    return v.type() == ValueType::SINGLE && !v.isComplex() &&
           v.numel() >= kFusionMinElems;
}

inline void allocOrStealFused(Value &out, const Value &src, ValueType vt,
                              keel::Allocator *mr, const Value *src2 = nullptr) {
    if (out.isHeapType(vt) && out.heapRefCount() == 1 && out.dims() == src.dims()
        && (!src.hasHeap() || out.rawData() != src.rawData())
        && (!src2 || !src2->hasHeap() || out.rawData() != src2->rawData())) {
        return;
    }
    out = numkit::createLikeUninit(src, vt, mr);
}

// A product's two evaluated operands must be exactly one real-double scalar
// (the coefficient → scale) and one real-double array of >= kFusionMinElems
// (→ x). Bind them; return false (decline → fall back) otherwise. This is what
// resolves `a.*x` vs `x.*a` at runtime without the matcher guessing.
inline bool bindAffineProduct(const Value &c0, const Value &c1, keel::f64 &scale,
                              const Value *&x) {
    auto isArr = [](const Value &v) {
        return v.type() == ValueType::DOUBLE && !v.isComplex() &&
               v.numel() >= kFusionMinElems;
    };
    if (isRealDoubleScalar(c0) && isArr(c1)) { scale = c0.toScalar(); x = &c1; return true; }
    if (isRealDoubleScalar(c1) && isArr(c0)) { scale = c1.toScalar(); x = &c0; return true; }
    return false;
}

inline bool bindAffineProductF32(const Value &c0, const Value &c1, keel::f32 &scale,
                                 const Value *&x) {
    keel::f32 s = 0.0f;
    if (isFusibleSingleArray(c1) && asRealSingleScalar(c0, s)) { scale = s; x = &c1; return true; }
    if (isFusibleSingleArray(c0) && asRealSingleScalar(c1, s)) { scale = s; x = &c0; return true; }
    return false;
}

// ---- complex binding -----------------------------------------------------
// Complex fusion is triggered by a COMPLEX array operand; scalar coefficients
// may be real or complex (real → Complex(v,0)). A real array with a complex
// coefficient is NOT fused here (declines → per-op promotes it); the high-value
// case (transform a complex array) is covered. The complex kernels are scalar
// std::complex, so binding only needs to gather Complex scale/offset + the array.

inline bool isFusibleComplexArray(const Value &v) {
    return v.type() == ValueType::COMPLEX && v.numel() >= kFusionMinElems;
}

inline bool isFusibleComplexSingleArray(const Value &v) {
    return v.type() == ValueType::COMPLEX_SINGLE && v.numel() >= kFusionMinElems;
}

template <typename C>
inline bool isFusibleCxArrayT(const Value &v) {
    if constexpr (keel::IsSame<C, keel::c32>)
        return isFusibleComplexSingleArray(v);
    else
        return isFusibleComplexArray(v);
}

// A scalar coefficient → Complex (real-double scalar → (v,0); complex scalar →
// its value). false if not a scalar real-double/complex value.
inline bool asComplexScalar(const Value &v, keel::c64 &out) {
    if (!v.isScalar()) return false;
    if (v.type() == ValueType::COMPLEX) { out = v.toComplex(); return true; }
    if (v.type() == ValueType::DOUBLE) { out = keel::c64(v.toScalar(), 0.0); return true; }
    return false;
}

inline bool asComplexSingleScalar(const Value &v, keel::c32 &out) {
    if (!v.isScalar()) return false;
    if (v.type() == ValueType::COMPLEX_SINGLE || v.type() == ValueType::COMPLEX) {
        out = v.toComplexSingle();
        return true;
    }
    if (v.type() == ValueType::SINGLE) {
        out = keel::c32(v.singleData()[0], 0.0f);
        return true;
    }
    if (v.type() == ValueType::DOUBLE) {
        out = keel::c32(keel::as<keel::f32>(v.toScalar()), 0.0f);
        return true;
    }
    return false;
}

template <typename C>
inline bool asCxScalarT(const Value &v, C &out) {
    if constexpr (keel::IsSame<C, keel::c32>)
        return asComplexSingleScalar(v, out);
    else
        return asComplexScalar(v, out);
}

// product's two operands → (Complex coeff, complex array x): exactly one scalar
// coefficient (real/complex) and one complex array. Resolves `a.*z` vs `z.*a`.
template <typename C>
inline bool bindAffineProductCxT(const Value &c0, const Value &c1, C &scale,
                                 const Value *&x) {
    if (isFusibleCxArrayT<C>(c1) && asCxScalarT<C>(c0, scale)) { x = &c1; return true; }
    if (isFusibleCxArrayT<C>(c0) && asCxScalarT<C>(c1, scale)) { x = &c0; return true; }
    return false;
}

inline bool bindAffineProductCx(const Value &c0, const Value &c1, keel::c64 &scale,
                                const Value *&x) {
    return bindAffineProductCxT(c0, c1, scale, x);
}

// ---- clamp:  max(lo,min(hi,x)) / min(hi,max(lo,x)) → fusedAffineClamp[MinOuter]

// Peel a clamp shape → (lo, hi, inner). minOuter=false is the max-outer spelling
// `max(lo, min(hi, inner))`; minOuter=true is `min(hi, max(lo, inner))`. The two
// agree for finite values but differ on NaN, so each routes to its own kernel.
// The inner expression is left for the caller to classify (a leaf for plain
// clamp, an affine product for the affine-clamp rules).
struct ClampShape { const ASTNode *lo, *hi, *inner; };
inline keel::Optional<ClampShape> peelClamp(const ASTNode *node, bool minOuter) {
    const char *outerFn = minOuter ? "min" : "max";
    const char *innerFn = minOuter ? "max" : "min";
    const ASTNode *o = calleeName(node);
    if (!o || o->strValue != outerFn || node->children.size() != 3)
        return keel::kNullOpt;
    const ASTNode *o1 = node->children[1].get();
    const ASTNode *o2 = node->children[2].get();
    const ASTNode *ic2 = calleeName(o2);
    const ASTNode *ic1 = calleeName(o1);
    const ASTNode *innerCall = nullptr;
    const ASTNode *boundO = nullptr;
    if (ic2 && ic2->strValue == innerFn && o2->children.size() == 3) {
        innerCall = o2;
        boundO = o1;
    } else if (ic1 && ic1->strValue == innerFn && o1->children.size() == 3) {
        innerCall = o1;
        boundO = o2;
    } else {
        return keel::kNullOpt;
    }
    const ASTNode *i1 = innerCall->children[1].get();
    const ASTNode *i2 = innerCall->children[2].get();
    const ASTNode *boundI = i1;
    const ASTNode *x = i2;
    // If i1 is a compound expression (or an identifier while i2 is a literal), i1 is `x`!
    if (!isPureLeaf(i1) && isPureScalarOrFusableSubexpr(i2)) {
        x = i1;
        boundI = i2;
    } else if (isPureLeaf(i1) && isPureLeaf(i2) &&
               i1->type == NodeType::IDENTIFIER && i2->type != NodeType::IDENTIFIER) {
        x = i1;
        boundI = i2;
    }
    return ClampShape{minOuter ? boundI : boundO, minOuter ? boundO : boundI, x};
}

inline keel::Optional<keel::Array<const ASTNode *>> matchAffineAdd(const ASTNode *node) {
    const ASTNode *add = asBinOp(node, "+");
    if (!add) return keel::kNullOpt;
    const ASTNode *l = add->children[0].get(), *r = add->children[1].get();
    const ASTNode *prod = asPureProduct(l);
    const ASTNode *b = r;
    if (!prod) { prod = asPureProduct(r); b = l; }
    if (!prod || !isPureLeaf(b)) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{prod->children[0].get(),
                                        prod->children[1].get(), b};
}

inline keel::Optional<keel::Array<const ASTNode *>> matchAffineSub(const ASTNode *node) {
    const ASTNode *sub = asBinOp(node, "-");
    if (!sub) return keel::kNullOpt;
    const ASTNode *prod = asPureProduct(sub->children[0].get());
    const ASTNode *b = sub->children[1].get();
    if (!prod || !isPureLeaf(b)) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{prod->children[0].get(),
                                        prod->children[1].get(), b};
}

inline const ASTNode *asPureSub(const ASTNode *node) {
    if (node->type != NodeType::BINARY_OP || node->children.size() != 2)
        return nullptr;
    if (node->strValue != "-") return nullptr;
    if (!isPureLeaf(node->children[0].get()) ||
        !isPureLeaf(node->children[1].get()))
        return nullptr;
    return node;
}

inline const ASTNode *unaryCallArg(const ASTNode *node, const char *fname) {
    const ASTNode *fn = calleeName(node);
    if (!fn || fn->strValue != fname || node->children.size() != 2) return nullptr;
    return node->children[1].get();
}

inline const ASTNode *asSquare(const ASTNode *node) {
    if (node->type != NodeType::BINARY_OP || node->strValue != ".^" ||
        node->children.size() != 2)
        return nullptr;
    const ASTNode *e = node->children[1].get();
    if (e->type != NodeType::NUMBER_LITERAL || e->numValue != 2.0) return nullptr;
    return node->children[0].get();
}

inline keel::Optional<keel::Array<const ASTNode *>> matchClamp(const ASTNode *node,
                                                               bool minOuter) {
    auto cs = peelClamp(node, minOuter);
    if (!cs) return keel::kNullOpt;
    if (!isPureScalarOrFusableSubexpr(cs->lo) || !isPureScalarOrFusableSubexpr(cs->hi) || !isPureLeaf(cs->inner))
        return keel::kNullOpt;
    return keel::Array<const ASTNode *>{cs->inner, cs->lo, cs->hi};
}

inline keel::Optional<keel::Array<const ASTNode *>>
matchShiftScaleMul(const ASTNode *node) {
    const ASTNode *mul = asBinOp(node, ".*");
    if (!mul) mul = asBinOp(node, "*");
    if (!mul) return keel::kNullOpt;
    const ASTNode *sub = asPureSub(mul->children[0].get());
    const ASTNode *s = mul->children[1].get();
    if (!sub) { sub = asPureSub(mul->children[1].get()); s = mul->children[0].get(); }
    if (!sub || !isPureLeaf(s)) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{sub->children[0].get(),
                                        sub->children[1].get(), s};
}

inline const ASTNode *absArg(const ASTNode *node) {
    const ASTNode *fn = calleeName(node);
    if (!fn || fn->strValue != "abs" || node->children.size() != 2) return nullptr;
    return node->children[1].get();
}


// ---- shared inner-affine: the argument of f(<inner>) reduced to scale*x+offset
// Lets every f(inner) idiom (unary, transcendental, …) cover the full spread of
// affine spellings — product `a.*x`, product±leaf `a.*x±b`, and bare shift
// `x±c` — through one matcher + one decoder, instead of a rule per spelling.
// Each kind is structurally disjoint (the matcher distinguishes product vs leaf
// children), so a given inner node matches at most one kind.
enum class InnerKind { ProductAdd, ProductSub, Product, ShiftAdd, ShiftSub, NegLeaf };

inline keel::Optional<keel::Array<const ASTNode *>> matchInner(const ASTNode *node,
                                                               InnerKind kind) {
    switch (kind) {
        case InnerKind::ProductAdd: return matchAffineAdd(node);     // a.*x+b / b+a.*x
        case InnerKind::ProductSub: return matchAffineSub(node);     // a.*x-b
        case InnerKind::Product: {                                   // a.*x (no offset)
            const ASTNode *p = asPureProduct(node);
            if (!p) return keel::kNullOpt;
            return keel::Array<const ASTNode *>{p->children[0].get(),
                                                p->children[1].get()};
        }
        case InnerKind::ShiftAdd: {                                  // x+c / c+x
            const ASTNode *a = asBinOp(node, "+");
            if (!a || !isPureLeaf(a->children[0].get()) ||
                !isPureLeaf(a->children[1].get()))
                return keel::kNullOpt;
            return keel::Array<const ASTNode *>{a->children[0].get(),
                                                a->children[1].get()};
        }
        case InnerKind::ShiftSub: {                                  // x-c / c-x
            const ASTNode *s = asPureSub(node);
            if (!s) return keel::kNullOpt;
            return keel::Array<const ASTNode *>{s->children[0].get(),
                                                s->children[1].get()};
        }
        case InnerKind::NegLeaf: {                                   // -x (unary minus)
            if (node->type != NodeType::UNARY_OP || node->strValue != "-" ||
                node->children.size() != 1 ||
                !isPureLeaf(node->children[0].get()))
                return keel::kNullOpt;
            return keel::Array<const ASTNode *>{node->children[0].get()};
        }
    }
    return keel::kNullOpt;
}

// Decode evaluated operands for `kind` into (scale, offset, x). Every mapping is
// bit-exact with the per-op spelling: ×1/+0 are exact, ±c is exact negation,
// and `c-x` → scale -1 reproduces `c - x` exactly (negation + commute).
inline bool bindInner(const Value *ops, keel::usize n, InnerKind kind, keel::f64 &scale,
                      keel::f64 &offset, const Value *&x) {
    switch (kind) {
        case InnerKind::ProductAdd:
        case InnerKind::ProductSub: {
            if (n != 3 || !isRealDoubleScalar(ops[2])) return false;
            if (!bindAffineProduct(ops[0], ops[1], scale, x)) return false;
            offset = (kind == InnerKind::ProductSub ? -1.0 : 1.0) * ops[2].toScalar();
            return true;
        }
        case InnerKind::Product: {
            if (n != 2 || !bindAffineProduct(ops[0], ops[1], scale, x)) return false;
            offset = 0.0;
            return true;
        }
        case InnerKind::ShiftAdd: {
            if (n != 2) return false;
            const Value &u = ops[0], &v = ops[1];
            if (isFusibleArray(u) && isRealDoubleScalar(v)) { x = &u; scale = 1.0; offset = v.toScalar(); return true; }
            if (isFusibleArray(v) && isRealDoubleScalar(u)) { x = &v; scale = 1.0; offset = u.toScalar(); return true; }
            return false;
        }
        case InnerKind::ShiftSub: {
            if (n != 2) return false;
            const Value &u = ops[0], &v = ops[1];  // expr = u - v
            if (isFusibleArray(u) && isRealDoubleScalar(v)) { x = &u; scale = 1.0;  offset = -v.toScalar(); return true; }
            if (isFusibleArray(v) && isRealDoubleScalar(u)) { x = &v; scale = -1.0; offset = u.toScalar();  return true; }
            return false;
        }
        case InnerKind::NegLeaf: {                  // -x → scale -1, offset 0
            if (n != 1 || !isFusibleArray(ops[0])) return false;
            x = &ops[0]; scale = -1.0; offset = 0.0;
            return true;
        }
    }
    return false;
}

inline bool bindInnerF32(const Value *ops, keel::usize n, InnerKind kind, keel::f32 &scale,
                         keel::f32 &offset, const Value *&x) {
    switch (kind) {
        case InnerKind::ProductAdd:
        case InnerKind::ProductSub: {
            keel::f32 off = 0.0f;
            if (n != 3 || !asRealSingleScalar(ops[2], off)) return false;
            if (!bindAffineProductF32(ops[0], ops[1], scale, x)) return false;
            offset = (kind == InnerKind::ProductSub) ? -off : off;
            return true;
        }
        case InnerKind::Product: {
            if (n != 2 || !bindAffineProductF32(ops[0], ops[1], scale, x)) return false;
            offset = 0.0f;
            return true;
        }
        case InnerKind::ShiftAdd: {
            if (n != 2) return false;
            const Value &u = ops[0], &v = ops[1];
            keel::f32 s = 0.0f;
            if (isFusibleSingleArray(u) && asRealSingleScalar(v, s)) { x = &u; scale = 1.0f; offset = s; return true; }
            if (isFusibleSingleArray(v) && asRealSingleScalar(u, s)) { x = &v; scale = 1.0f; offset = s; return true; }
            return false;
        }
        case InnerKind::ShiftSub: {
            if (n != 2) return false;
            const Value &u = ops[0], &v = ops[1];
            keel::f32 s = 0.0f;
            if (isFusibleSingleArray(u) && asRealSingleScalar(v, s)) { x = &u; scale = 1.0f;  offset = -s; return true; }
            if (isFusibleSingleArray(v) && asRealSingleScalar(u, s)) { x = &v; scale = -1.0f; offset = s;  return true; }
            return false;
        }
        case InnerKind::NegLeaf: {
            if (n != 1 || !isFusibleSingleArray(ops[0])) return false;
            x = &ops[0]; scale = -1.0f; offset = 0.0f;
            return true;
        }
    }
    return false;
}

// Complex counterpart of bindInner: decode operands for `kind` into (Complex
// scale, Complex offset, x) plus `affine`, which tells the kernel HOW to form the
// inner. Product-coefficient kinds set affine=true (genuine complex multiply,
// matching per-op a.*z). Shift/neg kinds set affine=false with scale = ±1, and
// the kernel does an add/negate — NOT a complex mul by (±1+0i), whose 0*Inf=NaN
// would diverge from the per-op bare add/sub. offset add/sub is bit-exact
// (t-b == t+(-b)); ±1 negate is exact; a Product +0 only flips a -0 (isequaln-eq).
template <typename C>
inline bool bindInnerCxT(const Value *ops, keel::usize n, InnerKind kind, C &scale,
                         C &offset, bool &affine, const Value *&x) {
    using R = keel::vmath::RealOf<C>;
    switch (kind) {
        case InnerKind::ProductAdd:
        case InnerKind::ProductSub: {
            if (n != 3) return false;
            C off;
            if (!asCxScalarT<C>(ops[2], off)) return false;
            if (!bindAffineProductCxT<C>(ops[0], ops[1], scale, x)) return false;
            offset = (kind == InnerKind::ProductSub) ? -off : off;
            affine = true;
            return true;
        }
        case InnerKind::Product: {
            if (n != 2 || !bindAffineProductCxT<C>(ops[0], ops[1], scale, x)) return false;
            offset = C(R{0}, R{0});
            affine = true;
            return true;
        }
        case InnerKind::ShiftAdd: {                                  // z+c / c+z
            if (n != 2) return false;
            const Value &u = ops[0], &v = ops[1];
            C c;
            if (isFusibleCxArrayT<C>(u) && asCxScalarT<C>(v, c)) { x = &u; scale = C(R{1}, R{0}); offset = c; affine = false; return true; }
            if (isFusibleCxArrayT<C>(v) && asCxScalarT<C>(u, c)) { x = &v; scale = C(R{1}, R{0}); offset = c; affine = false; return true; }
            return false;
        }
        case InnerKind::ShiftSub: {                                  // z-c / c-z
            if (n != 2) return false;
            const Value &u = ops[0], &v = ops[1];  // expr = u - v
            C c;
            if (isFusibleCxArrayT<C>(u) && asCxScalarT<C>(v, c)) { x = &u; scale = C(R{1}, R{0});  offset = -c; affine = false; return true; }
            if (isFusibleCxArrayT<C>(v) && asCxScalarT<C>(u, c)) { x = &v; scale = C(R{-1}, R{0}); offset = c;  affine = false; return true; }
            return false;
        }
        case InnerKind::NegLeaf: {                                   // -z
            if (n != 1 || !isFusibleCxArrayT<C>(ops[0])) return false;
            x = &ops[0]; scale = C(R{-1}, R{0}); offset = C(R{0}, R{0}); affine = false;
            return true;
        }
    }
    return false;
}

inline bool bindInnerCx(const Value *ops, keel::usize n, InnerKind kind, keel::c64 &scale,
                        keel::c64 &offset, bool &affine, const Value *&x) {
    return bindInnerCxT(ops, n, kind, scale, offset, affine, x);
}

// All InnerKinds, for registering f(inner) rules across every affine spelling.
inline constexpr InnerKind kAllInnerKinds[] = {
    InnerKind::ProductAdd, InnerKind::ProductSub, InnerKind::Product,
    InnerKind::ShiftAdd, InnerKind::ShiftSub, InnerKind::NegLeaf};

// Same minus ShiftSub — for the sq/abs families, whose `_diff` rule already owns
// the leaf-leaf subtract `(A-B)` (covering BOTH two arrays and array-scalar). If
// sq/abs also took ShiftSub it would structurally match `(x-y).^2`/`abs(x-y)`
// then decline at runtime (two arrays, no scalar), and first-match-declines
// would block the `_diff` rule. So they skip it and stay disjoint.
inline constexpr InnerKind kInnerKindsNoShiftSub[] = {
    InnerKind::ProductAdd, InnerKind::ProductSub, InnerKind::Product,
    InnerKind::ShiftAdd, InnerKind::NegLeaf};

// ---- div-inner: f(x./d) / f((x-c)./d). A separate facility from the affine
// InnerKinds — x./d is NOT scale*x+offset bit-exactly (1/d would round), so it
// routes to the dedicated fusedUnaryShiftDiv / fusedTransShiftDiv kernels.

// `(A-B)./d` → [A,B,d]; `x./d` → [x,d]. `/` accepted (scalar d ≡ `./`).
// Also accepts pure scalar expressions for `d` (such as `max(hi - lo, 1)`).
inline keel::Optional<keel::Array<const ASTNode *>> matchDivArg(const ASTNode *node) {
    const ASTNode *div = asBinOp(node, "./");
    if (!div) div = asBinOp(node, "/");
    if (!div) return keel::kNullOpt;
    const ASTNode *dd = div->children[1].get();
    if (!isPureScalarOrFusableSubexpr(dd)) return keel::kNullOpt;
    const ASTNode *left = div->children[0].get();
    if (const ASTNode *s = asPureSub(left))
        return keel::Array<const ASTNode *>{s->children[0].get(),
                                            s->children[1].get(), dd};
    if (isPureLeaf(left))
        return keel::Array<const ASTNode *>{left, dd};
    return keel::kNullOpt;
}

// Decode → (sub, div, x) for the (x-sub)/div kernel. `(c-x)/d` → (x-c)/(-d)
// (exact: sign moves through the division).
inline bool bindDivInner(const Value *ops, keel::usize n, keel::f64 &sub, keel::f64 &div,
                         const Value *&x) {
    if (n == 3) {
        const Value &A = ops[0], &B = ops[1], &d = ops[2];
        if (!isRealDoubleScalar(d)) return false;
        if (isFusibleArray(A) && isRealDoubleScalar(B)) { x = &A; sub = B.toScalar(); div = d.toScalar();  return true; }
        if (isFusibleArray(B) && isRealDoubleScalar(A)) { x = &B; sub = A.toScalar(); div = -d.toScalar(); return true; }
        return false;
    }
    if (n == 2) {
        const Value &X = ops[0], &d = ops[1];
        if (isFusibleArray(X) && isRealDoubleScalar(d)) { x = &X; sub = 0.0; div = d.toScalar(); return true; }
        return false;
    }
    return false;
}

inline bool bindDivInnerF32(const Value *ops, keel::usize n, keel::f32 &sub, keel::f32 &div,
                            const Value *&x) {
    if (n == 3) {
        const Value &A = ops[0], &B = ops[1], &d = ops[2];
        keel::f32 sb = 0.0f, dv = 0.0f;
        if (!asRealSingleScalar(d, dv)) return false;
        if (isFusibleSingleArray(A) && asRealSingleScalar(B, sb)) { x = &A; sub = sb; div = dv;  return true; }
        if (isFusibleSingleArray(B) && asRealSingleScalar(A, sb)) { x = &B; sub = sb; div = -dv; return true; }
        return false;
    }
    if (n == 2) {
        const Value &X = ops[0], &d = ops[1];
        keel::f32 dv = 0.0f;
        if (isFusibleSingleArray(X) && asRealSingleScalar(d, dv)) { x = &X; sub = 0.0f; div = dv; return true; }
        return false;
    }
    return false;
}

// Complex counterpart of bindDivInner. (z-c)./d → (sub=c, div=d); the reversed
// (c-z)./d → (z-c)./(-d) (sub=c, div=-d), mirroring the real bindDivInner fold.
// The subtract and divide are genuine (no spurious mul-by-1).
template <typename C>
inline bool bindDivInnerCxT(const Value *ops, keel::usize n, C &sub, C &div,
                            const Value *&x) {
    using R = keel::vmath::RealOf<C>;
    if (n == 3) {
        const Value &A = ops[0], &B = ops[1], &d = ops[2];
        C cs, cd;
        if (!asCxScalarT<C>(d, cd)) return false;
        if (isFusibleCxArrayT<C>(A) && asCxScalarT<C>(B, cs)) {  // (z-c)/d
            x = &A; sub = cs; div = cd; return true;
        }
        if (isFusibleCxArrayT<C>(B) && asCxScalarT<C>(A, cs)) {  // (c-z)/d → (z-c)/(-d)
            x = &B; sub = cs; div = -cd; return true;
        }
        return false;
    }
    if (n == 2) {
        const Value &X = ops[0], &d = ops[1];
        C cd;
        if (isFusibleCxArrayT<C>(X) && asCxScalarT<C>(d, cd)) {
            x = &X; sub = C(R{0}, R{0}); div = cd; return true;
        }
        return false;
    }
    return false;
}

inline bool bindDivInnerCx(const Value *ops, keel::usize n, keel::c64 &sub, keel::c64 &div,
                           const Value *&x) {
    return bindDivInnerCxT(ops, n, sub, div, x);
}


inline void addNarrowing(Engine &engine, FusionRule rule)
{
    auto inner = keel::move(rule.execute);
    rule.execute = [inner = keel::move(inner)](const Value *ops, keel::usize n, Value &out,
                                               keel::Allocator *mr) -> bool {
        if (!inner(ops, n, out, mr)) return false;
        out = numkit::narrowComplex(keel::move(out), mr);
        return true;
    };
    engine.addFusionRule(keel::move(rule));
}


} // namespace fusion_detail
void registerFusionRulesStage1(Engine &engine);
void registerFusionRulesStage2(Engine &engine);
void registerFusionRulesStage3(Engine &engine);
} // namespace numkit
