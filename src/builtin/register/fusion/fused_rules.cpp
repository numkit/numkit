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
#include <numkit/ops/blas3.hpp>
#include <numkit/ops/fused/fused_kernels.hpp>
#include <numkit/ops/helpers.hpp>   // numkit::ops::createLike
#include <numkit/ops/parallel_for.hpp>

namespace numkit {

namespace {

// ---- shared matcher / guard infra --------------------------------------

// Below this many elements the per-op path is fine and the dispatch isn't
// worth it — decline (fall back). Correctness is unaffected either way.
constexpr keel::usize kFusionMinElems = 1024;

// A leaf whose re-evaluation is free and side-effect-free, so that a declined
// kernel can fall back to the normal per-op path without re-running effects.
bool isPureLeaf(const ASTNode *n) {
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
const ASTNode *calleeName(const ASTNode *node) {
    if (node->type != NodeType::CALL || node->children.empty()) return nullptr;
    const ASTNode *callee = node->children[0].get();
    return callee->type == NodeType::IDENTIFIER ? callee : nullptr;
}

// Pure scalar/array subexpression safe to pre-evaluate once into a register for FUSE_EWISE
// (leaves, pure arithmetic, x(:), local subscript x(1), and pure math/reduction builtins).
bool isPureScalarOrFusableSubexpr(const ASTNode *n, keel::i32 depth = 0) {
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
const ASTNode *asBinOp(const ASTNode *node, const char *op) {
    if (node->type == NodeType::BINARY_OP && node->children.size() == 2 &&
        node->strValue == op)
        return node;
    return nullptr;
}

// node iff it is a product (`.*` or `*`) of two pure leaves, else null. For a
// scalar coefficient `*` and `.*` are identical, and the execute guard rejects
// a non-scalar coefficient, so accepting both spellings here is safe.
const ASTNode *asPureProduct(const ASTNode *node) {
    if (node->type != NodeType::BINARY_OP || node->children.size() != 2)
        return nullptr;
    if (node->strValue != ".*" && node->strValue != "*") return nullptr;
    if (!isPureLeaf(node->children[0].get()) ||
        !isPureLeaf(node->children[1].get()))
        return nullptr;
    return node;
}

bool isRealDoubleScalar(const Value &v) {
    return v.isScalar() && v.type() == ValueType::DOUBLE && !v.isComplex();
}

bool asRealSingleScalar(const Value &v, keel::f32 &out) {
    if (!v.isScalar() || v.isComplex()) return false;
    if (v.type() == ValueType::DOUBLE) { out = keel::as<keel::f32>(v.toScalar()); return true; }
    if (v.type() == ValueType::SINGLE) { out = v.singleData()[0]; return true; }
    return false;
}

// A real-double array big enough to be worth fusing (the "x" of an idiom).
bool isFusibleArray(const Value &v) {
    return v.type() == ValueType::DOUBLE && !v.isComplex() &&
           v.numel() >= kFusionMinElems;
}

bool isFusibleSingleArray(const Value &v) {
    return v.type() == ValueType::SINGLE && !v.isComplex() &&
           v.numel() >= kFusionMinElems;
}

void allocOrStealFused(Value &out, const Value &src, ValueType vt,
                       keel::Allocator *mr, const Value *src2 = nullptr) {
    if (out.isHeapType(vt) && out.heapRefCount() == 1 && out.dims() == src.dims()
        && (!src.hasHeap() || out.rawData() != src.rawData())
        && (!src2 || !src2->hasHeap() || out.rawData() != src2->rawData())) {
        if (vt == ValueType::COMPLEX)
            out.setSingleComplex(src.isSingleComplex());
        return;
    }
    out = ops::createLikeUninit(src, vt, mr);
    if (vt == ValueType::COMPLEX && src.isSingleComplex())
        out.setSingleComplex(true);
}

// A product's two evaluated operands must be exactly one real-double scalar
// (the coefficient → scale) and one real-double array of >= kFusionMinElems
// (→ x). Bind them; return false (decline → fall back) otherwise. This is what
// resolves `a.*x` vs `x.*a` at runtime without the matcher guessing.
bool bindAffineProduct(const Value &c0, const Value &c1, keel::f64 &scale,
                       const Value *&x) {
    auto isArr = [](const Value &v) {
        return v.type() == ValueType::DOUBLE && !v.isComplex() &&
               v.numel() >= kFusionMinElems;
    };
    if (isRealDoubleScalar(c0) && isArr(c1)) { scale = c0.toScalar(); x = &c1; return true; }
    if (isRealDoubleScalar(c1) && isArr(c0)) { scale = c1.toScalar(); x = &c0; return true; }
    return false;
}

bool bindAffineProductF32(const Value &c0, const Value &c1, keel::f32 &scale,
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

bool isFusibleComplexArray(const Value &v) {
    return v.isComplex() && v.numel() >= kFusionMinElems;
}

// A scalar coefficient → Complex (real-double scalar → (v,0); complex scalar →
// its value). false if not a scalar real-double/complex value.
bool asComplexScalar(const Value &v, keel::c64 &out) {
    if (!v.isScalar()) return false;
    if (v.isComplex()) { out = v.toComplex(); return true; }
    if (v.type() == ValueType::DOUBLE) { out = keel::c64(v.toScalar(), 0.0); return true; }
    return false;
}

// product's two operands → (Complex coeff, complex array x): exactly one scalar
// coefficient (real/complex) and one complex array. Resolves `a.*z` vs `z.*a`.
bool bindAffineProductCx(const Value &c0, const Value &c1, keel::c64 &scale,
                         const Value *&x) {
    if (isFusibleComplexArray(c1) && asComplexScalar(c0, scale)) { x = &c1; return true; }
    if (isFusibleComplexArray(c0) && asComplexScalar(c1, scale)) { x = &c0; return true; }
    return false;
}

// ---- clamp:  max(lo,min(hi,x)) / min(hi,max(lo,x)) → fusedAffineClamp[MinOuter]

// Peel a clamp shape → (lo, hi, inner). minOuter=false is the max-outer spelling
// `max(lo, min(hi, inner))`; minOuter=true is `min(hi, max(lo, inner))`. The two
// agree for finite values but differ on NaN, so each routes to its own kernel.
// The inner expression is left for the caller to classify (a leaf for plain
// clamp, an affine product for the affine-clamp rules).
struct ClampShape { const ASTNode *lo, *hi, *inner; };
keel::Optional<ClampShape> peelClamp(const ASTNode *node, bool minOuter) {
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

keel::Optional<keel::Array<const ASTNode *>> matchClamp(const ASTNode *node,
                                                        bool minOuter) {
    auto cs = peelClamp(node, minOuter);
    if (!cs) return keel::kNullOpt;
    if (!isPureScalarOrFusableSubexpr(cs->lo) || !isPureScalarOrFusableSubexpr(cs->hi) || !isPureLeaf(cs->inner))
        return keel::kNullOpt;
    return keel::Array<const ASTNode *>{cs->inner, cs->lo, cs->hi};
}

// Fast path for a real-double array x and real-double scalar lo/hi. Bit-
// identical to the matched clamp spelling; declines (false → fall back) else.
// Also handles `min(max(x_var, lo_var), hi_var)` when both inner args were identifiers!
bool execClamp(const Value *ops, keel::usize n, Value &out,
               keel::Allocator *mr, bool minOuter) {
    if (n != 3) return false;
    const Value *xPtr = nullptr;
    const Value *loPtr = nullptr;
    const Value *hiPtr = nullptr;
    if (isFusibleArray(ops[0]) && isRealDoubleScalar(ops[1]) && isRealDoubleScalar(ops[2])) {
        xPtr = &ops[0]; loPtr = &ops[1]; hiPtr = &ops[2];
    } else if (minOuter && isRealDoubleScalar(ops[0]) && isFusibleArray(ops[1]) && isRealDoubleScalar(ops[2])) {
        xPtr = &ops[1]; loPtr = &ops[0]; hiPtr = &ops[2];
    } else if (!minOuter && isRealDoubleScalar(ops[0]) && isRealDoubleScalar(ops[1]) && isFusibleArray(ops[2])) {
        xPtr = &ops[2]; loPtr = &ops[0]; hiPtr = &ops[1];
    }
    if (xPtr) {
        allocOrStealFused(out, *xPtr, ValueType::DOUBLE, mr);
        auto kernel = minOuter ? ops::fusedAffineClampMinOuter : ops::fusedAffineClamp;
        kernel(xPtr->doubleData(), 1.0, 0.0, loPtr->toScalar(), hiPtr->toScalar(),
               out.doubleDataMut(), xPtr->numel());
        return true;
    }

    keel::f32 flo = 0.0f, fhi = 0.0f;
    if (isFusibleSingleArray(ops[0]) && asRealSingleScalar(ops[1], flo) && asRealSingleScalar(ops[2], fhi)) {
        xPtr = &ops[0];
    } else if (minOuter && asRealSingleScalar(ops[0], flo) && isFusibleSingleArray(ops[1]) && asRealSingleScalar(ops[2], fhi)) {
        xPtr = &ops[1];
    } else if (!minOuter && asRealSingleScalar(ops[0], flo) && asRealSingleScalar(ops[1], fhi) && isFusibleSingleArray(ops[2])) {
        xPtr = &ops[2];
    }
    if (xPtr && !keel::is_nan(flo) && !keel::is_nan(fhi)) {
        allocOrStealFused(out, *xPtr, ValueType::SINGLE, mr);
        const keel::f32 *src = xPtr->singleData();
        keel::f32 *dst = out.singleDataMut();
        const keel::usize len = xPtr->numel();
        if (minOuter) {
            numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) {
                    for (keel::usize i = s; i < e; ++i) {
                        const keel::f32 v = src[i];
                        const keel::f32 mx = keel::is_nan(v) ? flo : (v > flo ? v : flo);
                        dst[i] = mx < fhi ? mx : fhi;
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
        } else {
            numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) {
                    for (keel::usize i = s; i < e; ++i) {
                        const keel::f32 v = src[i];
                        const keel::f32 mn = keel::is_nan(v) ? fhi : (v < fhi ? v : fhi);
                        dst[i] = mn > flo ? mn : flo;
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
        }
        return true;
    }
    return false;
}

// ---- affine:  (a.*x) ± b  →  fusedAffine(x, a, ±b) -----------------------

// match the additive form `prod + b` or `b + prod`, prod = a.*x of pure leaves.
keel::Optional<keel::Array<const ASTNode *>> matchAffineAdd(const ASTNode *node) {
    const ASTNode *add = asBinOp(node, "+");
    if (!add) return keel::kNullOpt;
    const ASTNode *l = add->children[0].get(), *r = add->children[1].get();
    const ASTNode *prod = asPureProduct(l);
    const ASTNode *b = r;
    if (!prod) { prod = asPureProduct(r); b = l; }  // commute: b + a.*x
    if (!prod || !isPureLeaf(b)) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{prod->children[0].get(),
                                        prod->children[1].get(), b};
}

// match the subtractive form `prod - b`, prod = a.*x of pure leaves. (`b -
// prod` negates the scale — a different recipe, deferred to a later rule.)
keel::Optional<keel::Array<const ASTNode *>> matchAffineSub(const ASTNode *node) {
    const ASTNode *sub = asBinOp(node, "-");
    if (!sub) return keel::kNullOpt;
    const ASTNode *prod = asPureProduct(sub->children[0].get());
    const ASTNode *b = sub->children[1].get();
    if (!prod || !isPureLeaf(b)) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{prod->children[0].get(),
                                        prod->children[1].get(), b};
}

// Shared executor. operands = [c0, c1, leaf]; the matched expression is
// (c0 ⊗ c1) ⊕ leaf, ⊕ carrying `bSign` (+1 add, -1 sub). The trailing leaf is
// either a real-double scalar (→ affine offset `a.*x ± b`) or a same-shape
// real-double array (→ implicit-coefficient-1 axpby `a.*x ± y`). offset =
// bSign*leaf and the y-coefficient bSign*1.0 are both exact (×±1 does not
// round), so each path is bit-identical to its per-op spelling (negation and
// add/sub are the same exact IEEE op, both rounding twice overall).
bool execAffine(const Value *ops, keel::usize n, Value &out,
                keel::Allocator *mr, keel::f64 bSign) {
    if (n != 3) return false;
    keel::f64 scale = 0.0;
    const Value *x = nullptr;
    if (bindAffineProduct(ops[0], ops[1], scale, x)) {
        const Value &leaf = ops[2];
        if (isRealDoubleScalar(leaf)) {                  // a.*x ± b → affine
            allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
            ops::fusedAffine(x->doubleData(), scale, bSign * leaf.toScalar(),
                             out.doubleDataMut(), x->numel());
            return true;
        }
        if (isFusibleArray(leaf) && leaf.dims() == x->dims()) {  // a.*x ± y → axpby
            allocOrStealFused(out, *x, ValueType::DOUBLE, mr, &leaf);
            ops::fusedAxpby(x->doubleData(), scale, leaf.doubleData(), bSign * 1.0,
                            out.doubleDataMut(), x->numel());
            return true;
        }
    }
    // complex array → complex affine (a.*z ± b) / axpby (a.*z ± w).
    keel::c64 cscale;
    const Value *cz = nullptr;
    if (bindAffineProductCx(ops[0], ops[1], cscale, cz)) {
        const Value &leaf = ops[2];
        keel::c64 coff;
        if (asComplexScalar(leaf, coff)) {
            allocOrStealFused(out, *cz, ValueType::COMPLEX, mr);
            ops::fusedAffineCx(cz->complexData(), cscale, bSign < 0 ? -coff : coff,
                               out.complexDataMut(), cz->numel());
            return true;
        }
        if (isFusibleComplexArray(leaf) && leaf.dims() == cz->dims()) {
            allocOrStealFused(out, *cz, ValueType::COMPLEX, mr, &leaf);
            ops::fusedAxpbyCx(cz->complexData(), cscale, leaf.complexData(),
                              keel::c64(bSign, 0.0), out.complexDataMut(), cz->numel());
            return true;
        }
    }
    keel::f32 fscale = 0.0f;
    const Value *fx = nullptr;
    if (bindAffineProductF32(ops[0], ops[1], fscale, fx)) {
        const Value &leaf = ops[2];
        keel::f32 foff = 0.0f;
        if (asRealSingleScalar(leaf, foff)) {
            allocOrStealFused(out, *fx, ValueType::SINGLE, mr);
            const keel::f32 *src = fx->singleData();
            keel::f32 *dst = out.singleDataMut();
            const keel::usize len = fx->numel();
            const keel::f32 signedOff = (bSign < 0.0) ? -foff : foff;
            numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    for (keel::usize i = s; i < e; ++i)
                        dst[i] = fscale * src[i] + signedOff;
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        }
        if (isFusibleSingleArray(leaf) && leaf.dims() == fx->dims()) {
            allocOrStealFused(out, *fx, ValueType::SINGLE, mr, &leaf);
            const keel::f32 *sx = fx->singleData();
            const keel::f32 *sy = leaf.singleData();
            keel::f32 *dst = out.singleDataMut();
            const keel::usize len = fx->numel();
            if (bSign < 0.0) {
                numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                    [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                        for (keel::usize i = s; i < e; ++i)
                            dst[i] = fscale * sx[i] - sy[i];
                    },
                    numkit::detail::kElementwiseMaxWorkers);
            } else {
                numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                    [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                        for (keel::usize i = s; i < e; ++i)
                            dst[i] = fscale * sx[i] + sy[i];
                    },
                    numkit::detail::kElementwiseMaxWorkers);
            }
            return true;
        }
    }
    return false;
}

// match `prod ± prod`, both products of pure leaves. Requiring BOTH sides to be
// products keeps this structurally disjoint from affine_add/sub (whose offset
// is a leaf, not a product), so each binary node matches at most one rule —
// important because the VM compiler commits to one rule at compile time.
keel::Optional<keel::Array<const ASTNode *>> matchAxpby(const ASTNode *node,
                                                        const char *op) {
    const ASTNode *bin = asBinOp(node, op);
    if (!bin) return keel::kNullOpt;
    const ASTNode *p = asPureProduct(bin->children[0].get());
    const ASTNode *q = asPureProduct(bin->children[1].get());
    if (!p || !q) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{p->children[0].get(), p->children[1].get(),
                                        q->children[0].get(), q->children[1].get()};
}

// operands = [pc0, pc1, qc0, qc1]; expr = (pc0⊗pc1) ⊕ (qc0⊗qc1). `bSign` carries
// the additive operator: out = a*x + (bSign*b)*y, bit-identical to a.*x ± b.*y
// ((-b)*y = -(b*y) exactly, so the sign fold does not change any rounding).
bool execAxpby(const Value *ops, keel::usize n, Value &out,
               keel::Allocator *mr, keel::f64 bSign) {
    if (n != 4) return false;
    keel::f64 a = 0.0, b = 0.0;
    const Value *x = nullptr, *y = nullptr;
    if (bindAffineProduct(ops[0], ops[1], a, x) &&
        bindAffineProduct(ops[2], ops[3], b, y) &&
        x->dims() == y->dims()) {                   // element-wise: identical shape
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr, y);
        ops::fusedAxpby(x->doubleData(), a, y->doubleData(), bSign * b,
                        out.doubleDataMut(), x->numel());
        return true;
    }
    // complex: a.*z ± b.*w (both products bind to complex arrays).
    keel::c64 ca, cb;
    const Value *cz = nullptr, *cw = nullptr;
    if (bindAffineProductCx(ops[0], ops[1], ca, cz) &&
        bindAffineProductCx(ops[2], ops[3], cb, cw) &&
        cz->dims() == cw->dims()) {
        allocOrStealFused(out, *cz, ValueType::COMPLEX, mr, cw);
        ops::fusedAxpbyCx(cz->complexData(), ca, cw->complexData(),
                          bSign < 0 ? -cb : cb, out.complexDataMut(), cz->numel());
        return true;
    }
    keel::f32 fa = 0.0f, fb = 0.0f;
    const Value *fx = nullptr, *fy = nullptr;
    if (bindAffineProductF32(ops[0], ops[1], fa, fx) &&
        bindAffineProductF32(ops[2], ops[3], fb, fy) &&
        fx->dims() == fy->dims()) {
        allocOrStealFused(out, *fx, ValueType::SINGLE, mr, fy);
        const keel::f32 *sx = fx->singleData();
        const keel::f32 *sy = fy->singleData();
        keel::f32 *dst = out.singleDataMut();
        const keel::usize len = fx->numel();
        const keel::f32 signedB = (bSign < 0.0) ? -fb : fb;
        numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                for (keel::usize i = s; i < e; ++i)
                    dst[i] = fa * sx[i] + signedB * sy[i];
            },
            numkit::detail::kElementwiseMaxWorkers);
        return true;
    }
    return false;
}

// ---- axpby implicit-1 (subtractive `leaf - prod`):  x - b.*y / c - a.*x --
// `prod - leaf` is affine_sub's shape (left = product); the reverse `leaf -
// prod` (left = a pure leaf) is unmatched by it, so this rule owns it. The
// trailing product is a.*y; the leading leaf is either a same-shape array
// (→ `x - b.*y` = axpby(x, 1, y, -b)) or a real scalar (→ `c - a.*x`, the
// negated-scale affine fusedAffine(x, -a, c) — the recipe affine_sub defers).
// `prod - prod` stays with axpby_sub (a product is not a pure leaf → declines).
keel::Optional<keel::Array<const ASTNode *>> matchNegProd(const ASTNode *node) {
    const ASTNode *sub = asBinOp(node, "-");
    if (!sub) return keel::kNullOpt;
    const ASTNode *leaf = sub->children[0].get();
    const ASTNode *prod = asPureProduct(sub->children[1].get());
    if (!isPureLeaf(leaf) || !prod) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{leaf, prod->children[0].get(),
                                        prod->children[1].get()};
}

// operands = [leaf, pc0, pc1]; expr = leaf - (pc0 ⊗ pc1). Bind the product →
// (coef, p). leaf scalar → `c - a.*x` = fusedAffine(p, -coef, c); leaf same-
// shape array → `x - b.*y` = fusedAxpby(leaf, 1, p, -coef). Both exact: (-a)*x
// == -(a*x), and c + (-(a*x)) == c - a*x (IEEE add commutes bit-for-bit).
bool execNegProd(const Value *ops, keel::usize n, Value &out,
                 keel::Allocator *mr) {
    if (n != 3) return false;
    keel::f64 coef = 0.0;
    const Value *p = nullptr;
    if (bindAffineProduct(ops[1], ops[2], coef, p)) {
        const Value &leaf = ops[0];
        if (isRealDoubleScalar(leaf)) {                  // c - a.*x
            allocOrStealFused(out, *p, ValueType::DOUBLE, mr);
            ops::fusedAffine(p->doubleData(), -coef, leaf.toScalar(),
                             out.doubleDataMut(), p->numel());
            return true;
        }
        if (isFusibleArray(leaf) && leaf.dims() == p->dims()) {  // x - b.*y
            allocOrStealFused(out, leaf, ValueType::DOUBLE, mr, p);
            ops::fusedAxpby(leaf.doubleData(), 1.0, p->doubleData(), -coef,
                            out.doubleDataMut(), leaf.numel());
            return true;
        }
    }
    // complex: c - a.*z (scalar leaf) / w - b.*z (array leaf).
    keel::c64 ccoef;
    const Value *cp = nullptr;
    if (bindAffineProductCx(ops[1], ops[2], ccoef, cp)) {
        const Value &leaf = ops[0];
        keel::c64 cleaf;
        if (asComplexScalar(leaf, cleaf)) {              // c - a.*z = -a.*z + c
            allocOrStealFused(out, *cp, ValueType::COMPLEX, mr);
            ops::fusedAffineCx(cp->complexData(), -ccoef, cleaf,
                               out.complexDataMut(), cp->numel());
            return true;
        }
        if (isFusibleComplexArray(leaf) && leaf.dims() == cp->dims()) {  // w - b.*z
            allocOrStealFused(out, leaf, ValueType::COMPLEX, mr, cp);
            ops::fusedAxpbyCx(leaf.complexData(), keel::c64(1.0, 0.0),
                              cp->complexData(), -ccoef, out.complexDataMut(),
                              leaf.numel());
            return true;
        }
    }
    keel::f32 fcoef = 0.0f;
    const Value *fp = nullptr;
    if (bindAffineProductF32(ops[1], ops[2], fcoef, fp)) {
        const Value &leaf = ops[0];
        keel::f32 fleaf = 0.0f;
        if (asRealSingleScalar(leaf, fleaf)) {
            allocOrStealFused(out, *fp, ValueType::SINGLE, mr);
            const keel::f32 *sp = fp->singleData();
            keel::f32 *dst = out.singleDataMut();
            const keel::usize len = fp->numel();
            const keel::f32 negCoef = -fcoef;
            numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    for (keel::usize i = s; i < e; ++i)
                        dst[i] = fleaf + negCoef * sp[i];
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        }
        if (isFusibleSingleArray(leaf) && leaf.dims() == fp->dims()) {
            allocOrStealFused(out, leaf, ValueType::SINGLE, mr, fp);
            const keel::f32 *sl = leaf.singleData();
            const keel::f32 *sp = fp->singleData();
            keel::f32 *dst = out.singleDataMut();
            const keel::usize len = leaf.numel();
            numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    for (keel::usize i = s; i < e; ++i)
                        dst[i] = sl[i] - fcoef * sp[i];
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        }
    }
    return false;
}

// ---- shift-scale:  (x - c) .* s  /  (x - c) ./ d ------------------------

// node iff it is `leaf - leaf` (a pure subtract), else null.
const ASTNode *asPureSub(const ASTNode *node) {
    if (node->type != NodeType::BINARY_OP || node->children.size() != 2)
        return nullptr;
    if (node->strValue != "-") return nullptr;
    if (!isPureLeaf(node->children[0].get()) ||
        !isPureLeaf(node->children[1].get()))
        return nullptr;
    return node;
}

// match `(A - B) .* s` / `s .* (A - B)` (`*` accepted: scalar s ≡ `.*`).
keel::Optional<keel::Array<const ASTNode *>>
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

// match `(A - B) ./ d` / `(A - B) / d` (division does NOT commute → d is the
// right operand only). A non-scalar d makes `/` an mrdivide; the execute guard
// declines it, so accepting `/` here is safe.
keel::Optional<keel::Array<const ASTNode *>>
matchShiftScaleDiv(const ASTNode *node) {
    const ASTNode *div = asBinOp(node, "./");
    if (!div) div = asBinOp(node, "/");
    if (!div) return keel::kNullOpt;
    const ASTNode *sub = asPureSub(div->children[0].get());
    const ASTNode *d = div->children[1].get();
    if (!sub || !isPureLeaf(d)) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{sub->children[0].get(),
                                        sub->children[1].get(), d};
}

// operands = [A, B, s]; expr = (A - B) ⊗ s, ⊗ = `*` (isDiv=false) or `/`. The
// subtract must be array-minus-scalar — A the real-double array, B a real
// scalar; `c - x` (A scalar) declines on size and falls back. s/d real scalar.
bool execShiftScale(const Value *ops, keel::usize n, Value &out,
                    keel::Allocator *mr, bool isDiv) {
    if (n != 3) return false;
    const Value &A = ops[0], &B = ops[1], &s = ops[2];
    // real path: A a real-double array, B/s real scalars.
    if (A.type() == ValueType::DOUBLE && !A.isComplex() &&
        A.numel() >= kFusionMinElems &&
        isRealDoubleScalar(B) && isRealDoubleScalar(s)) {
        allocOrStealFused(out, A, ValueType::DOUBLE, mr);
        if (isDiv)
            ops::fusedShiftScaleDiv(A.doubleData(), B.toScalar(), s.toScalar(),
                                    out.doubleDataMut(), A.numel());
        else
            ops::fusedShiftScaleMul(A.doubleData(), B.toScalar(), s.toScalar(),
                                    out.doubleDataMut(), A.numel());
        return true;
    }
    // Reversed `(c - x) .* s` / `s .* (c - x)` (e.g. `255 * (1 - nv)`):
    if (!isDiv && isRealDoubleScalar(A) && B.type() == ValueType::DOUBLE &&
        !B.isComplex() && B.numel() >= kFusionMinElems && isRealDoubleScalar(s)) {
        allocOrStealFused(out, B, ValueType::DOUBLE, mr);
        ops::fusedRevShiftScaleMul(B.doubleData(), A.toScalar(), s.toScalar(),
                                   out.doubleDataMut(), B.numel());
        return true;
    }
    // complex: (z - c) .* s / (z - c) ./ d, z complex array, c/s/d real or complex.
    keel::c64 cB, cs;
    if (isFusibleComplexArray(A) && asComplexScalar(B, cB) && asComplexScalar(s, cs)) {
        allocOrStealFused(out, A, ValueType::COMPLEX, mr);
        if (isDiv)
            ops::fusedShiftScaleDivCx(A.complexData(), cB, cs, out.complexDataMut(),
                                      A.numel());
        else
            ops::fusedShiftScaleMulCx(A.complexData(), cB, cs, out.complexDataMut(),
                                      A.numel());
        return true;
    }
    keel::f32 fB = 0.0f, fs = 0.0f;
    if (isFusibleSingleArray(A) && asRealSingleScalar(B, fB) && asRealSingleScalar(s, fs)) {
        allocOrStealFused(out, A, ValueType::SINGLE, mr);
        const keel::f32 *sA = A.singleData();
        keel::f32 *dst = out.singleDataMut();
        const keel::usize len = A.numel();
        if (isDiv) {
            numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize st, keel::usize en) {
                    for (keel::usize i = st; i < en; ++i)
                        dst[i] = (sA[i] - fB) / fs;
                },
                numkit::detail::kElementwiseMaxWorkers);
        } else {
            numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize st, keel::usize en) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    for (keel::usize i = st; i < en; ++i)
                        dst[i] = (sA[i] - fB) * fs;
                },
                numkit::detail::kElementwiseMaxWorkers);
        }
        return true;
    }
    keel::f32 fA = 0.0f;
    if (!isDiv && asRealSingleScalar(A, fA) && isFusibleSingleArray(B) && asRealSingleScalar(s, fs)) {
        allocOrStealFused(out, B, ValueType::SINGLE, mr);
        const keel::f32 *sB = B.singleData();
        keel::f32 *dst = out.singleDataMut();
        const keel::usize len = B.numel();
        numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize st, keel::usize en) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                for (keel::usize i = st; i < en; ++i)
                    dst[i] = (fA - sB[i]) * fs;
            },
            numkit::detail::kElementwiseMaxWorkers);
        return true;
    }
    return false;
}

// Forward declarations of the shared inner-affine facility (defined below, after
// the matchers it reuses). `enum class InnerKind;` is a complete type (fixed
// underlying int), so these by-value-param signatures are valid here; the
// enumerators are only needed in registerFusionRules. Used by the f(inner)
// families that follow (affine-clamp, abs, sq, unary, transcendental).
enum class InnerKind;
keel::Optional<keel::Array<const ASTNode *>> matchInner(const ASTNode *node,
                                                        InnerKind kind);
bool bindInner(const Value *ops, keel::usize n, InnerKind kind, keel::f64 &scale,
               keel::f64 &offset, const Value *&x);
bool bindInnerCx(const Value *ops, keel::usize n, InnerKind kind, keel::c64 &scale,
                 keel::c64 &offset, bool &affine, const Value *&x);

// ---- affine-clamp:  max(lo, min(hi, <inner>)) --------------------------
// Normalize-then-saturate in one pass — reuses fusedAffineClamp with bound
// scale/offset (plain clamp = the a=1,b=0 special case). The inner affine is
// detected by reusing matchAffineAdd/matchAffineSub.

// operands = [lo, hi, <inner-ops>] — lo/hi FIRST (fixed positions) so the
// variable-arity inner (matchInner) follows. expr = clamp(<inner>) to [lo,hi].
keel::Optional<keel::Array<const ASTNode *>>
matchAffineClamp(const ASTNode *node, InnerKind kind, bool minOuter) {
    auto cs = peelClamp(node, minOuter);
    if (!cs || !isPureLeaf(cs->lo) || !isPureLeaf(cs->hi)) return keel::kNullOpt;
    auto inner = matchInner(cs->inner, kind);
    if (!inner) return keel::kNullOpt;
    keel::Array<const ASTNode *> ops{cs->lo, cs->hi};
    ops.append(*inner);
    return ops;                               // [lo, hi, <inner-ops>]
}

// Same bit-exactness as affine (the inner) composed with the clamp kernel's
// fmin/fmax (validated against per-op min/max by the plain-clamp rule).
bool execAffineClamp(const Value *ops, keel::usize n, Value &out,
                     keel::Allocator *mr, InnerKind kind, bool minOuter) {
    if (n < 3) return false;                  // lo, hi, + >=1 inner operand
    const Value &lo = ops[0], &hi = ops[1];
    if (!isRealDoubleScalar(lo) || !isRealDoubleScalar(hi)) return false;
    keel::f64 scale = 0.0, offset = 0.0;
    const Value *x = nullptr;
    if (!bindInner(&ops[2], n - 2, kind, scale, offset, x)) return false;

    allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
    auto kernel = minOuter ? ops::fusedAffineClampMinOuter : ops::fusedAffineClamp;
    kernel(x->doubleData(), scale, offset, lo.toScalar(), hi.toScalar(),
           out.doubleDataMut(), x->numel());
    return true;
}

// ---- abs:  abs(a.*x ± b)  and  abs(x - y) / abs(x - c) ------------------

// single-argument abs(arg) → arg node, else null.
const ASTNode *absArg(const ASTNode *node) {
    const ASTNode *fn = calleeName(node);
    if (!fn || fn->strValue != "abs" || node->children.size() != 2) return nullptr;
    return node->children[1].get();
}

// abs of any affine inner (product/shift/neg), via matchInner on abs's argument.
keel::Optional<keel::Array<const ASTNode *>> matchAbsAffine(const ASTNode *node,
                                                            InnerKind kind) {
    const ASTNode *arg = absArg(node);
    if (!arg) return keel::kNullOpt;
    return matchInner(arg, kind);
}

// abs of a pure subtract `A - B` (covers abs(x-y), abs(x-c), abs(c-x)).
keel::Optional<keel::Array<const ASTNode *>> matchAbsDiff(const ASTNode *node) {
    const ASTNode *arg = absArg(node);
    if (!arg) return keel::kNullOpt;
    const ASTNode *s = asPureSub(arg);
    if (!s) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{s->children[0].get(),
                                        s->children[1].get()};
}

// abs(<inner>) → |scale*x + offset|, inner decoded by bindInner.
bool execAbsAffine(const Value *ops, keel::usize n, Value &out,
                   keel::Allocator *mr, InnerKind kind) {
    keel::f64 scale = 0.0, offset = 0.0;
    const Value *x = nullptr;
    if (bindInner(ops, n, kind, scale, offset, x)) {
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        ops::fusedAbsAffine(x->doubleData(), scale, offset, out.doubleDataMut(),
                            x->numel());
        return true;
    }
    keel::c64 cscale, coffset;
    bool affine = false;
    const Value *cx = nullptr;
    if (bindInnerCx(ops, n, kind, cscale, coffset, affine, cx)) {  // |<inner>| → real
        allocOrStealFused(out, *cx, ValueType::DOUBLE, mr);
        ops::fusedAbsAffineCx(cx->complexData(), cscale, coffset, affine,
                              out.doubleDataMut(), cx->numel());
        return true;
    }
    return false;
}

// operands = [A, B]; expr = abs(A - B). Two same-shape arrays → fusedAbsDiff;
// array-minus-scalar (either side) → fusedAbsAffine (|x-c| == |1*x + (-c)|,
// and |c-x| == |x-c|). Anything else (broadcast, both scalar) declines.
bool execAbsDiff(const Value *ops, keel::usize n, Value &out,
                 keel::Allocator *mr) {
    if (n != 2) return false;
    const Value &A = ops[0], &B = ops[1];
    auto isArr = [](const Value &v) {
        return v.type() == ValueType::DOUBLE && !v.isComplex() &&
               v.numel() >= kFusionMinElems;
    };
    const bool aArr = isArr(A), bArr = isArr(B);
    if (aArr && bArr) {
        if (A.dims() != B.dims()) return false;
        allocOrStealFused(out, A, ValueType::DOUBLE, mr, &B);
        ops::fusedAbsDiff(A.doubleData(), B.doubleData(), out.doubleDataMut(),
                          A.numel());
        return true;
    }
    if (aArr && isRealDoubleScalar(B)) {  // |A - c|
        allocOrStealFused(out, A, ValueType::DOUBLE, mr);
        ops::fusedAbsAffine(A.doubleData(), 1.0, -B.toScalar(),
                            out.doubleDataMut(), A.numel());
        return true;
    }
    if (bArr && isRealDoubleScalar(A)) {  // |c - B| == |B - c|
        allocOrStealFused(out, B, ValueType::DOUBLE, mr);
        ops::fusedAbsAffine(B.doubleData(), 1.0, -A.toScalar(),
                            out.doubleDataMut(), B.numel());
        return true;
    }
    // complex |z - w| (two arrays) and array-scalar |z - c| == |c - z| → real
    // magnitude (genuine subtract then std::abs).
    if (isFusibleComplexArray(A) && isFusibleComplexArray(B) && A.dims() == B.dims()) {
        allocOrStealFused(out, A, ValueType::DOUBLE, mr, &B);
        ops::fusedAbsDiffCx(A.complexData(), B.complexData(), out.doubleDataMut(),
                            A.numel());
        return true;
    }
    keel::c64 csc;
    if (isFusibleComplexArray(A) && asComplexScalar(B, csc)) {   // |z - c|
        allocOrStealFused(out, A, ValueType::DOUBLE, mr);
        ops::fusedAbsDiffScalarCx(A.complexData(), csc, out.doubleDataMut(), A.numel());
        return true;
    }
    if (isFusibleComplexArray(B) && asComplexScalar(A, csc)) {   // |c - z| == |z - c|
        allocOrStealFused(out, B, ValueType::DOUBLE, mr);
        ops::fusedAbsDiffScalarCx(B.complexData(), csc, out.doubleDataMut(), B.numel());
        return true;
    }
    return false;
}

// ---- shared inner-affine: the argument of f(<inner>) reduced to scale*x+offset
// Lets every f(inner) idiom (unary, transcendental, …) cover the full spread of
// affine spellings — product `a.*x`, product±leaf `a.*x±b`, and bare shift
// `x±c` — through one matcher + one decoder, instead of a rule per spelling.
// Each kind is structurally disjoint (the matcher distinguishes product vs leaf
// children), so a given inner node matches at most one kind.
enum class InnerKind { ProductAdd, ProductSub, Product, ShiftAdd, ShiftSub, NegLeaf };

keel::Optional<keel::Array<const ASTNode *>> matchInner(const ASTNode *node,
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
bool bindInner(const Value *ops, keel::usize n, InnerKind kind, keel::f64 &scale,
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

bool bindInnerF32(const Value *ops, keel::usize n, InnerKind kind, keel::f32 &scale,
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
bool bindInnerCx(const Value *ops, keel::usize n, InnerKind kind, keel::c64 &scale,
                 keel::c64 &offset, bool &affine, const Value *&x) {
    switch (kind) {
        case InnerKind::ProductAdd:
        case InnerKind::ProductSub: {
            if (n != 3) return false;
            keel::c64 off;
            if (!asComplexScalar(ops[2], off)) return false;
            if (!bindAffineProductCx(ops[0], ops[1], scale, x)) return false;
            offset = (kind == InnerKind::ProductSub) ? -off : off;
            affine = true;
            return true;
        }
        case InnerKind::Product: {
            if (n != 2 || !bindAffineProductCx(ops[0], ops[1], scale, x)) return false;
            offset = keel::c64(0.0, 0.0);
            affine = true;
            return true;
        }
        case InnerKind::ShiftAdd: {                                  // z+c / c+z
            if (n != 2) return false;
            const Value &u = ops[0], &v = ops[1];
            keel::c64 c;
            if (isFusibleComplexArray(u) && asComplexScalar(v, c)) { x = &u; scale = keel::c64(1.0, 0.0); offset = c; affine = false; return true; }
            if (isFusibleComplexArray(v) && asComplexScalar(u, c)) { x = &v; scale = keel::c64(1.0, 0.0); offset = c; affine = false; return true; }
            return false;
        }
        case InnerKind::ShiftSub: {                                  // z-c / c-z
            if (n != 2) return false;
            const Value &u = ops[0], &v = ops[1];  // expr = u - v
            keel::c64 c;
            if (isFusibleComplexArray(u) && asComplexScalar(v, c)) { x = &u; scale = keel::c64(1.0, 0.0);  offset = -c; affine = false; return true; }
            if (isFusibleComplexArray(v) && asComplexScalar(u, c)) { x = &v; scale = keel::c64(-1.0, 0.0); offset = c;  affine = false; return true; }
            return false;
        }
        case InnerKind::NegLeaf: {                                   // -z
            if (n != 1 || !isFusibleComplexArray(ops[0])) return false;
            x = &ops[0]; scale = keel::c64(-1.0, 0.0); offset = keel::c64(0.0, 0.0); affine = false;
            return true;
        }
    }
    return false;
}

// All InnerKinds, for registering f(inner) rules across every affine spelling.
constexpr InnerKind kAllInnerKinds[] = {
    InnerKind::ProductAdd, InnerKind::ProductSub, InnerKind::Product,
    InnerKind::ShiftAdd, InnerKind::ShiftSub, InnerKind::NegLeaf};

// Same minus ShiftSub — for the sq/abs families, whose `_diff` rule already owns
// the leaf-leaf subtract `(A-B)` (covering BOTH two arrays and array-scalar). If
// sq/abs also took ShiftSub it would structurally match `(x-y).^2`/`abs(x-y)`
// then decline at runtime (two arrays, no scalar), and first-match-declines
// would block the `_diff` rule. So they skip it and stay disjoint.
constexpr InnerKind kInnerKindsNoShiftSub[] = {
    InnerKind::ProductAdd, InnerKind::ProductSub, InnerKind::Product,
    InnerKind::ShiftAdd, InnerKind::NegLeaf};

// ---- div-inner: f(x./d) / f((x-c)./d). A separate facility from the affine
// InnerKinds — x./d is NOT scale*x+offset bit-exactly (1/d would round), so it
// routes to the dedicated fusedUnaryShiftDiv / fusedTransShiftDiv kernels.

// `(A-B)./d` → [A,B,d]; `x./d` → [x,d]. `/` accepted (scalar d ≡ `./`).
// Also accepts pure scalar expressions for `d` (such as `max(hi - lo, 1)`).
keel::Optional<keel::Array<const ASTNode *>> matchDivArg(const ASTNode *node) {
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
bool bindDivInner(const Value *ops, keel::usize n, keel::f64 &sub, keel::f64 &div,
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

bool bindDivInnerF32(const Value *ops, keel::usize n, keel::f32 &sub, keel::f32 &div,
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
bool bindDivInnerCx(const Value *ops, keel::usize n, keel::c64 &sub, keel::c64 &div,
                    const Value *&x) {
    if (n == 3) {
        const Value &A = ops[0], &B = ops[1], &d = ops[2];
        keel::c64 cs, cd;
        if (!asComplexScalar(d, cd)) return false;
        if (isFusibleComplexArray(A) && asComplexScalar(B, cs)) {  // (z-c)/d
            x = &A; sub = cs; div = cd; return true;
        }
        if (isFusibleComplexArray(B) && asComplexScalar(A, cs)) {  // (c-z)/d → (z-c)/(-d)
            x = &B; sub = cs; div = -cd; return true;
        }
        return false;
    }
    if (n == 2) {
        const Value &X = ops[0], &d = ops[1];
        keel::c64 cd;
        if (isFusibleComplexArray(X) && asComplexScalar(d, cd)) {
            x = &X; sub = keel::c64(0.0, 0.0); div = cd; return true;
        }
        return false;
    }
    return false;
}

keel::Optional<keel::Array<const ASTNode *>>
matchAffineClampDiv(const ASTNode *node, bool minOuter) {
    auto cs = peelClamp(node, minOuter);
    if (!cs || !isPureLeaf(cs->lo) || !isPureLeaf(cs->hi)) return keel::kNullOpt;
    auto inner = matchDivArg(cs->inner);
    if (!inner) return keel::kNullOpt;
    keel::Array<const ASTNode *> ops{cs->lo, cs->hi};
    ops.append(*inner);
    return ops;                                // [lo, hi, <div-arg-ops>]
}

bool execAffineClampDiv(const Value *ops, keel::usize n, Value &out,
                        keel::Allocator *mr, bool minOuter) {
    if (n < 3) return false;                   // lo, hi, + >=1 div-arg operand
    const Value &lo = ops[0], &hi = ops[1];
    if (!isRealDoubleScalar(lo) || !isRealDoubleScalar(hi)) return false;
    keel::f64 sub = 0.0, div = 0.0;
    const Value *x = nullptr;
    if (!bindDivInner(&ops[2], n - 2, sub, div, x)) return false;
    allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
    auto kernel = minOuter ? ops::fusedAffineClampMinOuterShiftDiv
                           : ops::fusedAffineClampShiftDiv;
    kernel(x->doubleData(), sub, div, lo.toScalar(), hi.toScalar(),
           out.doubleDataMut(), x->numel());
    return true;
}

// ---- unary-affine:  f(<inner>),  f ∈ {sqrt, floor, ceil} ---------------
// A unary whose SIMD form is bit-identical to libm (sqrt correctly-rounded,
// floor/ceil exact). exp/log/sin… are NOT here — Highway's polynomial differs
// from libm by a few ULP (the transcendental kernel handles those separately).

// fname(arg) single-arg call → arg node, else null.
const ASTNode *unaryCallArg(const ASTNode *node, const char *fname) {
    const ASTNode *fn = calleeName(node);
    if (!fn || fn->strValue != fname || node->children.size() != 2) return nullptr;
    return node->children[1].get();
}

bool execUnaryAffine(const Value *ops, keel::usize n, Value &out,
                     keel::Allocator *mr, InnerKind kind,
                     numkit::ops::UnaryAffineFn fn) {
    keel::f64 scale = 0.0, offset = 0.0;
    const Value *x = nullptr;
    if (bindInner(ops, n, kind, scale, offset, x)) {
        const keel::usize N = x->numel();
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        if (fn == numkit::ops::UnaryAffineFn::Sqrt) {
            if (!ops::tryFusedUnaryAffine(x->doubleData(), scale, offset, fn,
                                          out.doubleDataMut(), N)) {
                out = Value();
                return false;  // negative real → complex per-op path
            }
        } else {
            ops::fusedUnaryAffine(x->doubleData(), scale, offset, fn,
                                  out.doubleDataMut(), N);
        }
        return true;
    }
    {
        keel::f32 fscale = 0.0f, foffset = 0.0f;
        const Value *sx = nullptr;
        if (bindInnerF32(ops, n, kind, fscale, foffset, sx)) {
            const keel::usize N = sx->numel();
            allocOrStealFused(out, *sx, ValueType::SINGLE, mr);
            if (fn == numkit::ops::UnaryAffineFn::Sqrt) {
                if (!ops::tryFusedUnaryAffine(sx->singleData(), fscale, foffset, fn,
                                              out.singleDataMut(), N)) {
                    out = Value();
                    return false;
                }
            } else {
                ops::fusedUnaryAffine(sx->singleData(), fscale, foffset, fn,
                                      out.singleDataMut(), N);
            }
            return true;
        }
    }
    // complex array: sqrt → whole-complex std::sqrt (total, no domain decline);
    // floor/ceil/fix/round → component-wise (nk's per-op complex rounding).
    {
        keel::c64 cscale, coffset;
        bool affine = false;
        const Value *cx = nullptr;
        if (bindInnerCx(ops, n, kind, cscale, coffset, affine, cx)) {
            allocOrStealFused(out, *cx, ValueType::COMPLEX, mr);
            if (fn == numkit::ops::UnaryAffineFn::Sqrt)
                ops::fusedSqrtAffineCx(cx->complexData(), cscale, coffset, affine,
                                       out.complexDataMut(), cx->numel());
            else
                ops::fusedRoundLikeAffineCx(cx->complexData(), cscale, coffset,
                                            affine, fn, out.complexDataMut(),
                                            cx->numel());
            return true;
        }
    }
    return false;
}

// f((x-sub)/div) for f ∈ {sqrt, floor, ceil}. sqrt declines on a negative inner.
bool execUnaryDiv(const Value *ops, keel::usize n, Value &out,
                  keel::Allocator *mr, numkit::ops::UnaryAffineFn fn) {
    keel::f64 sub = 0.0, div = 0.0;
    const Value *x = nullptr;
    if (bindDivInner(ops, n, sub, div, x)) {
        const keel::usize N = x->numel();
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        if (fn == numkit::ops::UnaryAffineFn::Sqrt) {
            if (!ops::tryFusedUnaryShiftDiv(x->doubleData(), sub, div, fn,
                                            out.doubleDataMut(), N)) {
                out = Value();
                return false;
            }
        } else {
            ops::fusedUnaryShiftDiv(x->doubleData(), sub, div, fn,
                                    out.doubleDataMut(), N);
        }
        return true;
    }
    {
        keel::f32 fsub = 0.0f, fdiv = 0.0f;
        const Value *sx = nullptr;
        if (bindDivInnerF32(ops, n, fsub, fdiv, sx)) {
            const keel::usize N = sx->numel();
            allocOrStealFused(out, *sx, ValueType::SINGLE, mr);
            if (fn == numkit::ops::UnaryAffineFn::Sqrt) {
                if (!ops::tryFusedUnaryShiftDiv(sx->singleData(), fsub, fdiv, fn,
                                                out.singleDataMut(), N)) {
                    out = Value();
                    return false;
                }
            } else {
                ops::fusedUnaryShiftDiv(sx->singleData(), fsub, fdiv, fn,
                                        out.singleDataMut(), N);
            }
            return true;
        }
    }
    {     // complex sqrt(z./d) (whole-complex) / floor/ceil/fix/round (component-wise)
        keel::c64 csub, cdiv;
        const Value *cx = nullptr;
        if (bindDivInnerCx(ops, n, csub, cdiv, cx)) {
            allocOrStealFused(out, *cx, ValueType::COMPLEX, mr);
            if (fn == numkit::ops::UnaryAffineFn::Sqrt)
                ops::fusedSqrtShiftDivCx(cx->complexData(), csub, cdiv,
                                         out.complexDataMut(), cx->numel());
            else
                ops::fusedRoundLikeShiftDivCx(cx->complexData(), csub, cdiv, fn,
                                              out.complexDataMut(), cx->numel());
            return true;
        }
    }
    return false;
}

// ---- square / magnitude:  (a.*x±b).^2,  (x-y).^2,  sqrt(x.^2+y.^2) ------
// All keyed on `.^ 2` literal nodes (the AST is unchanged by the x.^2==x.*x
// runtime fast-path), and bit-exact because each square is a plain Mul.

// node iff it is `base .^ 2` (literal exponent 2) → base, else null.
const ASTNode *asSquare(const ASTNode *node) {
    if (node->type != NodeType::BINARY_OP || node->strValue != ".^" ||
        node->children.size() != 2)
        return nullptr;
    const ASTNode *e = node->children[1].get();
    if (e->type != NodeType::NUMBER_LITERAL || e->numValue != 2.0) return nullptr;
    return node->children[0].get();
}

// (<inner>).^2 — square of any affine inner (product/shift/neg), via matchInner.
keel::Optional<keel::Array<const ASTNode *>> matchSqAffine(const ASTNode *node,
                                                           InnerKind kind) {
    const ASTNode *base = asSquare(node);
    if (!base) return keel::kNullOpt;
    return matchInner(base, kind);
}

// (A - B).^2 — square of a pure subtract (SSE term, squared deviation).
keel::Optional<keel::Array<const ASTNode *>> matchSqDiff(const ASTNode *node) {
    const ASTNode *base = asSquare(node);
    if (!base) return keel::kNullOpt;
    const ASTNode *s = asPureSub(base);
    if (!s) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{s->children[0].get(),
                                        s->children[1].get()};
}

// sqrt(x.^2 + y.^2) — magnitude of two pure-leaf arrays.
keel::Optional<keel::Array<const ASTNode *>> matchSqrtSumSq(const ASTNode *node) {
    const ASTNode *arg = unaryCallArg(node, "sqrt");
    if (!arg) return keel::kNullOpt;
    const ASTNode *add = asBinOp(arg, "+");
    if (!add) return keel::kNullOpt;
    const ASTNode *bx = asSquare(add->children[0].get());
    const ASTNode *by = asSquare(add->children[1].get());
    if (!bx || !by || !isPureLeaf(bx) || !isPureLeaf(by)) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{bx, by};
}

bool execSqAffine(const Value *ops, keel::usize n, Value &out,
                  keel::Allocator *mr, InnerKind kind) {
    keel::f64 scale = 0.0, offset = 0.0;
    const Value *x = nullptr;
    if (bindInner(ops, n, kind, scale, offset, x)) {
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        ops::fusedSqAffine(x->doubleData(), scale, offset, out.doubleDataMut(),
                           x->numel());
        return true;
    }
    keel::c64 cscale, coffset;
    bool affine = false;
    const Value *cx = nullptr;
    if (bindInnerCx(ops, n, kind, cscale, coffset, affine, cx)) {  // (<inner>).^2
        allocOrStealFused(out, *cx, ValueType::COMPLEX, mr);
        ops::fusedSqAffineCx(cx->complexData(), cscale, coffset, affine,
                             out.complexDataMut(), cx->numel());
        return true;
    }
    return false;
}

// (A - B).^2: two same-shape arrays → fusedSqDiff; array-minus-scalar either
// way → fusedSqAffine(arr, 1, -c) (squaring makes (x-c)^2 == (c-x)^2).
bool execSqDiff(const Value *ops, keel::usize n, Value &out,
                keel::Allocator *mr) {
    if (n != 2) return false;
    const Value &A = ops[0], &B = ops[1];
    auto isArr = [](const Value &v) {
        return v.type() == ValueType::DOUBLE && !v.isComplex() &&
               v.numel() >= kFusionMinElems;
    };
    const bool aArr = isArr(A), bArr = isArr(B);
    if (aArr && bArr) {
        if (A.dims() != B.dims()) return false;
        allocOrStealFused(out, A, ValueType::DOUBLE, mr, &B);
        ops::fusedSqDiff(A.doubleData(), B.doubleData(), out.doubleDataMut(),
                         A.numel());
        return true;
    }
    if (aArr && isRealDoubleScalar(B)) {
        allocOrStealFused(out, A, ValueType::DOUBLE, mr);
        ops::fusedSqAffine(A.doubleData(), 1.0, -B.toScalar(),
                           out.doubleDataMut(), A.numel());
        return true;
    }
    if (bArr && isRealDoubleScalar(A)) {
        allocOrStealFused(out, B, ValueType::DOUBLE, mr);
        ops::fusedSqAffine(B.doubleData(), 1.0, -A.toScalar(),
                           out.doubleDataMut(), B.numel());
        return true;
    }
    // complex (z - w).^2 (two arrays) and array-scalar (z-c).^2 / (c-z).^2 — the
    // dedicated complex diff kernels do a genuine subtract then std::pow(·,2).
    if (isFusibleComplexArray(A) && isFusibleComplexArray(B) && A.dims() == B.dims()) {
        allocOrStealFused(out, A, ValueType::COMPLEX, mr, &B);
        ops::fusedSqDiffCx(A.complexData(), B.complexData(), out.complexDataMut(),
                           A.numel());
        return true;
    }
    keel::c64 csc;
    if (isFusibleComplexArray(A) && asComplexScalar(B, csc)) {   // (z - c).^2
        allocOrStealFused(out, A, ValueType::COMPLEX, mr);
        ops::fusedSqDiffScalarCx(A.complexData(), csc, /*rev=*/false,
                                 out.complexDataMut(), A.numel());
        return true;
    }
    if (isFusibleComplexArray(B) && asComplexScalar(A, csc)) {   // (c - z).^2
        allocOrStealFused(out, B, ValueType::COMPLEX, mr);
        ops::fusedSqDiffScalarCx(B.complexData(), csc, /*rev=*/true,
                                 out.complexDataMut(), B.numel());
        return true;
    }
    return false;
}

// (x./d).^2 / ((x-c)./d).^2 — square of a divide-inner (squared z-score). The
// div-arg (matchDivArg) is structurally disjoint from matchInner (asPureProduct
// rejects `./`), so sq_div never collides with sq_affine/sq_diff.
bool execSqDivInner(const Value *ops, keel::usize n, Value &out,
                    keel::Allocator *mr) {
    keel::f64 sub = 0.0, div = 0.0;
    const Value *x = nullptr;
    if (bindDivInner(ops, n, sub, div, x)) {
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        ops::fusedSqShiftDiv(x->doubleData(), sub, div, out.doubleDataMut(),
                             x->numel());
        return true;
    }
    keel::c64 csub, cdiv;
    const Value *cx = nullptr;
    if (bindDivInnerCx(ops, n, csub, cdiv, cx)) {   // ((z-c)./d).^2 complex
        allocOrStealFused(out, *cx, ValueType::COMPLEX, mr);
        ops::fusedSqShiftDivCx(cx->complexData(), csub, cdiv, out.complexDataMut(),
                               cx->numel());
        return true;
    }
    return false;
}

// abs(x./d) / abs((x-c)./d) — abs of a divide-inner (the abs counterpart of
// execSqDivInner; defined here, next to it, because both need bindDivInner from
// the div-inner facility above). matchDivArg is disjoint from matchInner /
// asPureSub, so abs_div never collides with abs_affine / abs_diff.
bool execAbsDivInner(const Value *ops, keel::usize n, Value &out,
                     keel::Allocator *mr) {
    keel::f64 sub = 0.0, div = 0.0;
    const Value *x = nullptr;
    if (bindDivInner(ops, n, sub, div, x)) {
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        ops::fusedAbsShiftDiv(x->doubleData(), sub, div, out.doubleDataMut(),
                              x->numel());
        return true;
    }
    keel::c64 csub, cdiv;
    const Value *cx = nullptr;
    if (bindDivInnerCx(ops, n, csub, cdiv, cx)) {   // |z./d| → real out
        allocOrStealFused(out, *cx, ValueType::DOUBLE, mr);
        ops::fusedAbsShiftDivCx(cx->complexData(), csub, cdiv, out.doubleDataMut(),
                                cx->numel());
        return true;
    }
    return false;
}

bool execSqrtSumSq(const Value *ops, keel::usize n, Value &out,
                   keel::Allocator *mr) {
    if (n != 2) return false;
    const Value &x = ops[0], &y = ops[1];
    auto isArr = [](const Value &v) {
        return v.type() == ValueType::DOUBLE && !v.isComplex() &&
               v.numel() >= kFusionMinElems;
    };
    if (isArr(x) && isArr(y) && x.dims() == y.dims()) {
        allocOrStealFused(out, x, ValueType::DOUBLE, mr, &y);
        ops::fusedSqrtSumSq(x.doubleData(), y.doubleData(), out.doubleDataMut(),
                            x.numel());
        return true;
    }
    // complex sqrt(z.^2 + w.^2) → std::sqrt(pow(z,2)+pow(w,2)) (complex out).
    if (isFusibleComplexArray(x) && isFusibleComplexArray(y) && x.dims() == y.dims()) {
        allocOrStealFused(out, x, ValueType::COMPLEX, mr, &y);
        ops::fusedSqrtSumSqCx(x.complexData(), y.complexData(),
                              out.complexDataMut(), x.numel());
        return true;
    }
    if (isFusibleSingleArray(x) && isFusibleSingleArray(y) && x.dims() == y.dims()) {
        allocOrStealFused(out, x, ValueType::SINGLE, mr, &y);
        const keel::f32 *sx = x.singleData();
        const keel::f32 *sy = y.singleData();
        keel::f32 *dst = out.singleDataMut();
        const keel::usize len = x.numel();
        numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                for (keel::usize i = s; i < e; ++i) {
                    const keel::f32 vx = sx[i];
                    const keel::f32 vy = sy[i];
                    dst[i] = keel::sqrt(vx * vx + vy * vy);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return true;
    }
    return false;
}

// ---- soft-threshold:  sign(x) .* max(0, abs(x) - t) --------------------
// Wavelet/L1 shrinkage. A fixed multi-node shape; the sign(x) and abs(x) must
// refer to the SAME variable so re-evaluating the (identifier) operand on a
// declined fallback is safe and identical.

bool isZeroLiteral(const ASTNode *n) {
    return n->type == NodeType::NUMBER_LITERAL && n->numValue == 0.0;
}
bool sameIdentifier(const ASTNode *a, const ASTNode *b) {
    return a->type == NodeType::IDENTIFIER && b->type == NodeType::IDENTIFIER &&
           a->strValue == b->strValue;
}

keel::Optional<keel::Array<const ASTNode *>> matchSoftThreshold(const ASTNode *node) {
    const ASTNode *mul = asBinOp(node, ".*");
    if (!mul) return keel::kNullOpt;
    // one factor is sign(x), the other max(0, abs(x)-t) (either order).
    const ASTNode *c0 = mul->children[0].get(), *c1 = mul->children[1].get();
    const ASTNode *signX = unaryCallArg(c0, "sign");
    const ASTNode *maxNode = c1;
    if (!signX) { signX = unaryCallArg(c1, "sign"); maxNode = c0; }
    if (!signX) return keel::kNullOpt;
    // maxNode = max(0, abs(x)-t) / max(abs(x)-t, 0).
    const ASTNode *mxName = calleeName(maxNode);
    if (!mxName || mxName->strValue != "max" || maxNode->children.size() != 3)
        return keel::kNullOpt;
    const ASTNode *ma = maxNode->children[1].get(), *mb = maxNode->children[2].get();
    const ASTNode *sub = isZeroLiteral(ma) ? mb : (isZeroLiteral(mb) ? ma : nullptr);
    if (!sub) return keel::kNullOpt;
    const ASTNode *subN = asBinOp(sub, "-");           // must be abs(x) - t
    if (!subN) return keel::kNullOpt;
    const ASTNode *absX = unaryCallArg(subN->children[0].get(), "abs");
    const ASTNode *t = subN->children[1].get();
    if (!absX || !isPureLeaf(t) || !sameIdentifier(signX, absX)) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{signX, t};     // [x, t]
}

bool execSoftThreshold(const Value *ops, keel::usize n, Value &out,
                       keel::Allocator *mr) {
    if (n != 2) return false;
    const Value &x = ops[0], &t = ops[1];
    if (!isRealDoubleScalar(t)) return false;        // threshold is real
    if (x.type() == ValueType::DOUBLE && !x.isComplex() &&
        x.numel() >= kFusionMinElems) {
        allocOrStealFused(out, x, ValueType::DOUBLE, mr);
        ops::fusedSoftThreshold(x.doubleData(), t.toScalar(), out.doubleDataMut(),
                                x.numel());
        return true;
    }
    if (isFusibleComplexArray(x)) {                  // sign(z).*max(0,|z|-t) → complex
        allocOrStealFused(out, x, ValueType::COMPLEX, mr);
        ops::fusedSoftThresholdCx(x.complexData(), t.toScalar(),
                                  out.complexDataMut(), x.numel());
        return true;
    }
    return false;
}

// ---- transcendental-affine:  f(<inner>) ---------------------------------
// Always-real f (exp/expm1/sin/cos/tan/tanh/sinh/cosh/atan/asinh) fuse
// unconditionally; the complex-promoting f use single-pass tryFusedTransAffine
// / tryFusedTransShiftDiv so there is zero scalar pre-scan overhead.

// Whether f promotes to complex anywhere — a fast skip so the common always-real
// transcendentals run without domain checks.
bool transDomainRestricted(numkit::ops::TransAffineFn fn) {
    using TF = numkit::ops::TransAffineFn;
    switch (fn) {
        case TF::Log: case TF::Log2: case TF::Log10:
        case TF::Log1p: case TF::Acosh:
        case TF::Asin: case TF::Acos: case TF::Atanh: return true;
        default: return false;
    }
}

bool execTransAffine(const Value *ops, keel::usize n, Value &out,
                     keel::Allocator *mr, InnerKind kind,
                     numkit::ops::TransAffineFn fn) {
    keel::f64 scale = 0.0, offset = 0.0;
    const Value *x = nullptr;
    if (bindInner(ops, n, kind, scale, offset, x)) {
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        if (transDomainRestricted(fn)) {
            if (!ops::tryFusedTransAffine(x->doubleData(), scale, offset, fn,
                                          out.doubleDataMut(), x->numel())) {
                out = Value();
                return false;  // outside real domain → MATLAB complex; per-op handles it
            }
        } else {
            ops::fusedTransAffine(x->doubleData(), scale, offset, fn,
                                  out.doubleDataMut(), x->numel());
        }
        return true;
    }
    {
        keel::f32 fscale = 0.0f, foffset = 0.0f;
        const Value *sx = nullptr;
        if (bindInnerF32(ops, n, kind, fscale, foffset, sx)) {
            allocOrStealFused(out, *sx, ValueType::SINGLE, mr);
            if (transDomainRestricted(fn)) {
                if (!ops::tryFusedTransAffine(sx->singleData(), fscale, foffset, fn,
                                              out.singleDataMut(), sx->numel())) {
                    out = Value();
                    return false;
                }
            } else {
                ops::fusedTransAffine(sx->singleData(), fscale, foffset, fn,
                                      out.singleDataMut(), sx->numel());
            }
            return true;
        }
    }
    // complex array: f(a.*z ± b). Complex is total (no domain decline); expm1
    // (= exp(z)-1) is now supported per-op, so it fuses like the rest.
    {
        keel::c64 cscale, coffset;
        bool affine = false;
        const Value *cx = nullptr;
        if (bindInnerCx(ops, n, kind, cscale, coffset, affine, cx)) {
            allocOrStealFused(out, *cx, ValueType::COMPLEX, mr);
            ops::fusedTransAffineCx(cx->complexData(), cscale, coffset, affine, fn,
                                    out.complexDataMut(), cx->numel());
            return true;
        }
    }
    // Complex coefficient + real array for exp(cscale * x + coffset): Euler sincos!
    if (fn == numkit::ops::TransAffineFn::Exp) {
        auto bindRealArrCxCoeff = [&](keel::c64 &cscale, keel::c64 &coffset, const Value *&rx) -> bool {
            auto isRealArr = [](const Value &v) noexcept -> bool {
                return (v.type() == ValueType::DOUBLE || v.type() == ValueType::SINGLE)
                    && !v.isComplex() && v.numel() >= kFusionMinElems;
            };
            auto bindProd = [&](const Value &c0, const Value &c1) -> bool {
                if (isRealArr(c1) && c0.isScalar() && c0.isComplex() && !c0.isSingleComplex()) {
                    cscale = c0.toComplex(); rx = &c1; return true;
                }
                if (isRealArr(c0) && c1.isScalar() && c1.isComplex() && !c1.isSingleComplex()) {
                    cscale = c1.toComplex(); rx = &c0; return true;
                }
                return false;
            };
            if (kind == InnerKind::Product && n == 2 && bindProd(ops[0], ops[1])) {
                coffset = keel::c64(0.0, 0.0);
                return true;
            }
            if ((kind == InnerKind::ProductAdd || kind == InnerKind::ProductSub) && n == 3) {
                keel::c64 off;
                if (asComplexScalar(ops[2], off) && bindProd(ops[0], ops[1])) {
                    coffset = (kind == InnerKind::ProductSub) ? -off : off;
                    return true;
                }
            }
            return false;
        };
        keel::c64 cscale{}, coffset{};
        const Value *rx = nullptr;
        if (bindRealArrCxCoeff(cscale, coffset, rx)) {
            const keel::usize N = rx->numel();
            const bool isSgl = (rx->type() == ValueType::SINGLE);
            allocOrStealFused(out, *rx, ValueType::COMPLEX, mr);
            out.setSingleComplex(isSgl);
            keel::c64 *dst = out.complexDataMut();
            constexpr keel::usize kEulerTile = 256u;
            if (!isSgl && cscale.real() == 0.0 && coffset.real() == 0.0) {
                const keel::f64 *src = rx->doubleData();
                const keel::f64 w    = cscale.imag();
                const keel::f64 b0   = coffset.imag();
                numkit::detail::parallel_for(N, numkit::detail::kTranscendentalThreshold,
                    [=](keel::usize s, keel::usize e) {
                        keel::f64 th[kEulerTile], sn[kEulerTile], cs[kEulerTile];
                        for (keel::usize base = s; base < e; base += kEulerTile) {
                            const keel::usize blk = keel::min<keel::usize>(kEulerTile, e - base);
                            bool allFin = true;
                            for (keel::usize k = 0u; k < blk; ++k) {
                                const keel::f64 t = w * src[base + k] + b0;
                                th[k] = t;
                                if (!keel::is_finite(t)) allFin = false;
                            }
                            if (allFin) {
                                keel::vmath::sincos<keel::f64>(th, sn, cs, blk);
                                for (keel::usize k = 0u; k < blk; ++k)
                                    dst[base + k] = keel::c64(cs[k], sn[k]);
                            } else {
                                for (keel::usize k = 0u; k < blk; ++k)
                                    dst[base + k] = keel::exp(keel::c64(0.0, th[k]));
                            }
                        }
                    });
                return true;
            }
            if (!isSgl) {
                const keel::f64 *src = rx->doubleData();
                numkit::detail::parallel_for(N, numkit::detail::kTranscendentalThreshold,
                    [=](keel::usize s, keel::usize e) {
                        keel::c64 tile[kEulerTile];
                        for (keel::usize base = s; base < e; base += kEulerTile) {
                            const keel::usize blk = keel::min<keel::usize>(kEulerTile, e - base);
                            for (keel::usize k = 0u; k < blk; ++k) {
                                const keel::f64 xv = src[base + k];
                                tile[k] = keel::c64(cscale.real() * xv + coffset.real(),
                                                    cscale.imag() * xv + coffset.imag());
                            }
                            keel::vmath::exp<keel::c64>(tile, dst + base, blk);
                        }
                    });
                return true;
            }
            // SINGLE real array with pure-imaginary scalar:
            if (cscale.real() == 0.0 && coffset.real() == 0.0) {
                const keel::f32 *src = rx->singleData();
                const keel::f32 w    = keel::as<keel::f32>(cscale.imag());
                const keel::f32 b0   = keel::as<keel::f32>(coffset.imag());
                numkit::detail::parallel_for(N, numkit::detail::kTranscendentalThreshold,
                    [=](keel::usize s, keel::usize e) {
                        keel::f32 th[kEulerTile], sn[kEulerTile], cs[kEulerTile];
                        for (keel::usize base = s; base < e; base += kEulerTile) {
                            const keel::usize blk = keel::min<keel::usize>(kEulerTile, e - base);
                            bool allFin = true;
                            for (keel::usize k = 0u; k < blk; ++k) {
                                const keel::f32 t = w * src[base + k] + b0;
                                th[k] = t;
                                if (!keel::is_finite(t)) allFin = false;
                            }
                            if (allFin) {
                                keel::vmath::sincos<keel::f32>(th, sn, cs, blk);
                                for (keel::usize k = 0u; k < blk; ++k)
                                    dst[base + k] = keel::c64(keel::as<keel::f64>(cs[k]),
                                                              keel::as<keel::f64>(sn[k]));
                            } else {
                                for (keel::usize k = 0u; k < blk; ++k)
                                    dst[base + k] = keel::exp(keel::c64(0.0, keel::as<keel::f64>(th[k])));
                            }
                        }
                    });
                return true;
            }
        }
    }
    return false;
}

// f((x-sub)/div) for a transcendental f.
bool execTransDiv(const Value *ops, keel::usize n, Value &out,
                  keel::Allocator *mr, numkit::ops::TransAffineFn fn) {
    keel::f64 sub = 0.0, div = 0.0;
    const Value *x = nullptr;
    if (bindDivInner(ops, n, sub, div, x)) {
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        if (transDomainRestricted(fn)) {
            if (!ops::tryFusedTransShiftDiv(x->doubleData(), sub, div, fn,
                                            out.doubleDataMut(), x->numel())) {
                out = Value();
                return false;
            }
        } else {
            ops::fusedTransShiftDiv(x->doubleData(), sub, div, fn, out.doubleDataMut(),
                                    x->numel());
        }
        return true;
    }
    {
        keel::f32 fsub = 0.0f, fdiv = 0.0f;
        const Value *sx = nullptr;
        if (bindDivInnerF32(ops, n, fsub, fdiv, sx)) {
            allocOrStealFused(out, *sx, ValueType::SINGLE, mr);
            if (transDomainRestricted(fn)) {
                if (!ops::tryFusedTransShiftDiv(sx->singleData(), fsub, fdiv, fn,
                                                out.singleDataMut(), sx->numel())) {
                    out = Value();
                    return false;
                }
            } else {
                ops::fusedTransShiftDiv(sx->singleData(), fsub, fdiv, fn,
                                        out.singleDataMut(), sx->numel());
            }
            return true;
        }
    }
    {     // complex f(z./d) / f((z-c)./d) — total, incl. expm1 = exp(z)-1
        keel::c64 csub, cdiv;
        const Value *cx = nullptr;
        if (bindDivInnerCx(ops, n, csub, cdiv, cx)) {
            allocOrStealFused(out, *cx, ValueType::COMPLEX, mr);
            ops::fusedTransShiftDivCx(cx->complexData(), csub, cdiv, fn,
                                      out.complexDataMut(), cx->numel());
            return true;
        }
    }
    return false;
}

// ---- abs(X).^2 and real(sum(conj(A) .* B, dim)) --------------------------

bool isPureFusableExpr(const ASTNode *n, keel::i32 depth = 0) {
    if (!n || depth > 8) return false;
    if (isPureLeaf(n)) return true;
    if (n->type == NodeType::UNARY_OP && n->children.size() == 1) {
        const auto &op = n->strValue;
        if (op == "-" || op == "+" || op == "'" || op == ".'")
            return isPureFusableExpr(n->children[0].get(), depth + 1);
        return false;
    }
    if (n->type == NodeType::BINARY_OP && n->children.size() == 2) {
        const auto &op = n->strValue;
        if (op == "+" || op == "-" || op == "*" || op == ".*" || op == "/" || op == "./")
            return isPureFusableExpr(n->children[0].get(), depth + 1)
                && isPureFusableExpr(n->children[1].get(), depth + 1);
        return false;
    }
    if (n->type == NodeType::CALL && !n->children.empty()) {
        if (n->children.size() == 2 && n->children[1]->type == NodeType::COLON_EXPR &&
            n->children[1]->children.empty())
            return isPureLeaf(n->children[0].get());
        const ASTNode *fn = calleeName(n);
        if (!fn) return false;
        const auto &s = fn->strValue;
        if (s == "reshape" || s == "real" || s == "imag" || s == "conj") {
            for (keel::usize k = 1; k < n->children.size(); ++k)
                if (!isPureFusableExpr(n->children[k].get(), depth + 1))
                    return false;
            return true;
        }
    }
    return false;
}

keel::Optional<keel::Array<const ASTNode *>> matchAbsSq(const ASTNode *node) {
    const ASTNode *base = asSquare(node);
    if (!base) return keel::kNullOpt;
    const ASTNode *arg = unaryCallArg(base, "abs");
    if (!arg || !isPureFusableExpr(arg)) return keel::kNullOpt;
    return keel::Array<const ASTNode *>{arg};
}

bool execAbsSq(const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
    if (n != 1) return false;
    const Value &x = ops[0];
    if (x.isEmpty() || x.isScalar()) return false;
    if (x.isSingleComplex()) {
        allocOrStealFused(out, x, ValueType::SINGLE, mr);
        const keel::c64 *src = x.complexData();
        keel::f32 *dst       = out.singleDataMut();
        const keel::usize len = x.numel();
        numkit::detail::parallel_for(len, numkit::detail::kElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i) {
                    const keel::f32 re = keel::as<keel::f32>(src[i].real());
                    const keel::f32 im = keel::as<keel::f32>(src[i].imag());
                    dst[i] = re * re + im * im;
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return true;
    }
    if (x.isComplex()) {
        allocOrStealFused(out, x, ValueType::DOUBLE, mr);
        ops::fusedAbsSqCx(x.complexData(), out.doubleDataMut(), x.numel());
        return true;
    }
    if (x.type() == ValueType::DOUBLE && x.numel() >= 16) {
        allocOrStealFused(out, x, ValueType::DOUBLE, mr);
        ops::fusedAbsSqReal(x.doubleData(), out.doubleDataMut(), x.numel());
        return true;
    }
    if (x.type() == ValueType::SINGLE && x.numel() >= 16) {
        allocOrStealFused(out, x, ValueType::SINGLE, mr);
        keel::vmath::mag_sqr<keel::f32>(x.singleData(), out.singleDataMut(), x.numel());
        return true;
    }
    return false;
}

// Match `sum(abs(X).^2 [, dim])` (eliminates temporary abs(X).^2 buffer!).
keel::Optional<keel::Array<const ASTNode *>> matchAbsSqSumDim(const ASTNode *node) {
    const ASTNode *sumCallee = calleeName(node);
    if (!sumCallee || sumCallee->strValue != "sum") return keel::kNullOpt;
    if (node->children.size() != 2 && node->children.size() != 3)
        return keel::kNullOpt;
    const ASTNode *base = asSquare(node->children[1].get());
    if (!base) return keel::kNullOpt;
    const ASTNode *arg = unaryCallArg(base, "abs");
    if (!arg || !isPureScalarOrFusableSubexpr(arg)) return keel::kNullOpt;
    if (node->children.size() == 3) {
        const ASTNode *dimNode = node->children[2].get();
        if (!isPureLeaf(dimNode)) return keel::kNullOpt;
        return keel::Array<const ASTNode *>{arg, dimNode};
    }
    return keel::Array<const ASTNode *>{arg};
}

bool execAbsSqSumDim(const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
    if (n != 1 && n != 2) return false;
    const Value &x = ops[0];
    if (x.isEmpty() || x.isSingleComplex() || x.dims().is3D() || x.dims().ndim() != 2)
        return false;
    if (!x.isComplex() && x.type() != ValueType::DOUBLE)
        return false;
    if (x.numel() < kFusionMinElems)
        return false;

    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    keel::i32 dim = 1;
    if (n == 2) {
        if (!isRealDoubleScalar(ops[1])) return false;
        const keel::f64 dv = ops[1].toScalar();
        if (dv == 1.0) dim = 1;
        else if (dv == 2.0) dim = 2;
        else return false;
    } else {
        dim = (R > 1u) ? 1 : ((C > 1u) ? 2 : 1);
    }

    if (x.isComplex()) {
        if (dim == 1) {
            if (C == 1u) {
                keel::f64 s = 0.0;
                ops::fusedRealDotConjDim1(x.complexData(), x.complexData(), &s, R, 1u);
                out = Value::scalar(s, mr);
            } else {
                out = Value::matrixUninit(1u, C, ValueType::DOUBLE, mr);
                ops::fusedRealDotConjDim1(x.complexData(), x.complexData(), out.doubleDataMut(), R, C);
            }
            return true;
        }
        if (R == 1u) {
            keel::f64 s = 0.0;
            ops::fusedRealDotConjDim2(x.complexData(), x.complexData(), &s, 1u, C);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
            ops::fusedRealDotConjDim2(x.complexData(), x.complexData(), out.doubleDataMut(), R, C);
        }
        return true;
    }

    // Real DOUBLE X: abs(x).^2 == x.*x
    if (dim == 1) {
        if (C == 1u) {
            keel::f64 s = 0.0;
            ops::fusedMulSumDim1(x.doubleData(), x.doubleData(), &s, R, 1u);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(1u, C, ValueType::DOUBLE, mr);
            ops::fusedMulSumDim1(x.doubleData(), x.doubleData(), out.doubleDataMut(), R, C);
        }
        return true;
    }
    if (R == 1u) {
        keel::f64 s = 0.0;
        ops::fusedMulSumDim2(x.doubleData(), x.doubleData(), &s, 1u, C);
        out = Value::scalar(s, mr);
    } else {
        out = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
        ops::fusedMulSumDim2(x.doubleData(), x.doubleData(), out.doubleDataMut(), R, C);
    }
    return true;
}

// ---- Euler exp(A * B) / exp(A .* B) & mul_conj (A .* conj(B)) -------------

keel::Optional<keel::Array<const ASTNode *>> matchEulerExpProd(const ASTNode *node, bool isStar) {
    const ASTNode *arg = unaryCallArg(node, "exp");
    if (!arg || asPureProduct(arg) != nullptr)
        return keel::kNullOpt;
    const ASTNode *prod = asBinOp(arg, isStar ? "*" : ".*");
    if (!prod) return keel::kNullOpt;
    const ASTNode *lhs = prod->children[0].get();
    const ASTNode *rhs = prod->children[1].get();
    if (!isPureScalarOrFusableSubexpr(lhs) || !isPureScalarOrFusableSubexpr(rhs))
        return keel::kNullOpt;
    return keel::Array<const ASTNode *>{lhs, rhs};
}

bool execEulerExpProd(const Value *ops, keel::usize n, Value &out,
                      keel::Allocator *mr, bool isStar) {
    if (n != 2) return false;
    const Value &A = ops[0], &B = ops[1];
    if (A.isEmpty() || B.isEmpty() || A.isSingleComplex() || B.isSingleComplex())
        return false;

    constexpr keel::usize kEulerTile = 256u;

    auto runScalarTimesArray = [&](keel::c64 csc, const Value &arr) -> bool {
        if (arr.numel() < kFusionMinElems) return false;
        if (arr.type() == ValueType::DOUBLE && !arr.isComplex()) {
            allocOrStealFused(out, arr, ValueType::COMPLEX, mr);
            keel::c64 *dst       = out.complexDataMut();
            const keel::f64 *src = arr.doubleData();
            const keel::usize N  = arr.numel();
            if (csc.real() == 0.0) {
                const keel::f64 w = csc.imag();
                numkit::detail::parallel_for(N, numkit::detail::kTranscendentalThreshold,
                    [=](keel::usize s, keel::usize e) {
                        keel::f64 th[kEulerTile], sn[kEulerTile], cs[kEulerTile];
                        for (keel::usize base = s; base < e; base += kEulerTile) {
                            const keel::usize blk = keel::min<keel::usize>(kEulerTile, e - base);
                            bool allFin = true;
                            for (keel::usize k = 0u; k < blk; ++k) {
                                const keel::f64 t = w * src[base + k];
                                th[k] = t;
                                if (!keel::is_finite(t)) allFin = false;
                            }
                            if (allFin) {
                                keel::vmath::sincos<keel::f64>(th, sn, cs, blk);
                                for (keel::usize k = 0u; k < blk; ++k)
                                    dst[base + k] = keel::c64(cs[k], sn[k]);
                            } else {
                                for (keel::usize k = 0u; k < blk; ++k)
                                    dst[base + k] = keel::exp(keel::c64(0.0, th[k]));
                            }
                        }
                    },
                    numkit::detail::kElementwiseMaxWorkers);
                return true;
            }
            numkit::detail::parallel_for(N, numkit::detail::kTranscendentalThreshold,
                [=](keel::usize s, keel::usize e) {
                    keel::c64 tile[kEulerTile];
                    for (keel::usize base = s; base < e; base += kEulerTile) {
                        const keel::usize blk = keel::min<keel::usize>(kEulerTile, e - base);
                        for (keel::usize k = 0u; k < blk; ++k) {
                            const keel::f64 xv = src[base + k];
                            tile[k] = keel::c64(csc.real() * xv, csc.imag() * xv);
                        }
                        keel::vmath::exp<keel::c64>(tile, dst + base, blk);
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        }
        if (arr.type() == ValueType::SINGLE && !arr.isComplex() && csc.real() == 0.0) {
            allocOrStealFused(out, arr, ValueType::COMPLEX, mr);
            out.setSingleComplex(true);
            keel::c64 *dst       = out.complexDataMut();
            const keel::f32 *src = arr.singleData();
            const keel::usize N  = arr.numel();
            const keel::f32 w    = keel::as<keel::f32>(csc.imag());
            numkit::detail::parallel_for(N, numkit::detail::kTranscendentalThreshold,
                [=](keel::usize s, keel::usize e) {
                    keel::f32 th[kEulerTile], sn[kEulerTile], cs[kEulerTile];
                    for (keel::usize base = s; base < e; base += kEulerTile) {
                        const keel::usize blk = keel::min<keel::usize>(kEulerTile, e - base);
                        bool allFin = true;
                        for (keel::usize k = 0u; k < blk; ++k) {
                            const keel::f32 t = w * src[base + k];
                            th[k] = t;
                            if (!keel::is_finite(t)) allFin = false;
                        }
                        if (allFin) {
                            keel::vmath::sincos<keel::f32>(th, sn, cs, blk);
                            for (keel::usize k = 0u; k < blk; ++k)
                                dst[base + k] = keel::c64(keel::as<keel::f64>(cs[k]),
                                                          keel::as<keel::f64>(sn[k]));
                        } else {
                            for (keel::usize k = 0u; k < blk; ++k)
                                dst[base + k] = keel::exp(keel::c64(0.0, keel::as<keel::f64>(th[k])));
                        }
                    }
                });
            return true;
        }
        if (arr.isComplex()) {
            allocOrStealFused(out, arr, ValueType::COMPLEX, mr);
            ops::fusedTransAffineCx(arr.complexData(), csc, keel::c64(0.0, 0.0), /*affine=*/true,
                                    ops::TransAffineFn::Exp, out.complexDataMut(), arr.numel());
            return true;
        }
        return false;
    };

    if (A.isScalar() && A.isComplex())
        return runScalarTimesArray(A.toComplex(), B);
    if (B.isScalar() && B.isComplex())
        return runScalarTimesArray(B.toComplex(), A);
    if (A.isScalar() && isRealDoubleScalar(A) && B.isComplex())
        return runScalarTimesArray(keel::c64(A.toScalar(), 0.0), B);
    if (B.isScalar() && isRealDoubleScalar(B) && A.isComplex())
        return runScalarTimesArray(keel::c64(B.toScalar(), 0.0), A);

    // Outer product `[M x 1]` * `[1 x N]` (for both `*` and `.*` when at least one is COMPLEX!)
    if (A.dims().ndim() <= 2 && B.dims().ndim() <= 2
        && A.dims().rows() > 1u && A.dims().cols() == 1u
        && B.dims().rows() == 1u && B.dims().cols() > 1u
        && (A.isComplex() || B.isComplex())) {
        const keel::usize M = A.dims().rows();
        const keel::usize N = B.dims().cols();
        if (M * N < kFusionMinElems) return false;
        const bool aOk = A.isComplex() || A.type() == ValueType::DOUBLE;
        const bool bOk = B.isComplex() || B.type() == ValueType::DOUBLE;
        if (!aOk || !bOk) return false;

        if (out.isHeapType(ValueType::COMPLEX) && !out.isSingleComplex()
            && out.heapRefCount() == 1 && out.dims().ndim() == 2
            && out.dims().rows() == M && out.dims().cols() == N
            && out.rawData() != A.rawData() && out.rawData() != B.rawData()) {
            // reuse out
        } else {
            out = Value::matrixUninit(M, N, ValueType::COMPLEX, mr);
        }
        keel::c64 *dst = out.complexDataMut();

        // Fast path: `[M x 1]` pure-imaginary COMPLEX * `[1 x N]` real DOUBLE (e.g. reconstruct_sscan!)
        if (A.isComplex() && B.type() == ValueType::DOUBLE && !B.isComplex()) {
            const keel::c64 *ac = A.complexData();
            const keel::f64 *br = B.doubleData();
            bool pureIm = true;
            for (keel::usize i = 0u; i < M; ++i) {
                if (ac[i].real() != 0.0) { pureIm = false; break; }
            }
            if (pureIm) {
                numkit::detail::parallel_for(N, 1u,
                    [=](keel::usize j0, keel::usize j1) {
                        keel::f64 th[kEulerTile], sn[kEulerTile], cs[kEulerTile];
                        for (keel::usize j = j0; j < j1; ++j) {
                            const keel::f64 rj  = br[j];
                            keel::c64 *col      = dst + j * M;
                            for (keel::usize base = 0u; base < M; base += kEulerTile) {
                                const keel::usize blk = keel::min<keel::usize>(kEulerTile, M - base);
                                bool allFin = true;
                                for (keel::usize k = 0u; k < blk; ++k) {
                                    const keel::f64 t = ac[base + k].imag() * rj;
                                    th[k] = t;
                                    if (!keel::is_finite(t)) allFin = false;
                                }
                                if (allFin) {
                                    keel::vmath::sincos<keel::f64>(th, sn, cs, blk);
                                    for (keel::usize k = 0u; k < blk; ++k)
                                        col[base + k] = keel::c64(cs[k], sn[k]);
                                } else {
                                    for (keel::usize k = 0u; k < blk; ++k)
                                        col[base + k] = keel::exp(keel::c64(0.0, th[k]));
                                }
                            }
                        }
                    });
                return true;
            }
        }
        // General complex outer product exp(a_col * b_row)
        const keel::c64 *ac = A.isComplex() ? A.complexData() : nullptr;
        const keel::f64 *ar = A.isComplex() ? nullptr         : A.doubleData();
        const keel::c64 *bc = B.isComplex() ? B.complexData() : nullptr;
        const keel::f64 *br = B.isComplex() ? nullptr         : B.doubleData();
        numkit::detail::parallel_for(N, 1u,
            [=](keel::usize j0, keel::usize j1) {
                keel::c64 tile[kEulerTile];
                for (keel::usize j = j0; j < j1; ++j) {
                    const keel::c64 bj = bc ? bc[j] : keel::c64(br[j], 0.0);
                    keel::c64 *col     = dst + j * M;
                    for (keel::usize base = 0u; base < M; base += kEulerTile) {
                        const keel::usize blk = keel::min<keel::usize>(kEulerTile, M - base);
                        for (keel::usize k = 0u; k < blk; ++k) {
                            const keel::c64 ai = ac ? ac[base + k] : keel::c64(ar[base + k], 0.0);
                            tile[k] = ai * bj;
                        }
                        keel::vmath::exp<keel::c64>(tile, col + base, blk);
                    }
                }
            });
        return true;
    }

    (void)isStar;
    return false;
}

// Match `A .* conj(B)` (`conjRhs = true`) or `conj(A) .* B` (`conjRhs = false`, when rhs is not conj).
keel::Optional<keel::Array<const ASTNode *>> matchMulConj(const ASTNode *node, bool conjRhs) {
    const ASTNode *prod = asBinOp(node, ".*");
    if (!prod) return keel::kNullOpt;
    const ASTNode *lhs = prod->children[0].get();
    const ASTNode *rhs = prod->children[1].get();
    if (conjRhs) {
        const ASTNode *cb = unaryCallArg(rhs, "conj");
        if (!cb || !isPureScalarOrFusableSubexpr(lhs) || !isPureScalarOrFusableSubexpr(cb))
            return keel::kNullOpt;
        return keel::Array<const ASTNode *>{lhs, cb};
    }
    if (unaryCallArg(rhs, "conj") != nullptr)
        return keel::kNullOpt;
    const ASTNode *ca = unaryCallArg(lhs, "conj");
    if (!ca || !isPureScalarOrFusableSubexpr(ca) || !isPureScalarOrFusableSubexpr(rhs))
        return keel::kNullOpt;
    return keel::Array<const ASTNode *>{rhs, ca}; // commute: conj(A).*B == B.*conj(A)!
}

// `ops = [U, V]` computing `U .* conj(V)` without allocating `conj(V)`.
bool execMulConj(const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
    if (n != 2) return false;
    const Value &U = ops[0], &V = ops[1];
    if (!V.isComplex() || U.isSingleComplex() || V.isSingleComplex() || U.isEmpty() || V.isEmpty())
        return false;

    // 1. Same-shape COMPLEX .* conj(COMPLEX)
    if (U.isComplex() && U.dims() == V.dims() && U.numel() >= kFusionMinElems) {
        const keel::c64 *pu = U.complexData();
        const keel::c64 *pv = V.complexData();
        const keel::usize len = U.numel();
        // Self-conjugate product `Z .* conj(Z)` / `conj(Z) .* Z` -> direct real mag_sqr!
        if (pu == pv) {
            allocOrStealFused(out, U, ValueType::DOUBLE, mr);
            ops::fusedAbsSqCx(pu, out.doubleDataMut(), len);
            return true;
        }
        allocOrStealFused(out, U, ValueType::COMPLEX, mr, &V);
        keel::c64 *dst = out.complexDataMut();
        numkit::detail::parallel_for(len, numkit::detail::kElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                for (keel::usize i = s; i < e; ++i) {
                    const keel::f64 ur = pu[i].real(), ui = pu[i].imag();
                    const keel::f64 vr = pv[i].real(), vi = pv[i].imag();
                    dst[i] = keel::c64(ur * vr + ui * vi, ui * vr - ur * vi);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return true;
    }

    // 2. Leading-column vector broadcast: U is `[M, ...]` (COMPLEX or DOUBLE) and V is `[M, 1]` COMPLEX
    //    (e.g., `FMC .* conj(carrier)` on 2D or 3D `[Nt x Ntx x Nrx]` arrays!).
    const keel::usize M = V.dims().rows();
    if (M >= 16u && V.dims().ndim() <= 2 && V.dims().cols() == 1u
        && U.dims().dim(0) == M && U.numel() >= kFusionMinElems) {
        const keel::usize numCols = U.numel() / M;
        const keel::c64 *pv = V.complexData();
        if (U.isComplex()) {
            allocOrStealFused(out, U, ValueType::COMPLEX, mr, &V);
            const keel::c64 *pu = U.complexData();
            keel::c64 *dst      = out.complexDataMut();
            numkit::detail::parallel_for(numCols, 1u,
                [=](keel::usize c0, keel::usize c1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    for (keel::usize c = c0; c < c1; ++c) {
                        const keel::c64 *uc = pu + c * M;
                        keel::c64 *dc       = dst + c * M;
                        for (keel::usize i = 0u; i < M; ++i) {
                            const keel::f64 ur = uc[i].real(), ui = uc[i].imag();
                            const keel::f64 vr = pv[i].real(), vi = pv[i].imag();
                            dc[i] = keel::c64(ur * vr + ui * vi, ui * vr - ur * vi);
                        }
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        }
        if (U.type() == ValueType::DOUBLE) {
            allocOrStealFused(out, U, ValueType::COMPLEX, mr);
            const keel::f64 *pu = U.doubleData();
            keel::c64 *dst      = out.complexDataMut();
            numkit::detail::parallel_for(numCols, 1u,
                [=](keel::usize c0, keel::usize c1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    for (keel::usize c = c0; c < c1; ++c) {
                        const keel::f64 *uc = pu + c * M;
                        keel::c64 *dc       = dst + c * M;
                        for (keel::usize i = 0u; i < M; ++i) {
                            const keel::f64 u = uc[i];
                            dc[i] = keel::c64(u * pv[i].real(), -u * pv[i].imag());
                        }
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        }
    }

    return false;
}

// Match real(sum(conj(A) .* B, dim)) or real(sum(A .* conj(B), dim)) (optional dim).
keel::Optional<keel::Array<const ASTNode *>> matchRealSumConjMul(const ASTNode *node) {
    const ASTNode *sumNode = unaryCallArg(node, "real");
    if (!sumNode) return keel::kNullOpt;
    const ASTNode *sumCallee = calleeName(sumNode);
    if (!sumCallee || sumCallee->strValue != "sum") return keel::kNullOpt;
    if (sumNode->children.size() != 2 && sumNode->children.size() != 3)
        return keel::kNullOpt;
    const ASTNode *prod = asBinOp(sumNode->children[1].get(), ".*");
    if (!prod) return keel::kNullOpt;
    const ASTNode *lhs = prod->children[0].get();
    const ASTNode *rhs = prod->children[1].get();
    const ASTNode *aNode = nullptr;
    const ASTNode *bNode = nullptr;
    if (const ASTNode *ca = unaryCallArg(lhs, "conj")) {
        aNode = ca;
        bNode = rhs;
    } else if (const ASTNode *cb = unaryCallArg(rhs, "conj")) {
        aNode = lhs;
        bNode = cb;
    } else {
        return keel::kNullOpt;
    }
    if (!isPureFusableExpr(aNode) || !isPureFusableExpr(bNode))
        return keel::kNullOpt;
    if (sumNode->children.size() == 3) {
        const ASTNode *dimNode = sumNode->children[2].get();
        if (!isPureLeaf(dimNode)) return keel::kNullOpt;
        return keel::Array<const ASTNode *>{aNode, bNode, dimNode};
    }
    return keel::Array<const ASTNode *>{aNode, bNode};
}

bool execRealSumConjMul(const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
    if (n != 2 && n != 3) return false;
    const Value &a = ops[0];
    const Value &b = ops[1];
    if (a.isEmpty() || b.isEmpty() || a.dims() != b.dims()) return false;
    if (a.dims().is3D() || a.dims().ndim() != 2) return false;
    if (a.isSingleComplex() || b.isSingleComplex()) return false;

    const keel::usize R = a.dims().rows();
    const keel::usize C = a.dims().cols();
    keel::i32 dim = 1;
    if (n == 3) {
        if (!isRealDoubleScalar(ops[2])) return false;
        const keel::f64 dv = ops[2].toScalar();
        if (dv == 1.0) dim = 1;
        else if (dv == 2.0) dim = 2;
        else return false;
    } else {
        dim = (R > 1) ? 1 : ((C > 1) ? 2 : 1);
    }

    if (a.isComplex() && b.isComplex()) {
        if (dim == 1) {
            if (C == 1) {
                keel::f64 s = 0.0;
                ops::fusedRealDotConjDim1(a.complexData(), b.complexData(), &s, R, 1);
                out = Value::scalar(s, mr);
            } else {
                out = Value::matrixUninit(1, C, ValueType::DOUBLE, mr);
                ops::fusedRealDotConjDim1(a.complexData(), b.complexData(), out.doubleDataMut(), R, C);
            }
            return true;
        }
        if (R == 1) {
            keel::f64 s = 0.0;
            ops::fusedRealDotConjDim2(a.complexData(), b.complexData(), &s, 1, C);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(R, 1, ValueType::DOUBLE, mr);
            ops::fusedRealDotConjDim2(a.complexData(), b.complexData(), out.doubleDataMut(), R, C);
        }
        return true;
    }

    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE && dim == 1) {
        if (C == 1) {
            keel::f64 s = 0.0;
            ops::fusedRealDotDim1(a.doubleData(), b.doubleData(), &s, R, 1);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(1, C, ValueType::DOUBLE, mr);
            ops::fusedRealDotDim1(a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
        }
        return true;
    }
    return false;
}

// ---- Stage 3: sum(A.*B, dim), sum((A.^2).*B, dim), ratio-clamp-scale,
//               2D broadcast blend, and direct uint8 / uint16 narrowing ------

// Match `sum((A.^2) .* B [, dim])` or `sum(B .* (A.^2) [, dim])`.
keel::Optional<keel::Array<const ASTNode *>> matchSqMulSumDim(const ASTNode *node) {
    const ASTNode *sumCallee = calleeName(node);
    if (!sumCallee || sumCallee->strValue != "sum") return keel::kNullOpt;
    if (node->children.size() != 2 && node->children.size() != 3)
        return keel::kNullOpt;
    const ASTNode *prod = asBinOp(node->children[1].get(), ".*");
    if (!prod) return keel::kNullOpt;
    const ASTNode *lhs = prod->children[0].get();
    const ASTNode *rhs = prod->children[1].get();
    const ASTNode *aNode = nullptr;
    const ASTNode *bNode = nullptr;
    if (const ASTNode *sqL = asSquare(lhs)) {
        aNode = sqL;
        bNode = rhs;
    } else if (const ASTNode *sqR = asSquare(rhs)) {
        aNode = sqR;
        bNode = lhs;
    } else {
        return keel::kNullOpt;
    }
    if (!isPureScalarOrFusableSubexpr(aNode) || !isPureScalarOrFusableSubexpr(bNode))
        return keel::kNullOpt;
    if (node->children.size() == 3) {
        const ASTNode *dimNode = node->children[2].get();
        if (!isPureLeaf(dimNode)) return keel::kNullOpt;
        return keel::Array<const ASTNode *>{aNode, bNode, dimNode};
    }
    return keel::Array<const ASTNode *>{aNode, bNode};
}

// Match `sum((A * B) .* C [, dim])` or `sum(C .* (A * B) [, dim])` (eliminates temporary M*N GEMM!).
keel::Optional<keel::Array<const ASTNode *>> matchMatmulMulSumDim(const ASTNode *node) {
    const ASTNode *sumCallee = calleeName(node);
    if (!sumCallee || sumCallee->strValue != "sum") return keel::kNullOpt;
    if (node->children.size() != 2 && node->children.size() != 3)
        return keel::kNullOpt;
    const ASTNode *prod = asBinOp(node->children[1].get(), ".*");
    if (!prod) return keel::kNullOpt;
    const ASTNode *lhs = prod->children[0].get();
    const ASTNode *rhs = prod->children[1].get();
    const ASTNode *mm  = asBinOp(lhs, "*");
    const ASTNode *cN  = rhs;
    if (!mm) {
        mm = asBinOp(rhs, "*");
        cN = lhs;
    }
    if (!mm) return keel::kNullOpt;
    const ASTNode *aN = mm->children[0].get();
    const ASTNode *bN = mm->children[1].get();
    if (!isPureScalarOrFusableSubexpr(aN) || !isPureScalarOrFusableSubexpr(bN) ||
        !isPureScalarOrFusableSubexpr(cN))
        return keel::kNullOpt;
    if (node->children.size() == 3) {
        const ASTNode *dimNode = node->children[2].get();
        if (!isPureLeaf(dimNode)) return keel::kNullOpt;
        return keel::Array<const ASTNode *>{aN, bN, cN, dimNode};
    }
    return keel::Array<const ASTNode *>{aN, bN, cN};
}

template <typename T>
void runMatmulMulSumDimImpl(const T *A, const T *B, const T *C, T *out,
                            keel::usize M, keel::usize K, keel::usize N, keel::i32 dim) {
    auto makeS = [](keel::f64 v) constexpr noexcept -> T {
        if constexpr (keel::IsSame<T, keel::c64>) return keel::c64(v, 0.0);
        else return static_cast<T>(v);
    };
    if (dim == 2) {
        const keel::usize kRowBlk = keel::clamp<keel::usize>((M + 7u) / 8u, 1024u, 4096u);
        const keel::usize numBlocks = (M + kRowBlk - 1u) / kRowBlk;
        numkit::detail::parallel_for(numBlocks, 1u,
            [&](keel::usize b0, keel::usize b1) {
                keel::ArenaTemp wScratch = keel::get_scratch();
                keel::Array<T> panel(wScratch.allocator());
                panel.resize(kRowBlk * N);
                for (keel::usize bi = b0; bi < b1; ++bi) {
                    const keel::usize r0   = bi * kRowBlk;
                    const keel::usize blkM = keel::min<keel::usize>(kRowBlk, M - r0);
                    ops::gemm<T>(ops::MatrixTranspose::NoTrans, ops::MatrixTranspose::NoTrans,
                                 blkM, N, K,
                                 makeS(1.0), A + r0, M,
                                 B, K,
                                 makeS(0.0), panel.data(), blkM);
                    if constexpr (keel::IsSame<T, keel::c64>) {
                        keel::mem_zero(out + r0, blkM * sizeof(keel::c64));
                        for (keel::usize j = 0u; j < N; ++j)
                            keel::vmath::add_mul<keel::c64>(panel.data() + j * blkM,
                                                            C + j * M + r0,
                                                            out + r0, blkM);
                    } else {
                        for (keel::usize i = 0u; i < blkM; ++i)
                            out[r0 + i] = T{};
                        for (keel::usize j = 0u; j < N; ++j) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                            const T * __restrict pj = panel.data() + j * blkM;
                            const T * __restrict cj = C + j * M + r0;
                            for (keel::usize i = 0u; i < blkM; ++i)
                                out[r0 + i] += pj[i] * cj[i];
                        }
                    }
                }
            });
        return;
    }
    // dim == 1: out[0..N-1] = sum_i (A * B)[i, j] * C[i, j]
    constexpr keel::usize kColBlk = 32u;
    const keel::usize numBlocks = (N + kColBlk - 1u) / kColBlk;
    numkit::detail::parallel_for(numBlocks, 1u,
        [&](keel::usize b0, keel::usize b1) {
            keel::ArenaTemp wScratch = keel::get_scratch();
            keel::Array<T> panel(wScratch.allocator());
            panel.resize(M * kColBlk);
            for (keel::usize bi = b0; bi < b1; ++bi) {
                const keel::usize c0   = bi * kColBlk;
                const keel::usize blkN = keel::min<keel::usize>(kColBlk, N - c0);
                ops::gemm<T>(ops::MatrixTranspose::NoTrans, ops::MatrixTranspose::NoTrans,
                             M, blkN, K,
                             makeS(1.0), A, M,
                             B + c0 * K, K,
                             makeS(0.0), panel.data(), M);
                for (keel::usize j = 0u; j < blkN; ++j) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    const T * __restrict pj = panel.data() + j * M;
                    const T * __restrict cj = C + (c0 + j) * M;
                    T s{};
                    for (keel::usize i = 0u; i < M; ++i)
                        s += pj[i] * cj[i];
                    out[c0 + j] = s;
                }
            }
        });
}

bool execMatmulMulSumDim(const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
    if (n != 3 && n != 4) return false;
    const Value &A = ops[0], &B = ops[1], &C = ops[2];
    if (A.isEmpty() || B.isEmpty() || C.isEmpty()) return false;
    if (A.isScalar() || B.isScalar() || C.isScalar()) return false;
    if (A.isSingleComplex() || B.isSingleComplex() || C.isSingleComplex()) return false;
    if (A.dims().is3D() || B.dims().is3D() || C.dims().is3D()) return false;
    if (A.dims().ndim() != 2 || B.dims().ndim() != 2 || C.dims().ndim() != 2) return false;

    const keel::usize M  = A.dims().rows();
    const keel::usize K1 = A.dims().cols();
    if (B.dims().rows() != K1) return false;
    const keel::usize N  = B.dims().cols();
    if (C.dims().rows() != M || C.dims().cols() != N) return false;
    if (M * N < kFusionMinElems) return false;

    keel::i32 dim = 1;
    if (n == 4) {
        if (!isRealDoubleScalar(ops[3])) return false;
        const keel::f64 dv = ops[3].toScalar();
        if (dv == 1.0) dim = 1;
        else if (dv == 2.0) dim = 2;
        else return false;
    } else {
        dim = (M > 1u) ? 1 : ((N > 1u) ? 2 : 1);
    }

    if (A.type() == ValueType::DOUBLE && B.type() == ValueType::DOUBLE && C.type() == ValueType::DOUBLE
        && !A.isComplex() && !B.isComplex() && !C.isComplex()) {
        if (dim == 2) {
            if (M == 1u) {
                keel::f64 s = 0.0;
                runMatmulMulSumDimImpl<keel::f64>(A.doubleData(), B.doubleData(), C.doubleData(),
                                                  &s, 1u, K1, N, 2);
                out = Value::scalar(s, mr);
                return true;
            }
            out = Value::matrixUninit(M, 1u, ValueType::DOUBLE, mr);
            runMatmulMulSumDimImpl<keel::f64>(A.doubleData(), B.doubleData(), C.doubleData(),
                                              out.doubleDataMut(), M, K1, N, 2);
            return true;
        }
        if (N == 1u) {
            keel::f64 s = 0.0;
            runMatmulMulSumDimImpl<keel::f64>(A.doubleData(), B.doubleData(), C.doubleData(),
                                              &s, M, K1, 1u, 1);
            out = Value::scalar(s, mr);
            return true;
        }
        out = Value::matrixUninit(1u, N, ValueType::DOUBLE, mr);
        runMatmulMulSumDimImpl<keel::f64>(A.doubleData(), B.doubleData(), C.doubleData(),
                                          out.doubleDataMut(), M, K1, N, 1);
        return true;
    }

    if (A.isComplex() && B.isComplex() && C.isComplex()) {
        if (dim == 2) {
            out = Value::matrixUninit(M, 1u, ValueType::COMPLEX, mr);
            runMatmulMulSumDimImpl<keel::c64>(A.complexData(), B.complexData(), C.complexData(),
                                              out.complexDataMut(), M, K1, N, 2);
            return true;
        }
        out = Value::matrixUninit(1u, N, ValueType::COMPLEX, mr);
        runMatmulMulSumDimImpl<keel::c64>(A.complexData(), B.complexData(), C.complexData(),
                                          out.complexDataMut(), M, K1, N, 1);
        return true;
    }

    return false;
}

// Match `sum(A .* B [, dim])`.
keel::Optional<keel::Array<const ASTNode *>> matchMulSumDim(const ASTNode *node) {
    const ASTNode *sumCallee = calleeName(node);
    if (!sumCallee || sumCallee->strValue != "sum") return keel::kNullOpt;
    if (node->children.size() != 2 && node->children.size() != 3)
        return keel::kNullOpt;
    const ASTNode *prod = asBinOp(node->children[1].get(), ".*");
    if (!prod) return keel::kNullOpt;
    const ASTNode *aNode = prod->children[0].get();
    const ASTNode *bNode = prod->children[1].get();
    if (!isPureScalarOrFusableSubexpr(aNode) || !isPureScalarOrFusableSubexpr(bNode))
        return keel::kNullOpt;
    if (node->children.size() == 3) {
        const ASTNode *dimNode = node->children[2].get();
        if (!isPureLeaf(dimNode)) return keel::kNullOpt;
        return keel::Array<const ASTNode *>{aNode, bNode, dimNode};
    }
    return keel::Array<const ASTNode *>{aNode, bNode};
}

bool execMulSumDim(const Value *ops, keel::usize n, Value &out,
                   keel::Allocator *mr, bool squareA) {
    if (n != 2 && n != 3) return false;
    const Value &a = ops[0], &b = ops[1];
    if (a.isEmpty() || b.isEmpty() || a.dims() != b.dims()) return false;
    if (a.dims().is3D() || a.dims().ndim() != 2 || a.numel() < kFusionMinElems) return false;
    if (a.isSingleComplex() || b.isSingleComplex()) return false;

    const keel::usize R = a.dims().rows();
    const keel::usize C = a.dims().cols();
    keel::i32 dim = 1;
    if (n == 3) {
        if (!isRealDoubleScalar(ops[2])) return false;
        const keel::f64 dv = ops[2].toScalar();
        if (dv == 1.0) dim = 1;
        else if (dv == 2.0) dim = 2;
        else return false;
    } else {
        dim = (R > 1) ? 1 : ((C > 1) ? 2 : 1);
    }

    if (!squareA && (a.isComplex() || b.isComplex())) {
        const bool aOk = a.isComplex() || a.type() == ValueType::DOUBLE;
        const bool bOk = b.isComplex() || b.type() == ValueType::DOUBLE;
        if (!aOk || !bOk) return false;

        const keel::c64 *ac = a.isComplex() ? a.complexData() : nullptr;
        const keel::f64 *ar = a.isComplex() ? nullptr         : a.doubleData();
        const keel::c64 *bc = b.isComplex() ? b.complexData() : nullptr;
        const keel::f64 *br = b.isComplex() ? nullptr         : b.doubleData();

        if (dim == 1) {
            out = Value::matrixUninit(1u, C, ValueType::COMPLEX, mr);
            keel::c64 *dst = out.complexDataMut();
            numkit::detail::parallel_for(C, 1u,
                [=](keel::usize c0, keel::usize c1) {
                    for (keel::usize c = c0; c < c1; ++c) {
                        const keel::usize base = c * R;
                        keel::c64 s0{}, s1{};
                        keel::usize i = 0u;
                        if (ac && bc) {
                            for (; i + 2u <= R; i += 2u) {
                                s0 += ac[base + i] * bc[base + i];
                                s1 += ac[base + i + 1u] * bc[base + i + 1u];
                            }
                            for (; i < R; ++i) s0 += ac[base + i] * bc[base + i];
                        } else {
                            for (; i < R; ++i) {
                                const keel::c64 va = ac ? ac[base + i] : keel::c64(ar[base + i], 0.0);
                                const keel::c64 vb = bc ? bc[base + i] : keel::c64(br[base + i], 0.0);
                                s0 += va * vb;
                            }
                        }
                        dst[c] = s0 + s1;
                    }
                });
            return true;
        }

        // dim == 2: L1 row strips (`kStrip = 128`) across all threads!
        out = Value::matrixUninit(R, 1u, ValueType::COMPLEX, mr);
        keel::c64 *dst = out.complexDataMut();
        if (R == 1u) {
            keel::c64 s{};
            for (keel::usize j = 0u; j < C; ++j) {
                const keel::c64 va = ac ? ac[j] : keel::c64(ar[j], 0.0);
                const keel::c64 vb = bc ? bc[j] : keel::c64(br[j], 0.0);
                s += va * vb;
            }
            dst[0] = s;
            return true;
        }
        constexpr keel::usize kStrip = 128u;
        const keel::usize numStrips  = (R + kStrip - 1u) / kStrip;
        numkit::detail::parallel_for(numStrips, 1u,
            [=](keel::usize s0, keel::usize s1) {
                for (keel::usize si = s0; si < s1; ++si) {
                    const keel::usize r0   = si * kStrip;
                    const keel::usize blkR = keel::min<keel::usize>(kStrip, R - r0);
                    keel::c64 acc[kStrip];
                    for (keel::usize i = 0u; i < blkR; ++i) acc[i] = keel::c64{};
                    if (ac && bc) {
                        for (keel::usize j = 0u; j < C; ++j) {
                            const keel::c64 * __restrict aj = ac + j * R + r0;
                            const keel::c64 * __restrict bj = bc + j * R + r0;
                            for (keel::usize i = 0u; i < blkR; ++i)
                                acc[i] += aj[i] * bj[i];
                        }
                    } else {
                        for (keel::usize j = 0u; j < C; ++j) {
                            const keel::usize off = j * R + r0;
                            for (keel::usize i = 0u; i < blkR; ++i) {
                                const keel::c64 va = ac ? ac[off + i] : keel::c64(ar[off + i], 0.0);
                                const keel::c64 vb = bc ? bc[off + i] : keel::c64(br[off + i], 0.0);
                                acc[i] += va * vb;
                            }
                        }
                    }
                    for (keel::usize i = 0u; i < blkR; ++i)
                        dst[r0 + i] = acc[i];
                }
            });
        return true;
    }

    if (a.type() != ValueType::DOUBLE || b.type() != ValueType::DOUBLE) return false;
    if (a.isComplex() || b.isComplex()) return false;

    if (dim == 1) {
        if (C == 1) {
            keel::f64 s = 0.0;
            if (squareA) ops::fusedSqMulSumDim1(a.doubleData(), b.doubleData(), &s, R, 1);
            else         ops::fusedMulSumDim1  (a.doubleData(), b.doubleData(), &s, R, 1);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(1, C, ValueType::DOUBLE, mr);
            if (squareA) ops::fusedSqMulSumDim1(a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
            else         ops::fusedMulSumDim1  (a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
        }
        return true;
    }

    if (R == 1) {
        keel::f64 s = 0.0;
        if (squareA) ops::fusedSqMulSumDim2(a.doubleData(), b.doubleData(), &s, 1, C);
        else         ops::fusedMulSumDim2  (a.doubleData(), b.doubleData(), &s, 1, C);
        out = Value::scalar(s, mr);
    } else {
        out = Value::matrixUninit(R, 1, ValueType::DOUBLE, mr);
        if (squareA) ops::fusedSqMulSumDim2(a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
        else         ops::fusedMulSumDim2  (a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
    }
    return true;
}

// Match `clamp(x ./ y [± shift], lo, hi) [.* scale]` (e.g. `min(max(x./b - 1, -1), 1) .* 32767.5`).
keel::Optional<keel::Array<const ASTNode *>>
matchRatioShiftClampScale(const ASTNode *node, bool minOuter, bool hasOuterScale) {
    const ASTNode *clampNode = node;
    const ASTNode *scaleNode = nullptr;
    if (hasOuterScale) {
        const ASTNode *mul = asBinOp(node, ".*");
        if (!mul) mul = asBinOp(node, "*");
        if (!mul) return keel::kNullOpt;
        const ASTNode *l = mul->children[0].get();
        const ASTNode *r = mul->children[1].get();
        if (l->type == NodeType::CALL && isPureScalarOrFusableSubexpr(r)) {
            clampNode = l; scaleNode = r;
        } else if (r->type == NodeType::CALL && isPureScalarOrFusableSubexpr(l)) {
            clampNode = r; scaleNode = l;
        } else {
            return keel::kNullOpt;
        }
    }

    auto cs = peelClamp(clampNode, minOuter);
    if (!cs || !isPureScalarOrFusableSubexpr(cs->lo) || !isPureScalarOrFusableSubexpr(cs->hi))
        return keel::kNullOpt;

    const ASTNode *divNode = nullptr;
    const ASTNode *shiftNode = nullptr;
    // Accept `x ./ y`, `x ./ y - sh`, `x ./ y + sh`
    if (const ASTNode *sub = asBinOp(cs->inner, "-")) {
        divNode = asBinOp(sub->children[0].get(), "./");
        shiftNode = sub->children[1].get();
        if (!divNode || !isPureScalarOrFusableSubexpr(shiftNode)) return keel::kNullOpt;
        const ASTNode *xN = divNode->children[0].get();
        const ASTNode *yN = divNode->children[1].get();
        if (!isPureLeaf(xN) || !isPureLeaf(yN)) return keel::kNullOpt;
        // Encode subtract via a 6/5-arg layout distinguished by sign flag in executor!
        if (hasOuterScale)
            return keel::Array<const ASTNode *>{xN, yN, shiftNode, cs->lo, cs->hi, scaleNode};
        return keel::Array<const ASTNode *>{xN, yN, shiftNode, cs->lo, cs->hi};
    }
    return keel::kNullOpt;
}

bool execRatioSubClampScale(const Value *ops, keel::usize n, Value &out,
                            keel::Allocator *mr, bool minOuter, bool hasOuterScale) {
    const keel::usize expected = hasOuterScale ? 6u : 5u;
    if (n != expected) return false;
    const Value &x = ops[0], &y = ops[1], &sh = ops[2], &lo = ops[3], &hi = ops[4];
    if (!isFusibleArray(x) || !isFusibleArray(y) || x.dims() != y.dims())
        return false;
    if (!isRealDoubleScalar(sh) || !isRealDoubleScalar(lo) || !isRealDoubleScalar(hi))
        return false;
    keel::f64 scale = 1.0;
    if (hasOuterScale) {
        if (!isRealDoubleScalar(ops[5])) return false;
        scale = ops[5].toScalar();
    }
    allocOrStealFused(out, x, ValueType::DOUBLE, mr, &y);
    ops::fusedRatioShiftClampScale(x.doubleData(), y.doubleData(),
                                   -sh.toScalar(), lo.toScalar(), hi.toScalar(),
                                   scale, minOuter, out.doubleDataMut(), x.numel());
    return true;
}

bool execBlend2DDiv(const Value *ops, keel::usize n, Value &out,
                    keel::Allocator *mr, keel::f64 sign2,
                    bool p1Star, bool p2Star, bool slashDiv) {
    if (n != 5) return false;
    for (keel::usize k = 0; k < 5; ++k) {
        if (ops[k].type() != ValueType::DOUBLE || ops[k].isComplex() || ops[k].isEmpty())
            return false;
        if (ops[k].dims().is3D() || ops[k].dims().ndim() > 2)
            return false;
    }
    if (p1Star && !ops[0].isScalar() && !ops[1].isScalar()) return false;
    if (p2Star && !ops[2].isScalar() && !ops[3].isScalar()) return false;
    if (slashDiv && !ops[4].isScalar()) return false;

    keel::usize outR = 1, outC = 1;
    for (keel::usize k = 0; k < 5; ++k) {
        const keel::usize r = ops[k].dims().rows();
        const keel::usize c = ops[k].dims().cols();
        if (r != 1) {
            if (outR == 1) outR = r;
            else if (outR != r) return false;
        }
        if (c != 1) {
            if (outC == 1) outC = c;
            else if (outC != c) return false;
        }
    }
    if (outR * outC < kFusionMinElems) return false;

    out = Value::matrixUninit(outR, outC, ValueType::DOUBLE, mr);
    ops::fusedBlend2D(
        ops[0].doubleData(), ops[0].dims().rows(), ops[0].dims().cols(),
        ops[1].doubleData(), ops[1].dims().rows(), ops[1].dims().cols(),
        ops[2].doubleData(), ops[2].dims().rows(), ops[2].dims().cols(),
        ops[3].doubleData(), ops[3].dims().rows(), ops[3].dims().cols(),
        ops[4].doubleData(), ops[4].dims().rows(), ops[4].dims().cols(),
        sign2, out.doubleDataMut(), outR, outC);
    return true;
}

// Match `uint8((A - B) .* s)` / `uint8(s .* (A - B))` (covers both `uint8(255 * (1 - nv))` and `uint8((x - c) * s)`).
keel::Optional<keel::Array<const ASTNode *>> matchUInt8ShiftScale(const ASTNode *node) {
    const ASTNode *arg = unaryCallArg(node, "uint8");
    if (!arg) return keel::kNullOpt;
    return matchShiftScaleMul(arg);
}

bool execUInt8ShiftScale(const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
    if (n != 3) return false;
    const Value &A = ops[0], &B = ops[1], &s = ops[2];
    if (!isRealDoubleScalar(s)) return false;
    if (isFusibleArray(A) && isRealDoubleScalar(B)) {
        out = ops::createLikeUninit(A, ValueType::UINT8, mr);
        ops::fusedRevShiftScaleToUInt8(A.doubleData(), B.toScalar(), -s.toScalar(),
                                       out.uint8DataMut(), A.numel());
        return true;
    }
    if (isRealDoubleScalar(A) && isFusibleArray(B)) {
        out = ops::createLikeUninit(B, ValueType::UINT8, mr);
        ops::fusedRevShiftScaleToUInt8(B.doubleData(), A.toScalar(), s.toScalar(),
                                       out.uint8DataMut(), B.numel());
        return true;
    }
    return false;
}

// Match `uint8(<inner>)` (`uint8(a.*x + b)`, `uint8(a.*x)`, `uint8(x + c)`).
keel::Optional<keel::Array<const ASTNode *>> matchUInt8Affine(const ASTNode *node, InnerKind kind) {
    const ASTNode *arg = unaryCallArg(node, "uint8");
    if (!arg) return keel::kNullOpt;
    return matchInner(arg, kind);
}

bool execUInt8Affine(const Value *ops, keel::usize n, Value &out,
                     keel::Allocator *mr, InnerKind kind) {
    keel::f64 scale = 0.0, offset = 0.0;
    const Value *x = nullptr;
    if (!bindInner(ops, n, kind, scale, offset, x)) return false;
    out = ops::createLikeUninit(*x, ValueType::UINT8, mr);
    ops::fusedAffineToUInt8(x->doubleData(), scale, offset, out.uint8DataMut(), x->numel());
    return true;
}

// Match `uint16(floor(clamp(x, lo, hi)))` (e.g. `uint16(floor(min(max(bgf, 0), 65535)))`).
keel::Optional<keel::Array<const ASTNode *>>
matchUInt16FloorClamp(const ASTNode *node, bool minOuter) {
    const ASTNode *flArg = unaryCallArg(node, "uint16");
    if (!flArg) return keel::kNullOpt;
    const ASTNode *clArg = unaryCallArg(flArg, "floor");
    if (!clArg) return keel::kNullOpt;
    return matchClamp(clArg, minOuter);
}

bool execUInt16FloorClamp(const Value *ops, keel::usize n, Value &out,
                          keel::Allocator *mr, bool minOuter) {
    if (n != 3) return false;
    const Value *xPtr = nullptr, *loPtr = nullptr, *hiPtr = nullptr;
    if (isFusibleArray(ops[0]) && isRealDoubleScalar(ops[1]) && isRealDoubleScalar(ops[2])) {
        xPtr = &ops[0]; loPtr = &ops[1]; hiPtr = &ops[2];
    } else if (minOuter && isRealDoubleScalar(ops[0]) && isFusibleArray(ops[1]) && isRealDoubleScalar(ops[2])) {
        xPtr = &ops[1]; loPtr = &ops[0]; hiPtr = &ops[2];
    } else if (!minOuter && isRealDoubleScalar(ops[0]) && isRealDoubleScalar(ops[1]) && isFusibleArray(ops[2])) {
        xPtr = &ops[2]; loPtr = &ops[0]; hiPtr = &ops[1];
    } else {
        return false;
    }
    out = ops::createLikeUninit(*xPtr, ValueType::UINT16, mr);
    ops::fusedClampFloorToUInt16(xPtr->doubleData(), loPtr->toScalar(), hiPtr->toScalar(),
                                 minOuter, out.uint16DataMut(), xPtr->numel());
    return true;
}

// Match `uint16(floor(A - B))` or `uint16(floor(A + B))` where B may even be a pure scalar call (e.g. `min(buf(:))`)!
keel::Optional<keel::Array<const ASTNode *>>
matchUInt16FloorShift(const ASTNode *node, const char *op) {
    const ASTNode *flArg = unaryCallArg(node, "uint16");
    if (!flArg) return keel::kNullOpt;
    const ASTNode *binArg = unaryCallArg(flArg, "floor");
    if (!binArg) return keel::kNullOpt;
    const ASTNode *bin = asBinOp(binArg, op);
    if (!bin) return keel::kNullOpt;
    const ASTNode *l = bin->children[0].get();
    const ASTNode *r = bin->children[1].get();
    if (!isPureScalarOrFusableSubexpr(l) || !isPureScalarOrFusableSubexpr(r))
        return keel::kNullOpt;
    return keel::Array<const ASTNode *>{l, r};
}

bool execUInt16FloorShift(const Value *ops, keel::usize n, Value &out,
                          keel::Allocator *mr, keel::f64 rSign) {
    if (n != 2) return false;
    const Value &l = ops[0], &r = ops[1];
    if (isFusibleArray(l) && isRealDoubleScalar(r)) {
        out = ops::createLikeUninit(l, ValueType::UINT16, mr);
        ops::fusedAffineFloorToUInt16(l.doubleData(), 1.0, rSign * r.toScalar(),
                                      out.uint16DataMut(), l.numel());
        return true;
    }
    if (isRealDoubleScalar(l) && isFusibleArray(r)) {
        out = ops::createLikeUninit(r, ValueType::UINT16, mr);
        ops::fusedAffineFloorToUInt16(r.doubleData(), rSign, l.toScalar(),
                                      out.uint16DataMut(), r.numel());
        return true;
    }
    return false;
}

// Wrap a rule's execute so an all-real complex fused result narrows to real,
// matching the per-op path (elementwiseComplex / unaryComplex narrow). Keeps
// fused==unfused parity AND MATLAB-correctness; no-op for real (DOUBLE) results.
// bugs/math/complex-zero-imag-narrowing.md.
void addNarrowing(Engine &engine, FusionRule rule)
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

} // namespace

void registerFusionRules(Engine &engine) {
    // Plain clamp, both spellings: max(lo,min(hi,x)) and min(hi,max(lo,x)).
    for (bool minOuter : {false, true}) {
        FusionRule clamp;
        clamp.name    = minOuter ? "clamp_min_outer" : "clamp";
        clamp.match   = [minOuter](const ASTNode *node) {
            return matchClamp(node, minOuter);
        };
        clamp.execute = [minOuter](const Value *ops, keel::usize n, Value &out,
                                   keel::Allocator *mr) {
            return execClamp(ops, n, out, mr, minOuter);
        };
        addNarrowing(engine, keel::move(clamp));
    }

    FusionRule affineAdd;
    affineAdd.name  = "affine_add";
    affineAdd.match = matchAffineAdd;
    affineAdd.execute = [](const Value *ops, keel::usize n, Value &out,
                           keel::Allocator *mr) {
        return execAffine(ops, n, out, mr, +1.0);
    };
    addNarrowing(engine, keel::move(affineAdd));

    FusionRule affineSub;
    affineSub.name  = "affine_sub";
    affineSub.match = matchAffineSub;
    affineSub.execute = [](const Value *ops, keel::usize n, Value &out,
                           keel::Allocator *mr) {
        return execAffine(ops, n, out, mr, -1.0);
    };
    addNarrowing(engine, keel::move(affineSub));

    FusionRule axpbyAdd;
    axpbyAdd.name  = "axpby_add";
    axpbyAdd.match = [](const ASTNode *node) { return matchAxpby(node, "+"); };
    axpbyAdd.execute = [](const Value *ops, keel::usize n, Value &out,
                          keel::Allocator *mr) {
        return execAxpby(ops, n, out, mr, +1.0);
    };
    addNarrowing(engine, keel::move(axpbyAdd));

    FusionRule axpbySub;
    axpbySub.name  = "axpby_sub";
    axpbySub.match = [](const ASTNode *node) { return matchAxpby(node, "-"); };
    axpbySub.execute = [](const Value *ops, keel::usize n, Value &out,
                          keel::Allocator *mr) {
        return execAxpby(ops, n, out, mr, -1.0);
    };
    addNarrowing(engine, keel::move(axpbySub));

    // `leaf - prod`: x - b.*y (implicit-1 axpby) / c - a.*x (negated-scale affine).
    FusionRule negProd;
    negProd.name  = "negprod";
    negProd.match = matchNegProd;
    negProd.execute = execNegProd;
    addNarrowing(engine, keel::move(negProd));

    FusionRule shiftScaleMul;
    shiftScaleMul.name  = "shift_scale_mul";
    shiftScaleMul.match = matchShiftScaleMul;
    shiftScaleMul.execute = [](const Value *ops, keel::usize n, Value &out,
                               keel::Allocator *mr) {
        return execShiftScale(ops, n, out, mr, /*isDiv=*/false);
    };
    addNarrowing(engine, keel::move(shiftScaleMul));

    FusionRule shiftScaleDiv;
    shiftScaleDiv.name  = "shift_scale_div";
    shiftScaleDiv.match = matchShiftScaleDiv;
    shiftScaleDiv.execute = [](const Value *ops, keel::usize n, Value &out,
                               keel::Allocator *mr) {
        return execShiftScale(ops, n, out, mr, /*isDiv=*/true);
    };
    addNarrowing(engine, keel::move(shiftScaleDiv));

    // affine-clamp max(lo,min(hi,<inner>)) / min(hi,max(lo,<inner>)): every
    // inner spelling × both clamp orders.
    for (bool minOuter : {false, true}) {
        for (InnerKind kind : kAllInnerKinds) {
            FusionRule r;
            r.name  = minOuter ? "affine_clamp_min_outer" : "affine_clamp";
            r.match = [kind, minOuter](const ASTNode *node) {
                return matchAffineClamp(node, kind, minOuter);
            };
            r.execute = [kind, minOuter](const Value *ops, keel::usize n, Value &out,
                                         keel::Allocator *mr) {
                return execAffineClamp(ops, n, out, mr, kind, minOuter);
            };
            addNarrowing(engine, keel::move(r));
        }
    }

    // affine-clamp of a divide-inner: max(lo,min(hi,(x-c)./d)) / min-outer
    // (rescale-then-saturate). Both clamp orders; the dedicated shift-div kernel.
    for (bool minOuter : {false, true}) {
        FusionRule r;
        r.name  = minOuter ? "affine_clamp_div_min_outer" : "affine_clamp_div";
        r.match = [minOuter](const ASTNode *node) {
            return matchAffineClampDiv(node, minOuter);
        };
        r.execute = [minOuter](const Value *ops, keel::usize n, Value &out,
                               keel::Allocator *mr) {
            return execAffineClampDiv(ops, n, out, mr, minOuter);
        };
        addNarrowing(engine, keel::move(r));
    }

    // abs(<inner>): every inner spelling except ShiftSub (abs_diff owns it).
    for (InnerKind kind : kInnerKindsNoShiftSub) {
        FusionRule r;
        r.name  = "abs_affine";
        r.match = [kind](const ASTNode *node) { return matchAbsAffine(node, kind); };
        r.execute = [kind](const Value *ops, keel::usize n, Value &out,
                           keel::Allocator *mr) {
            return execAbsAffine(ops, n, out, mr, kind);
        };
        addNarrowing(engine, keel::move(r));
    }

    FusionRule absDiff;
    absDiff.name  = "abs_diff";
    absDiff.match = matchAbsDiff;
    absDiff.execute = execAbsDiff;
    addNarrowing(engine, keel::move(absDiff));

    // abs(x./d) / abs((x-c)./d) — divide-inner abs (dedicated shift-div kernel).
    FusionRule absDiv;
    absDiv.name  = "abs_div";
    absDiv.match = [](const ASTNode *node)
                   -> keel::Optional<keel::Array<const ASTNode *>> {
        const ASTNode *arg = absArg(node);
        if (!arg) return keel::kNullOpt;
        return matchDivArg(arg);
    };
    absDiv.execute = execAbsDivInner;
    addNarrowing(engine, keel::move(absDiv));

    // unary-affine f(<inner>): one rule per (function, inner spelling). The
    // function-id and inner kind are baked into the captured closures, so every
    // affine spelling (a.*x±b, a.*x, x±c) of the argument fuses.
    using UF = numkit::ops::UnaryAffineFn;
    auto addUnaryAffine = [&engine](const char *name, const char *fname, UF fn) {
        for (InnerKind kind : kAllInnerKinds) {
            FusionRule r;
            r.name  = name;
            r.match = [fname, kind](const ASTNode *node)
                      -> keel::Optional<keel::Array<const ASTNode *>> {
                const ASTNode *arg = unaryCallArg(node, fname);
                if (!arg) return keel::kNullOpt;
                return matchInner(arg, kind);
            };
            r.execute = [kind, fn](const Value *ops, keel::usize n, Value &out,
                                   keel::Allocator *mr) {
                return execUnaryAffine(ops, n, out, mr, kind, fn);
            };
            addNarrowing(engine, keel::move(r));
        }
    };
    addUnaryAffine("sqrt_affine",  "sqrt",  UF::Sqrt);
    addUnaryAffine("floor_affine", "floor", UF::Floor);
    addUnaryAffine("ceil_affine",  "ceil",  UF::Ceil);
    addUnaryAffine("fix_affine",   "fix",   UF::Fix);    // trunc toward zero (exact)
    addUnaryAffine("round_affine", "round", UF::Round);  // half-away (CopySign+Trunc)

    // f(x./d) / f((x-c)./d) — the divide-inner variant (separate kernel).
    auto addUnaryDiv = [&engine](const char *name, const char *fname, UF fn) {
        FusionRule r;
        r.name  = name;
        r.match = [fname](const ASTNode *node)
                  -> keel::Optional<keel::Array<const ASTNode *>> {
            const ASTNode *arg = unaryCallArg(node, fname);
            if (!arg) return keel::kNullOpt;
            return matchDivArg(arg);
        };
        r.execute = [fn](const Value *ops, keel::usize n, Value &out,
                         keel::Allocator *mr) {
            return execUnaryDiv(ops, n, out, mr, fn);
        };
        addNarrowing(engine, keel::move(r));
    };
    addUnaryDiv("sqrt_div",  "sqrt",  UF::Sqrt);
    addUnaryDiv("floor_div", "floor", UF::Floor);
    addUnaryDiv("ceil_div",  "ceil",  UF::Ceil);
    addUnaryDiv("fix_div",   "fix",   UF::Fix);
    addUnaryDiv("round_div", "round", UF::Round);

    // (<inner>).^2: every inner spelling except ShiftSub (sq_diff owns it).
    for (InnerKind kind : kInnerKindsNoShiftSub) {
        FusionRule r;
        r.name  = "sq_affine";
        r.match = [kind](const ASTNode *node) { return matchSqAffine(node, kind); };
        r.execute = [kind](const Value *ops, keel::usize n, Value &out,
                           keel::Allocator *mr) {
            return execSqAffine(ops, n, out, mr, kind);
        };
        addNarrowing(engine, keel::move(r));
    }

    FusionRule sqDiff;
    sqDiff.name  = "sq_diff";
    sqDiff.match = matchSqDiff;
    sqDiff.execute = execSqDiff;
    addNarrowing(engine, keel::move(sqDiff));

    // (x./d).^2 / ((x-c)./d).^2 — divide-inner square (dedicated shift-div kernel).
    FusionRule sqDiv;
    sqDiv.name  = "sq_div";
    sqDiv.match = [](const ASTNode *node)
                  -> keel::Optional<keel::Array<const ASTNode *>> {
        const ASTNode *base = asSquare(node);
        if (!base) return keel::kNullOpt;
        return matchDivArg(base);
    };
    sqDiv.execute = execSqDivInner;
    addNarrowing(engine, keel::move(sqDiv));

    FusionRule sqrtSumSq;
    sqrtSumSq.name  = "sqrt_sumsq";
    sqrtSumSq.match = matchSqrtSumSq;
    sqrtSumSq.execute = execSqrtSumSq;
    addNarrowing(engine, keel::move(sqrtSumSq));

    FusionRule softThreshold;
    softThreshold.name  = "soft_threshold";
    softThreshold.match = matchSoftThreshold;
    softThreshold.execute = execSoftThreshold;
    addNarrowing(engine, keel::move(softThreshold));

    // transcendental-affine f(<inner>), f ∈ {exp, expm1} (always-real).
    using TF = numkit::ops::TransAffineFn;
    auto addTransAffine = [&engine](const char *name, const char *fname, TF fn) {
        for (InnerKind kind : kAllInnerKinds) {
            FusionRule r;
            r.name  = name;
            r.match = [fname, kind](const ASTNode *node)
                      -> keel::Optional<keel::Array<const ASTNode *>> {
                const ASTNode *arg = unaryCallArg(node, fname);
                if (!arg) return keel::kNullOpt;
                return matchInner(arg, kind);
            };
            r.execute = [kind, fn](const Value *ops, keel::usize n, Value &out,
                                   keel::Allocator *mr) {
                return execTransAffine(ops, n, out, mr, kind, fn);
            };
            addNarrowing(engine, keel::move(r));
        }
    };
    addTransAffine("exp_affine",   "exp",   TF::Exp);
    addTransAffine("expm1_affine", "expm1", TF::Expm1);
    addTransAffine("log_affine",   "log",   TF::Log);
    addTransAffine("log2_affine",  "log2",  TF::Log2);
    addTransAffine("log10_affine", "log10", TF::Log10);
    addTransAffine("sin_affine",   "sin",   TF::Sin);
    addTransAffine("cos_affine",   "cos",   TF::Cos);
    addTransAffine("tanh_affine",  "tanh",  TF::Tanh);
    addTransAffine("sinh_affine",  "sinh",  TF::Sinh);
    addTransAffine("atan_affine",  "atan",  TF::Atan);
    addTransAffine("asinh_affine", "asinh", TF::Asinh);
    addTransAffine("asin_affine",  "asin",  TF::Asin);   // decline |inner|>1
    addTransAffine("acos_affine",  "acos",  TF::Acos);   // decline |inner|>1
    addTransAffine("acosh_affine", "acosh", TF::Acosh);  // decline inner<1
    addTransAffine("atanh_affine", "atanh", TF::Atanh);  // decline |inner|>1
    addTransAffine("log1p_affine", "log1p", TF::Log1p);  // decline inner<-1
    addTransAffine("cosh_affine",  "cosh",  TF::Cosh);   // always-real (composed)
    addTransAffine("tan_affine",   "tan",   TF::Tan);    // always-real (TanVec mirror)

    // f(x./d) / f((x-c)./d) — divide-inner transcendentals (same f-set).
    auto addTransDiv = [&engine](const char *name, const char *fname, TF fn) {
        FusionRule r;
        r.name  = name;
        r.match = [fname](const ASTNode *node)
                  -> keel::Optional<keel::Array<const ASTNode *>> {
            const ASTNode *arg = unaryCallArg(node, fname);
            if (!arg) return keel::kNullOpt;
            return matchDivArg(arg);
        };
        r.execute = [fn](const Value *ops, keel::usize n, Value &out,
                         keel::Allocator *mr) {
            return execTransDiv(ops, n, out, mr, fn);
        };
        addNarrowing(engine, keel::move(r));
    };
    addTransDiv("exp_div",   "exp",   TF::Exp);
    addTransDiv("expm1_div", "expm1", TF::Expm1);
    addTransDiv("log_div",   "log",   TF::Log);
    addTransDiv("log2_div",  "log2",  TF::Log2);
    addTransDiv("log10_div", "log10", TF::Log10);
    addTransDiv("sin_div",   "sin",   TF::Sin);
    addTransDiv("cos_div",   "cos",   TF::Cos);
    addTransDiv("tanh_div",  "tanh",  TF::Tanh);
    addTransDiv("sinh_div",  "sinh",  TF::Sinh);
    addTransDiv("atan_div",  "atan",  TF::Atan);
    addTransDiv("asinh_div", "asinh", TF::Asinh);
    addTransDiv("asin_div",  "asin",  TF::Asin);
    addTransDiv("acos_div",  "acos",  TF::Acos);
    addTransDiv("acosh_div", "acosh", TF::Acosh);
    addTransDiv("atanh_div", "atanh", TF::Atanh);
    addTransDiv("log1p_div", "log1p", TF::Log1p);
    addTransDiv("cosh_div",  "cosh",  TF::Cosh);
    addTransDiv("tan_div",   "tan",   TF::Tan);

    // Complex/real squared-magnitude abs(X).^2, sum(abs(X).^2, dim), Euler exp, mul_conj, and real(sum(conj(A) .* B, dim)).
    {
        FusionRule complexZeros;
        complexZeros.name = "complex_zeros";
        complexZeros.match = [](const ASTNode *node) -> keel::Optional<keel::Array<const ASTNode *>> {
            const ASTNode *zArg = unaryCallArg(node, "complex");
            if (!zArg) return keel::kNullOpt;
            const ASTNode *zFn = calleeName(zArg);
            if (!zFn || zFn->strValue != "zeros" || zArg->children.size() < 2)
                return keel::kNullOpt;
            keel::Array<const ASTNode *> ops;
            for (keel::usize k = 1u; k < zArg->children.size(); ++k) {
                const ASTNode *ak = zArg->children[k].get();
                if (!isPureScalarOrFusableSubexpr(ak))
                    return keel::kNullOpt;
                ops.push_back(ak);
            }
            return ops;
        };
        complexZeros.execute = [](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) -> bool {
            if (n == 0u || n > Dims::kMaxRank) return false;
            keel::usize dimBuf[Dims::kMaxRank]{};
            keel::i32 nd = 0;
            auto parseDim = [](keel::f64 dv, keel::usize &dOut) noexcept -> bool {
                if (!keel::is_finite(dv) || dv != keel::floor(dv)) return false;
                dOut = (dv <= 0.0) ? 0u : keel::as<keel::usize>(dv);
                return true;
            };
            if (n == 1u) {
                const Value &a0 = ops[0];
                if (a0.isChar() || a0.isString()) return false;
                if (a0.isScalar() && a0.type() == ValueType::DOUBLE && !a0.isComplex()) {
                    keel::usize d = 0u;
                    if (!parseDim(a0.toScalar(), d)) return false;
                    dimBuf[0] = d; dimBuf[1] = d; nd = 2;
                } else if (a0.type() == ValueType::DOUBLE && !a0.isComplex()
                           && a0.dims().isVector() && a0.numel() >= 2u && a0.numel() <= Dims::kMaxRank) {
                    nd = keel::as<keel::i32>(a0.numel());
                    const keel::f64 *dp = a0.doubleData();
                    for (keel::i32 i = 0; i < nd; ++i)
                        if (!parseDim(dp[i], dimBuf[i])) return false;
                } else {
                    return false;
                }
            } else {
                nd = keel::as<keel::i32>(n);
                for (keel::i32 i = 0; i < nd; ++i) {
                    if (!isRealDoubleScalar(ops[i])) return false;
                    if (!parseDim(ops[i].toScalar(), dimBuf[i])) return false;
                }
            }
            const Dims targetD(dimBuf, nd);
            if (targetD.numel() == 1u && targetD.ndim() <= 2) {
                out = Value::complexScalar(0.0, 0.0, mr);
                return true;
            }
            if (out.isHeapType(ValueType::COMPLEX) && !out.isSingleComplex()
                && out.heapRefCount() == 1 && out.dims() == targetD) {
                keel::mem_zero(out.complexDataMut(), targetD.numel() * sizeof(keel::c64));
                return true;
            }
            out = ops::createForDimsUninit(targetD, ValueType::COMPLEX, mr);
            if (targetD.numel() > 0u)
                keel::mem_zero(out.complexDataMut(), targetD.numel() * sizeof(keel::c64));
            return true;
        };
        engine.addFusionRule(keel::move(complexZeros));
    }
    for (bool isSub : {false, true}) {
        FusionRule ewiseBlend;
        ewiseBlend.name = isSub ? "ewise_blend_sub" : "ewise_blend_add";
        ewiseBlend.match = [isSub](const ASTNode *node) -> keel::Optional<keel::Array<const ASTNode *>> {
            const ASTNode *root = asBinOp(node, isSub ? "-" : "+");
            if (!root) return keel::kNullOpt;
            const ASTNode *p1 = asBinOp(root->children[0].get(), ".*");
            const ASTNode *p2 = asBinOp(root->children[1].get(), ".*");
            if (!p1 || !p2) return keel::kNullOpt;
            // Skip pure-leaf scalar axpby (`a.*x ± b.*y`) which `axpby` already owns!
            if (asPureProduct(p1) && asPureProduct(p2))
                return keel::kNullOpt;
            const ASTNode *x1 = p1->children[0].get(), *y1 = p1->children[1].get();
            const ASTNode *x2 = p2->children[0].get(), *y2 = p2->children[1].get();
            if (!isPureScalarOrFusableSubexpr(x1) || !isPureScalarOrFusableSubexpr(y1)
                || !isPureScalarOrFusableSubexpr(x2) || !isPureScalarOrFusableSubexpr(y2))
                return keel::kNullOpt;
            return keel::Array<const ASTNode *>{x1, y1, x2, y2};
        };
        ewiseBlend.execute = [isSub](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) -> bool {
            if (n != 4u) return false;
            const Value &a0 = ops[0], &b0 = ops[1], &a1 = ops[2], &b1 = ops[3];
            for (keel::usize k = 0u; k < 4u; ++k) {
                if (ops[k].isEmpty() || ops[k].isSingleComplex()) return false;
                if (!ops[k].isComplex() && ops[k].type() != ValueType::DOUBLE) return false;
            }
            const Dims *shape = nullptr;
            for (keel::usize k = 0u; k < 4u; ++k) {
                if (!ops[k].isScalar()) {
                    if (shape && *shape != ops[k].dims()) return false;
                    shape = &ops[k].dims();
                }
            }
            if (!shape || shape->numel() < kFusionMinElems) return false;
            const keel::usize len = shape->numel();
            const bool anyCx = a0.isComplex() || b0.isComplex() || a1.isComplex() || b1.isComplex();
            if (!anyCx) {
                const keel::f64 s0 = a0.isScalar() ? a0.toScalar() : 0.0;
                const keel::f64 t0 = b0.isScalar() ? b0.toScalar() : 0.0;
                const keel::f64 s1 = a1.isScalar() ? a1.toScalar() : 0.0;
                const keel::f64 t1 = b1.isScalar() ? b1.toScalar() : 0.0;
                const keel::f64 *pa0 = a0.isScalar() ? nullptr : a0.doubleData();
                const keel::f64 *pb0 = b0.isScalar() ? nullptr : b0.doubleData();
                const keel::f64 *pa1 = a1.isScalar() ? nullptr : a1.doubleData();
                const keel::f64 *pb1 = b1.isScalar() ? nullptr : b1.doubleData();
                if (!out.isHeapDouble() || out.heapRefCount() != 1 || out.dims() != *shape
                    || out.rawData() == pa0 || out.rawData() == pb0
                    || out.rawData() == pa1 || out.rawData() == pb1) {
                    out = ops::createForDimsUninit(*shape, ValueType::DOUBLE, mr);
                }
                keel::f64 *dst = out.doubleDataMut();
                numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                    [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                        for (keel::usize i = s; i < e; ++i) {
                            const keel::f64 u0 = pa0 ? pa0[i] : s0;
                            const keel::f64 v0 = pb0 ? pb0[i] : t0;
                            const keel::f64 u1 = pa1 ? pa1[i] : s1;
                            const keel::f64 v1 = pb1 ? pb1[i] : t1;
                            const keel::f64 p0 = u0 * v0;
                            const keel::f64 p1 = u1 * v1;
                            dst[i] = isSub ? (p0 - p1) : (p0 + p1);
                        }
                    },
                    numkit::detail::kElementwiseMaxWorkers);
                return true;
            }
            auto readCx = [](const Value &v) noexcept -> keel::c64 {
                return v.isComplex() ? v.toComplex() : keel::c64(v.toScalar(), 0.0);
            };
            const keel::c64 sc0 = a0.isScalar() ? readCx(a0) : keel::c64{};
            const keel::c64 tc0 = b0.isScalar() ? readCx(b0) : keel::c64{};
            const keel::c64 sc1 = a1.isScalar() ? readCx(a1) : keel::c64{};
            const keel::c64 tc1 = b1.isScalar() ? readCx(b1) : keel::c64{};
            const keel::c64 *ca0 = (!a0.isScalar() && a0.isComplex())  ? a0.complexData() : nullptr;
            const keel::f64 *ra0 = (!a0.isScalar() && !a0.isComplex()) ? a0.doubleData()  : nullptr;
            const keel::c64 *cb0 = (!b0.isScalar() && b0.isComplex())  ? b0.complexData() : nullptr;
            const keel::f64 *rb0 = (!b0.isScalar() && !b0.isComplex()) ? b0.doubleData()  : nullptr;
            const keel::c64 *ca1 = (!a1.isScalar() && a1.isComplex())  ? a1.complexData() : nullptr;
            const keel::f64 *ra1 = (!a1.isScalar() && !a1.isComplex()) ? a1.doubleData()  : nullptr;
            const keel::c64 *cb1 = (!b1.isScalar() && b1.isComplex())  ? b1.complexData() : nullptr;
            const keel::f64 *rb1 = (!b1.isScalar() && !b1.isComplex()) ? b1.doubleData()  : nullptr;

            if (!out.isHeapType(ValueType::COMPLEX) || out.isSingleComplex()
                || out.heapRefCount() != 1 || out.dims() != *shape
                || out.rawData() == a0.rawData() || out.rawData() == b0.rawData()
                || out.rawData() == a1.rawData() || out.rawData() == b1.rawData()) {
                out = ops::createForDimsUninit(*shape, ValueType::COMPLEX, mr);
            }
            keel::c64 *dst = out.complexDataMut();
            numkit::detail::parallel_for(len, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize e) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    if (ra0 && cb0 && ra1 && cb1) {
                        // Hot `sample_at_delay` / `shift_fractional` shape: `(1-a) .* sig0 + a .* sig1`!
                        for (keel::usize i = s; i < e; ++i) {
                            const keel::c64 p0 = ra0[i] * cb0[i];
                            const keel::c64 p1 = ra1[i] * cb1[i];
                            dst[i] = isSub ? (p0 - p1) : (p0 + p1);
                        }
                    } else {
                        for (keel::usize i = s; i < e; ++i) {
                            const keel::c64 u0 = ca0 ? ca0[i] : (ra0 ? keel::c64(ra0[i], 0.0) : sc0);
                            const keel::c64 v0 = cb0 ? cb0[i] : (rb0 ? keel::c64(rb0[i], 0.0) : tc0);
                            const keel::c64 u1 = ca1 ? ca1[i] : (ra1 ? keel::c64(ra1[i], 0.0) : sc1);
                            const keel::c64 v1 = cb1 ? cb1[i] : (rb1 ? keel::c64(rb1[i], 0.0) : tc1);
                            const keel::c64 p0 = u0 * v0;
                            const keel::c64 p1 = u1 * v1;
                            dst[i] = isSub ? (p0 - p1) : (p0 + p1);
                        }
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return true;
        };
        addNarrowing(engine, keel::move(ewiseBlend));
    }
    {
        FusionRule absSqSumDim;
        absSqSumDim.name = "abs_sq_sum_dim";
        absSqSumDim.match = matchAbsSqSumDim;
        absSqSumDim.execute = execAbsSqSumDim;
        engine.addFusionRule(keel::move(absSqSumDim));
    }
    {
        FusionRule absSq;
        absSq.name = "abs_sq";
        absSq.match = matchAbsSq;
        absSq.execute = execAbsSq;
        engine.addFusionRule(keel::move(absSq));
    }
    for (bool isStar : {true, false}) {
        FusionRule eulerExp;
        eulerExp.name = isStar ? "euler_exp_mtimes" : "euler_exp_times";
        eulerExp.match = [isStar](const ASTNode *node) {
            return matchEulerExpProd(node, isStar);
        };
        eulerExp.execute = [isStar](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
            return execEulerExpProd(ops, n, out, mr, isStar);
        };
        addNarrowing(engine, keel::move(eulerExp));
    }
    for (bool conjRhs : {true, false}) {
        FusionRule mulConj;
        mulConj.name = conjRhs ? "mul_conj_rhs" : "mul_conj_lhs";
        mulConj.match = [conjRhs](const ASTNode *node) {
            return matchMulConj(node, conjRhs);
        };
        mulConj.execute = execMulConj;
        addNarrowing(engine, keel::move(mulConj));
    }
    {
        FusionRule realSumConjMul;
        realSumConjMul.name = "real_sum_conj_mul";
        realSumConjMul.match = matchRealSumConjMul;
        realSumConjMul.execute = execRealSumConjMul;
        engine.addFusionRule(keel::move(realSumConjMul));
    }

    // ---- Stage 3/4 general-purpose reduction, blend, ratio-clamp, & cast rules --
    {
        FusionRule r;
        r.name = "matmul_mul_sum_dim";
        r.match = matchMatmulMulSumDim;
        r.execute = execMatmulMulSumDim;
        addNarrowing(engine, keel::move(r));
    }
    {
        FusionRule r;
        r.name = "sq_mul_sum_dim";
        r.match = matchSqMulSumDim;
        r.execute = [](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
            return execMulSumDim(ops, n, out, mr, /*squareA=*/true);
        };
        engine.addFusionRule(keel::move(r));
    }
    {
        FusionRule r;
        r.name = "mul_sum_dim";
        r.match = matchMulSumDim;
        r.execute = [](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
            return execMulSumDim(ops, n, out, mr, /*squareA=*/false);
        };
        addNarrowing(engine, keel::move(r));
    }
    for (bool minOuter : {false, true}) {
        for (bool hasScale : {true, false}) {
            FusionRule r;
            r.name = "ratio_shift_clamp_scale";
            r.match = [minOuter, hasScale](const ASTNode *node) {
                return matchRatioShiftClampScale(node, minOuter, hasScale);
            };
            r.execute = [minOuter, hasScale](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
                return execRatioSubClampScale(ops, n, out, mr, minOuter, hasScale);
            };
            engine.addFusionRule(keel::move(r));
        }
    }
    for (bool isSub : {false, true}) {
        FusionRule r;
        r.name = isSub ? "blend_2d_sub_div" : "blend_2d_add_div";
        r.match = [isSub](const ASTNode *node) -> keel::Optional<keel::Array<const ASTNode *>> {
            const ASTNode *div = asBinOp(node, "./");
            if (!div) return keel::kNullOpt;
            const ASTNode *num = asBinOp(div->children[0].get(), isSub ? "-" : "+");
            const ASTNode *den = div->children[1].get();
            if (!num || !isPureScalarOrFusableSubexpr(den)) return keel::kNullOpt;
            const ASTNode *p1 = asBinOp(num->children[0].get(), ".*");
            const ASTNode *p2 = asBinOp(num->children[1].get(), ".*");
            if (!p1 || !p2) return keel::kNullOpt;
            const ASTNode *x  = p1->children[0].get();
            const ASTNode *w1 = p1->children[1].get();
            const ASTNode *y  = p2->children[0].get();
            const ASTNode *w2 = p2->children[1].get();
            if (!isPureScalarOrFusableSubexpr(x) || !isPureScalarOrFusableSubexpr(w1) ||
                !isPureScalarOrFusableSubexpr(y) || !isPureScalarOrFusableSubexpr(w2))
                return keel::kNullOpt;
            return keel::Array<const ASTNode *>{x, w1, y, w2, den};
        };
        r.execute = [isSub](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
            return execBlend2DDiv(ops, n, out, mr, isSub ? -1.0 : +1.0, false, false, false);
        };
        engine.addFusionRule(keel::move(r));
    }
    {
        FusionRule r;
        r.name = "uint8_shift_scale";
        r.match = matchUInt8ShiftScale;
        r.execute = execUInt8ShiftScale;
        engine.addFusionRule(keel::move(r));
    }
    for (InnerKind kind : kAllInnerKinds) {
        FusionRule r;
        r.name = "uint8_affine";
        r.match = [kind](const ASTNode *node) { return matchUInt8Affine(node, kind); };
        r.execute = [kind](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
            return execUInt8Affine(ops, n, out, mr, kind);
        };
        engine.addFusionRule(keel::move(r));
    }
    for (bool minOuter : {false, true}) {
        FusionRule r;
        r.name = "uint16_floor_clamp";
        r.match = [minOuter](const ASTNode *node) { return matchUInt16FloorClamp(node, minOuter); };
        r.execute = [minOuter](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
            return execUInt16FloorClamp(ops, n, out, mr, minOuter);
        };
        engine.addFusionRule(keel::move(r));
    }
    for (bool isSub : {true, false}) {
        FusionRule r;
        r.name = isSub ? "uint16_floor_sub" : "uint16_floor_add";
        r.match = [isSub](const ASTNode *node) {
            return matchUInt16FloorShift(node, isSub ? "-" : "+");
        };
        r.execute = [isSub](const Value *ops, keel::usize n, Value &out, keel::Allocator *mr) {
            return execUInt16FloorShift(ops, n, out, mr, isSub ? -1.0 : +1.0);
        };
        engine.addFusionRule(keel::move(r));
    }

    // Fused self-comparison filter `x(x op c)` / `x(c op x)` (for `>`, `>=`, `<`, `<=`,
    // `==`, `~=`): performs a parallel two-pass count + uninitialized gather directly
    // from `x` without allocating or scanning an intermediate `logical` mask array.
    struct CmpSpec {
        const char *opStr;
        const char *ruleName;
        keel::i32   code;  // 0:>, 1:>=, 2:<, 3:<=, 4:==, 5:~=
        keel::i32   flippedCode;
    };
    static constexpr CmpSpec kCmpSpecs[] = {
        {">",  "self_filter_gt_scalar", 0, 2},
        {">=", "self_filter_ge_scalar", 1, 3},
        {"<",  "self_filter_lt_scalar", 2, 0},
        {"<=", "self_filter_le_scalar", 3, 1},
        {"==", "self_filter_eq_scalar", 4, 4},
        {"~=", "self_filter_ne_scalar", 5, 5},
    };
    auto evalSelfCmp = [](keel::f64 xv, keel::f64 cv, keel::i32 cmpCode) noexcept -> bool {
        switch (cmpCode) {
        case 0:  return xv > cv;
        case 1:  return xv >= cv;
        case 2:  return xv < cv;
        case 3:  return xv <= cv;
        case 4:  return xv == cv;
        default: return xv != cv;
        }
    };
    for (const CmpSpec &spec : kCmpSpecs) {
        for (bool rhsScalar : {true, false}) {
            const keel::i32 activeCode = rhsScalar ? spec.code : spec.flippedCode;
            const char     *opStr      = spec.opStr;
            FusionRule      r;
            r.name = spec.ruleName;
            r.match = [opStr, rhsScalar](
                          const ASTNode *node) -> keel::Optional<keel::Array<const ASTNode *>> {
                if (!node || node->type != NodeType::CALL || node->children.size() != 2)
                    return keel::kNullOpt;
                const ASTNode *base = node->children[0].get();
                if (!base || base->type != NodeType::IDENTIFIER)
                    return keel::kNullOpt;
                const ASTNode *cmp = asBinOp(node->children[1].get(), opStr);
                if (!cmp)
                    return keel::kNullOpt;
                const ASTNode *lhs = cmp->children[0].get();
                const ASTNode *rhs = cmp->children[1].get();
                if (rhsScalar) {
                    if (!lhs || lhs->type != NodeType::IDENTIFIER
                        || lhs->strValue != base->strValue)
                        return keel::kNullOpt;
                    if (!isPureScalarOrFusableSubexpr(rhs)
                        || (rhs->type == NodeType::IDENTIFIER && rhs->strValue == base->strValue))
                        return keel::kNullOpt;
                    return keel::Array<const ASTNode *>{lhs, rhs};
                }
                if (!rhs || rhs->type != NodeType::IDENTIFIER
                    || rhs->strValue != base->strValue)
                    return keel::kNullOpt;
                if (!isPureScalarOrFusableSubexpr(lhs)
                    || (lhs->type == NodeType::IDENTIFIER && lhs->strValue == base->strValue))
                    return keel::kNullOpt;
                return keel::Array<const ASTNode *>{rhs, lhs};
            };
            r.execute = [activeCode, evalSelfCmp](const Value *ops, keel::usize n, Value &out,
                                                  keel::Allocator *mr) -> bool {
                if (n != 2) return false;
                const Value &xVal = ops[0];
                const Value &cVal = ops[1];
                const bool isDbl = xVal.isHeapDouble() && isRealDoubleScalar(cVal);
                const bool isSgl = xVal.isHeapType(ValueType::SINGLE)
                                   && cVal.isScalar() && !cVal.isComplex()
                                   && (cVal.type() == ValueType::DOUBLE || cVal.type() == ValueType::SINGLE);
                if (!isDbl && !isSgl)
                    return false;
                const keel::usize len = xVal.numel();
                if (len < kFusionMinElems)
                    return false;
                const keel::f64 thr = (cVal.type() == ValueType::SINGLE)
                                          ? keel::as<keel::f64>(cVal.singleData()[0])
                                          : cVal.toScalar();

                const bool colResult =
                    !(!xVal.dims().is3D() && xVal.dims().ndim() <= 2
                      && xVal.dims().rows() == 1 && xVal.dims().cols() != 1);

                auto runFilterTyped = [&](const auto *src, ValueType outVt) -> bool {
                    using Elem = keel::RemoveConst<keel::RemovePointer<decltype(src)>>;
                    if (len >= 65536u) {
                        constexpr keel::usize kMaxChunks = 64u;
                        const keel::usize chunkSize = (len + kMaxChunks - 1u) / kMaxChunks;
                        const keel::usize nChunks   = (len + chunkSize - 1u) / chunkSize;
                        keel::usize counts[kMaxChunks]{};
                        keel::usize offsets[kMaxChunks]{};

                        keel::parallel_for(
                            nChunks, 2u,
                            [&](keel::usize c0, keel::usize c1) {
                                for (keel::usize c = c0; c < c1; ++c) {
                                    const keel::usize s = c * chunkSize;
                                    const keel::usize e = keel::min(len, s + chunkSize);
                                    keel::usize cnt = 0;
                                    for (keel::usize i = s; i < e; ++i)
                                        cnt += keel::as<keel::usize>(evalSelfCmp(keel::as<keel::f64>(src[i]), thr, activeCode));
                                    counts[c] = cnt;
                                }
                            },
                            8u);

                        keel::usize selected = 0;
                        for (keel::usize c = 0; c < nChunks; ++c) {
                            offsets[c] = selected;
                            selected  += counts[c];
                        }
                        const keel::usize rr = colResult ? selected : 1u;
                        const keel::usize cc = colResult ? 1u : selected;
                        out = Value::matrixUninit(rr, cc, outVt, mr);
                        if (selected == 0)
                            return true;
                        Elem *dst = static_cast<Elem *>(out.rawDataMut());
                        keel::parallel_for(
                            nChunks, 2u,
                            [&](keel::usize c0, keel::usize c1) {
                                for (keel::usize c = c0; c < c1; ++c) {
                                    if (counts[c] == 0) continue;
                                    const keel::usize s = c * chunkSize;
                                    const keel::usize e = keel::min(len, s + chunkSize);
                                    Elem *outChunk = dst + offsets[c];
                                    keel::usize wp = 0;
                                    for (keel::usize i = s; i < e; ++i) {
                                        const Elem v = src[i];
                                        if (evalSelfCmp(keel::as<keel::f64>(v), thr, activeCode))
                                            outChunk[wp++] = v;
                                    }
                                }
                            },
                            8u);
                        return true;
                    }

                    keel::usize selected = 0;
                    for (keel::usize i = 0; i < len; ++i)
                        selected += keel::as<keel::usize>(evalSelfCmp(keel::as<keel::f64>(src[i]), thr, activeCode));
                    const keel::usize rr = colResult ? selected : 1u;
                    const keel::usize cc = colResult ? 1u : selected;
                    out = Value::matrixUninit(rr, cc, outVt, mr);
                    if (selected > 0) {
                        Elem *dst = static_cast<Elem *>(out.rawDataMut());
                        keel::usize wp = 0;
                        for (keel::usize i = 0; i < len; ++i) {
                            const Elem v = src[i];
                            if (evalSelfCmp(keel::as<keel::f64>(v), thr, activeCode))
                                dst[wp++] = v;
                        }
                    }
                    return true;
                };

                if (isDbl)
                    return runFilterTyped(xVal.doubleDataFast(), ValueType::DOUBLE);
                return runFilterTyped(xVal.singleData(), ValueType::SINGLE);
            };
            engine.addFusionRule(keel::move(r));
        }
    }
}

} // namespace numkit
