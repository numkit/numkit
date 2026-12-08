#include "fused_rules_shared.hpp"

namespace numkit {
namespace {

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


keel::Optional<keel::Array<const ASTNode *>>
matchAffineClampDiv(const ASTNode *node, bool minOuter) {
    auto cs = peelClamp(node, minOuter);
    if (!cs || !isPureLeaf(cs->lo) || !isPureLeaf(cs->hi)) return keel::kNullOpt;
    auto inner = matchDivArg(cs->inner);
    if (!inner) return keel::kNullOpt;
    keel::Array<const ASTNode *> ops{cs->lo, cs->hi};
    ops.append(*inner);
    return ops;
}

bool execAffineClampDiv(const Value *ops, keel::usize n, Value &out,
                        keel::Allocator *mr, bool minOuter) {
    if (n < 3) return false;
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

}

void registerFusionRulesStage1a(Engine &engine) {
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
    absDiff.name    = "abs_diff";
    absDiff.match   = matchAbsDiff;
    absDiff.execute = execAbsDiff;
    addNarrowing(engine, keel::move(absDiff));

}
} // namespace numkit
