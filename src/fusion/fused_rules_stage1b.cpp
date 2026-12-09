#include "fused_rules_shared.hpp"

namespace numkit {
using namespace fusion_detail;
void registerFusionRulesStage1a(Engine &engine);
namespace {

// ---- unary-affine:  f(<inner>),  f ∈ {sqrt, floor, ceil} ---------------

bool execUnaryAffine(const Value *ops, keel::usize n, Value &out,
                     keel::Allocator *mr, InnerKind kind,
                     keel::vmath::UnaryOp fn) {
    keel::f64 scale = 0.0, offset = 0.0;
    const Value *x = nullptr;
    if (bindInner(ops, n, kind, scale, offset, x)) {
        const keel::usize N = x->numel();
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        if (fn == keel::vmath::UnaryOp::Sqrt) {
            if (!keel::vmath::try_unary_affine(fn, x->doubleData(), scale, offset,
                                               out.doubleDataMut(), N)) {
                out = Value();
                return false;  // negative real → complex per-op path
            }
        } else {
            keel::vmath::unary_affine(fn, x->doubleData(), scale, offset,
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
            if (fn == keel::vmath::UnaryOp::Sqrt) {
                if (!keel::vmath::try_unary_affine(fn, sx->singleData(), fscale, foffset,
                                                   out.singleDataMut(), N)) {
                    out = Value();
                    return false;
                }
            } else {
                keel::vmath::unary_affine(fn, sx->singleData(), fscale, foffset,
                                          out.singleDataMut(), N);
            }
            return true;
        }
    }
    // complex array: sqrt → whole-complex std::sqrt (total, no domain decline);
    // floor/ceil/fix/round → component-wise (nk's per-op complex rounding).
    auto tryCxUnaryAffine = [&]<class C>(C) -> bool {
        constexpr ValueType cxVt = keel::IsSame<C, keel::c32> ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
        C cscale, coffset;
        bool affine = false;
        const Value *cx = nullptr;
        if (bindInnerCxT<C>(ops, n, kind, cscale, coffset, affine, cx)) {
            allocOrStealFused(out, *cx, cxVt, mr);
            if (fn == keel::vmath::UnaryOp::Sqrt)
                keel::vmath::fused_sqrt_affine_cx(cx->data<C>(), cscale, coffset, affine,
                                                  out.dataMut<C>(), cx->numel());
            else
                keel::vmath::fused_round_like_affine_cx(cx->data<C>(), cscale, coffset,
                                                        affine, fn, out.dataMut<C>(),
                                                        cx->numel());
            return true;
        }
        return false;
    };
    return tryCxUnaryAffine(keel::c64{}) || tryCxUnaryAffine(keel::c32{});
}

// f((x-sub)/div) for f ∈ {sqrt, floor, ceil}. sqrt declines on a negative inner.
bool execUnaryDiv(const Value *ops, keel::usize n, Value &out,
                  keel::Allocator *mr, keel::vmath::UnaryOp fn) {
    keel::f64 sub = 0.0, div = 0.0;
    const Value *x = nullptr;
    if (bindDivInner(ops, n, sub, div, x)) {
        const keel::usize N = x->numel();
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        if (fn == keel::vmath::UnaryOp::Sqrt) {
            if (!keel::vmath::try_unary_shift_div(fn, x->doubleData(), sub, div,
                                                  out.doubleDataMut(), N)) {
                out = Value();
                return false;
            }
        } else {
            keel::vmath::unary_shift_div(fn, x->doubleData(), sub, div,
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
            if (fn == keel::vmath::UnaryOp::Sqrt) {
                if (!keel::vmath::try_unary_shift_div(fn, sx->singleData(), fsub, fdiv,
                                                      out.singleDataMut(), N)) {
                    out = Value();
                    return false;
                }
            } else {
                keel::vmath::unary_shift_div(fn, sx->singleData(), fsub, fdiv,
                                             out.singleDataMut(), N);
            }
            return true;
        }
    }
    auto tryCxUnaryDiv = [&]<class C>(C) -> bool {
        constexpr ValueType cxVt = keel::IsSame<C, keel::c32> ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
        C csub, cdiv;
        const Value *cx = nullptr;
        if (bindDivInnerCxT<C>(ops, n, csub, cdiv, cx)) {
            allocOrStealFused(out, *cx, cxVt, mr);
            if (fn == keel::vmath::UnaryOp::Sqrt)
                keel::vmath::fused_sqrt_shift_div_cx(cx->data<C>(), csub, cdiv,
                                                     out.dataMut<C>(), cx->numel());
            else
                keel::vmath::fused_round_like_shift_div_cx(cx->data<C>(), csub, cdiv, fn,
                                                           out.dataMut<C>(), cx->numel());
            return true;
        }
        return false;
    };
    return tryCxUnaryDiv(keel::c64{}) || tryCxUnaryDiv(keel::c32{});
}

// ---- square / magnitude:  (a.*x±b).^2,  (x-y).^2,  sqrt(x.^2+y.^2) ------
// All keyed on `.^ 2` literal nodes (the AST is unchanged by the x.^2==x.*x
// runtime fast-path), and bit-exact because each square is a plain Mul.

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
        keel::vmath::fused_sq_affine(x->doubleData(), scale, offset, out.doubleDataMut(),
                                     x->numel());
        return true;
    }
    auto tryCxSqAffine = [&]<class C>(C) -> bool {
        constexpr ValueType cxVt = keel::IsSame<C, keel::c32> ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
        C cscale, coffset;
        bool affine = false;
        const Value *cx = nullptr;
        if (bindInnerCxT<C>(ops, n, kind, cscale, coffset, affine, cx)) {
            allocOrStealFused(out, *cx, cxVt, mr);
            keel::vmath::fused_sq_affine_cx(cx->data<C>(), cscale, coffset, affine,
                                            out.dataMut<C>(), cx->numel());
            return true;
        }
        return false;
    };
    return tryCxSqAffine(keel::c64{}) || tryCxSqAffine(keel::c32{});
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
        keel::vmath::fused_sq_diff(A.doubleData(), B.doubleData(), out.doubleDataMut(),
                                   A.numel());
        return true;
    }
    if (aArr && isRealDoubleScalar(B)) {
        allocOrStealFused(out, A, ValueType::DOUBLE, mr);
        keel::vmath::fused_sq_affine(A.doubleData(), 1.0, -B.toScalar(),
                                     out.doubleDataMut(), A.numel());
        return true;
    }
    if (bArr && isRealDoubleScalar(A)) {
        allocOrStealFused(out, B, ValueType::DOUBLE, mr);
        keel::vmath::fused_sq_affine(B.doubleData(), 1.0, -A.toScalar(),
                                     out.doubleDataMut(), B.numel());
        return true;
    }
    // complex (z - w).^2 (two arrays) and array-scalar (z-c).^2 / (c-z).^2 — the
    // dedicated complex diff kernels do a genuine subtract then std::pow(·,2).
    auto tryCxSqDiff = [&]<class C>(C) -> bool {
        constexpr ValueType cxVt = keel::IsSame<C, keel::c32> ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
        if (isFusibleCxArrayT<C>(A) && isFusibleCxArrayT<C>(B) && A.dims() == B.dims()) {
            allocOrStealFused(out, A, cxVt, mr, &B);
            keel::vmath::fused_sq_diff_cx(A.data<C>(), B.data<C>(), out.dataMut<C>(), A.numel());
            return true;
        }
        C csc;
        if (isFusibleCxArrayT<C>(A) && asCxScalarT<C>(B, csc)) {   // (z - c).^2
            allocOrStealFused(out, A, cxVt, mr);
            keel::vmath::fused_sq_diff_scalar_cx(A.data<C>(), csc, /*rev=*/false,
                                                 out.dataMut<C>(), A.numel());
            return true;
        }
        if (isFusibleCxArrayT<C>(B) && asCxScalarT<C>(A, csc)) {   // (c - z).^2
            allocOrStealFused(out, B, cxVt, mr);
            keel::vmath::fused_sq_diff_scalar_cx(B.data<C>(), csc, /*rev=*/true,
                                                 out.dataMut<C>(), B.numel());
            return true;
        }
        return false;
    };
    return tryCxSqDiff(keel::c64{}) || tryCxSqDiff(keel::c32{});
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
        keel::vmath::fused_sq_shift_div(x->doubleData(), sub, div, out.doubleDataMut(),
                                        x->numel());
        return true;
    }
    auto tryCxSqDiv = [&]<class C>(C) -> bool {
        constexpr ValueType cxVt = keel::IsSame<C, keel::c32> ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
        C csub, cdiv;
        const Value *cx = nullptr;
        if (bindDivInnerCxT<C>(ops, n, csub, cdiv, cx)) {   // ((z-c)./d).^2 complex
            allocOrStealFused(out, *cx, cxVt, mr);
            keel::vmath::fused_sq_shift_div_cx(cx->data<C>(), csub, cdiv, out.dataMut<C>(), cx->numel());
            return true;
        }
        return false;
    };
    return tryCxSqDiv(keel::c64{}) || tryCxSqDiv(keel::c32{});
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
        keel::vmath::fused_abs_shift_div(x->doubleData(), sub, div, out.doubleDataMut(),
                                         x->numel());
        return true;
    }
    auto tryCxAbsDiv = [&]<class C>(C) -> bool {
        using R = keel::vmath::RealOf<C>;
        constexpr ValueType outVt = keel::IsSame<C, keel::c32> ? ValueType::SINGLE : ValueType::DOUBLE;
        C csub, cdiv;
        const Value *cx = nullptr;
        if (bindDivInnerCxT<C>(ops, n, csub, cdiv, cx)) {   // |z./d| → real out
            allocOrStealFused(out, *cx, outVt, mr);
            keel::vmath::fused_abs_shift_div_cx(cx->data<C>(), csub, cdiv, out.dataMut<R>(), cx->numel());
            return true;
        }
        return false;
    };
    return tryCxAbsDiv(keel::c64{}) || tryCxAbsDiv(keel::c32{});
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
        keel::vmath::fused_sqrt_sum_sq(x.doubleData(), y.doubleData(), out.doubleDataMut(),
                                       x.numel());
        return true;
    }
    // complex sqrt(z.^2 + w.^2) → std::sqrt(pow(z,2)+pow(w,2)) (complex out).
    if (isFusibleComplexArray(x) && isFusibleComplexArray(y) && x.dims() == y.dims()) {
        allocOrStealFused(out, x, ValueType::COMPLEX, mr, &y);
        keel::vmath::fused_sqrt_sum_sq_cx(x.complexData(), y.complexData(),
                                          out.complexDataMut(), x.numel());
        return true;
    }
    if (isFusibleComplexSingleArray(x) && isFusibleComplexSingleArray(y) && x.dims() == y.dims()) {
        allocOrStealFused(out, x, ValueType::COMPLEX_SINGLE, mr, &y);
        keel::vmath::fused_sqrt_sum_sq_cx(x.complexSingleData(), y.complexSingleData(),
                                          out.complexSingleDataMut(), x.numel());
        return true;
    }
    if (isFusibleSingleArray(x) && isFusibleSingleArray(y) && x.dims() == y.dims()) {
        allocOrStealFused(out, x, ValueType::SINGLE, mr, &y);
        keel::vmath::fused_sqrt_sum_sq_f32(x.singleData(), y.singleData(),
                                           out.singleDataMut(), x.numel());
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
    if (isRealDoubleScalar(t)) {
        if (x.type() == ValueType::DOUBLE && !x.isComplex() &&
            x.numel() >= kFusionMinElems) {
            allocOrStealFused(out, x, ValueType::DOUBLE, mr);
            keel::vmath::fused_soft_threshold(x.doubleData(), t.toScalar(), out.doubleDataMut(),
                                              x.numel());
            return true;
        }
        if (isFusibleComplexArray(x)) {                  // sign(z).*max(0,|z|-t) → complex
            allocOrStealFused(out, x, ValueType::COMPLEX, mr);
            keel::vmath::fused_soft_threshold_cx(x.complexData(), t.toScalar(),
                                                 out.complexDataMut(), x.numel());
            return true;
        }
    }
    keel::f32 ft = 0.0f;
    if (isFusibleComplexSingleArray(x) && asRealSingleScalar(t, ft)) {
        allocOrStealFused(out, x, ValueType::COMPLEX_SINGLE, mr);
        keel::vmath::fused_soft_threshold_cx(x.complexSingleData(), ft,
                                             out.complexSingleDataMut(), x.numel());
        return true;
    }
    return false;
}


}

void registerFusionRulesStage1(Engine &engine) {
    registerFusionRulesStage1a(engine);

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
    using UF = keel::vmath::UnaryOp;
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
    addUnaryAffine("fix_affine",   "fix",   UF::Trunc);  // trunc toward zero (exact)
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
    addUnaryDiv("fix_div",   "fix",   UF::Trunc);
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

}
} // namespace numkit
