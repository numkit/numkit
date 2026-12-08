#include "fused_rules_shared.hpp"

namespace numkit {
using namespace fusion_detail;
namespace {
// ---- transcendental-affine:  f(<inner>) ---------------------------------
// Always-real f (exp/expm1/sin/cos/tan/tanh/sinh/cosh/atan/asinh) fuse
// unconditionally; the complex-promoting f use single-pass tryFusedTransAffine
// / tryFusedTransShiftDiv so there is zero scalar pre-scan overhead.

// Whether f promotes to complex anywhere — a fast skip so the common always-real
// transcendentals run without domain checks.
bool transDomainRestricted(keel::vmath::UnaryOp fn) {
    using TF = keel::vmath::UnaryOp;
    switch (fn) {
        case TF::Log: case TF::Log2: case TF::Log10:
        case TF::Log1p: case TF::Acosh:
        case TF::Asin: case TF::Acos: case TF::Atanh: return true;
        default: return false;
    }
}

bool execTransAffine(const Value *ops, keel::usize n, Value &out,
                     keel::Allocator *mr, InnerKind kind,
                     keel::vmath::UnaryOp fn) {
    keel::f64 scale = 0.0, offset = 0.0;
    const Value *x = nullptr;
    if (bindInner(ops, n, kind, scale, offset, x)) {
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        if (transDomainRestricted(fn)) {
            if (!keel::vmath::try_unary_affine(fn, x->doubleData(), scale, offset,
                                               out.doubleDataMut(), x->numel())) {
                out = Value();
                return false;  // outside real domain -> reference engine complex; per-op handles it
            }
        } else {
            keel::vmath::unary_affine(fn, x->doubleData(), scale, offset,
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
                if (!keel::vmath::try_unary_affine(fn, sx->singleData(), fscale, foffset,
                                                   out.singleDataMut(), sx->numel())) {
                    out = Value();
                    return false;
                }
            } else {
                keel::vmath::unary_affine(fn, sx->singleData(), fscale, foffset,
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
            keel::vmath::fused_trans_affine_cx(cx->complexData(), cscale, coffset, affine, fn,
                                               out.complexDataMut(), cx->numel());
            return true;
        }
    }
    // Complex coefficient + real array for exp(cscale * x + coffset): Euler sincos!
    if (fn == keel::vmath::UnaryOp::Exp) {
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
                  keel::Allocator *mr, keel::vmath::UnaryOp fn) {
    keel::f64 sub = 0.0, div = 0.0;
    const Value *x = nullptr;
    if (bindDivInner(ops, n, sub, div, x)) {
        allocOrStealFused(out, *x, ValueType::DOUBLE, mr);
        if (transDomainRestricted(fn)) {
            if (!keel::vmath::try_unary_shift_div(fn, x->doubleData(), sub, div,
                                                  out.doubleDataMut(), x->numel())) {
                out = Value();
                return false;
            }
        } else {
            keel::vmath::unary_shift_div(fn, x->doubleData(), sub, div, out.doubleDataMut(),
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
                if (!keel::vmath::try_unary_shift_div(fn, sx->singleData(), fsub, fdiv,
                                                      out.singleDataMut(), sx->numel())) {
                    out = Value();
                    return false;
                }
            } else {
                keel::vmath::unary_shift_div(fn, sx->singleData(), fsub, fdiv,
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
            keel::vmath::fused_trans_shift_div_cx(cx->complexData(), csub, cdiv, fn,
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
        keel::vmath::fused_abs_sq_cx(x.complexData(), out.doubleDataMut(), x.numel());
        return true;
    }
    if (x.type() == ValueType::DOUBLE && x.numel() >= 16) {
        allocOrStealFused(out, x, ValueType::DOUBLE, mr);
        keel::vmath::fused_abs_sq_real(x.doubleData(), out.doubleDataMut(), x.numel());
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
                keel::vmath::fused_real_dot_conj_dim1(x.complexData(), x.complexData(), &s, R, 1u);
                out = Value::scalar(s, mr);
            } else {
                out = Value::matrixUninit(1u, C, ValueType::DOUBLE, mr);
                keel::vmath::fused_real_dot_conj_dim1(x.complexData(), x.complexData(), out.doubleDataMut(), R, C);
            }
            return true;
        }
        if (R == 1u) {
            keel::f64 s = 0.0;
            keel::vmath::fused_real_dot_conj_dim2(x.complexData(), x.complexData(), &s, 1u, C);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
            keel::vmath::fused_real_dot_conj_dim2(x.complexData(), x.complexData(), out.doubleDataMut(), R, C);
        }
        return true;
    }

    // Real DOUBLE X: abs(x).^2 == x.*x
    if (dim == 1) {
        if (C == 1u) {
            keel::f64 s = 0.0;
            keel::vmath::fused_mul_sum_dim1(x.doubleData(), x.doubleData(), &s, R, 1u);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(1u, C, ValueType::DOUBLE, mr);
            keel::vmath::fused_mul_sum_dim1(x.doubleData(), x.doubleData(), out.doubleDataMut(), R, C);
        }
        return true;
    }
    if (R == 1u) {
        keel::f64 s = 0.0;
        keel::vmath::fused_mul_sum_dim2(x.doubleData(), x.doubleData(), &s, 1u, C);
        out = Value::scalar(s, mr);
    } else {
        out = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
        keel::vmath::fused_mul_sum_dim2(x.doubleData(), x.doubleData(), out.doubleDataMut(), R, C);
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
            keel::vmath::fused_trans_affine_cx(arr.complexData(), csc, keel::c64(0.0, 0.0), /*affine=*/true,
                                               keel::vmath::UnaryOp::Exp, out.complexDataMut(), arr.numel());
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
            keel::vmath::fused_abs_sq_cx(pu, out.doubleDataMut(), len);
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
                keel::vmath::fused_real_dot_conj_dim1(a.complexData(), b.complexData(), &s, R, 1);
                out = Value::scalar(s, mr);
            } else {
                out = Value::matrixUninit(1, C, ValueType::DOUBLE, mr);
                keel::vmath::fused_real_dot_conj_dim1(a.complexData(), b.complexData(), out.doubleDataMut(), R, C);
            }
            return true;
        }
        if (R == 1) {
            keel::f64 s = 0.0;
            keel::vmath::fused_real_dot_conj_dim2(a.complexData(), b.complexData(), &s, 1, C);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(R, 1, ValueType::DOUBLE, mr);
            keel::vmath::fused_real_dot_conj_dim2(a.complexData(), b.complexData(), out.doubleDataMut(), R, C);
        }
        return true;
    }

    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE && dim == 1) {
        if (C == 1) {
            keel::f64 s = 0.0;
            keel::vmath::fused_real_dot_dim1(a.doubleData(), b.doubleData(), &s, R, 1);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(1, C, ValueType::DOUBLE, mr);
            keel::vmath::fused_real_dot_dim1(a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
        }
        return true;
    }
    return false;
}


} // namespace

void registerFusionRulesStage2(Engine &engine) {
    // transcendental-affine f(<inner>), f ∈ {exp, expm1} (always-real).
    using TF = keel::vmath::UnaryOp;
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
                if (a0.isText()) return false;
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
            out = numkit::createForDimsUninit(targetD, ValueType::COMPLEX, mr);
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
                    out = numkit::createForDimsUninit(*shape, ValueType::DOUBLE, mr);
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
                out = numkit::createForDimsUninit(*shape, ValueType::COMPLEX, mr);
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

}
} // namespace numkit
