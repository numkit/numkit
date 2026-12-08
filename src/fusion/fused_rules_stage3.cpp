#include "fused_rules_shared.hpp"

namespace numkit {
using namespace fusion_detail;
namespace {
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
                    keel::linalg::blas::gemm<T>(keel::linalg::MatrixTranspose::NoTrans,
                                                keel::linalg::MatrixTranspose::NoTrans,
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
                keel::linalg::blas::gemm<T>(keel::linalg::MatrixTranspose::NoTrans,
                                            keel::linalg::MatrixTranspose::NoTrans,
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
            if (squareA) keel::vmath::fused_sq_mul_sum_dim1(a.doubleData(), b.doubleData(), &s, R, 1);
            else         keel::vmath::fused_mul_sum_dim1   (a.doubleData(), b.doubleData(), &s, R, 1);
            out = Value::scalar(s, mr);
        } else {
            out = Value::matrixUninit(1, C, ValueType::DOUBLE, mr);
            if (squareA) keel::vmath::fused_sq_mul_sum_dim1(a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
            else         keel::vmath::fused_mul_sum_dim1   (a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
        }
        return true;
    }

    if (R == 1) {
        keel::f64 s = 0.0;
        if (squareA) keel::vmath::fused_sq_mul_sum_dim2(a.doubleData(), b.doubleData(), &s, 1, C);
        else         keel::vmath::fused_mul_sum_dim2   (a.doubleData(), b.doubleData(), &s, 1, C);
        out = Value::scalar(s, mr);
    } else {
        out = Value::matrixUninit(R, 1, ValueType::DOUBLE, mr);
        if (squareA) keel::vmath::fused_sq_mul_sum_dim2(a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
        else         keel::vmath::fused_mul_sum_dim2   (a.doubleData(), b.doubleData(), out.doubleDataMut(), R, C);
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
    keel::vmath::fused_ratio_shift_clamp_scale(x.doubleData(), y.doubleData(),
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
    keel::vmath::fused_blend_2d(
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
        out = numkit::createLikeUninit(A, ValueType::UINT8, mr);
        keel::vmath::fused_rev_shift_scale_to_u8(A.doubleData(), B.toScalar(), -s.toScalar(),
                                                 out.uint8DataMut(), A.numel());
        return true;
    }
    if (isRealDoubleScalar(A) && isFusibleArray(B)) {
        out = numkit::createLikeUninit(B, ValueType::UINT8, mr);
        keel::vmath::fused_rev_shift_scale_to_u8(B.doubleData(), A.toScalar(), s.toScalar(),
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
    out = numkit::createLikeUninit(*x, ValueType::UINT8, mr);
    keel::vmath::fused_affine_to_u8(x->doubleData(), scale, offset, out.uint8DataMut(), x->numel());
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
    out = numkit::createLikeUninit(*xPtr, ValueType::UINT16, mr);
    keel::vmath::fused_clamp_floor_to_u16(xPtr->doubleData(), loPtr->toScalar(), hiPtr->toScalar(),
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
        out = numkit::createLikeUninit(l, ValueType::UINT16, mr);
        keel::vmath::fused_affine_floor_to_u16(l.doubleData(), 1.0, rSign * r.toScalar(),
                                               out.uint16DataMut(), l.numel());
        return true;
    }
    if (isRealDoubleScalar(l) && isFusibleArray(r)) {
        out = numkit::createLikeUninit(r, ValueType::UINT16, mr);
        keel::vmath::fused_affine_floor_to_u16(r.doubleData(), rSign, l.toScalar(),
                                               out.uint16DataMut(), r.numel());
        return true;
    }
    return false;
}

// Wrap a rule's execute so an all-real complex fused result narrows to real,
// matching the per-op path (elementwiseComplex / unaryComplex narrow). Keeps
// fused==unfused parity AND MATLAB-correctness; no-op for real (DOUBLE) results.
// bugs/math/complex-zero-imag-narrowing.md.

} // namespace

void registerFusionRulesStage3(Engine &engine) {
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


void registerFusionRules(Engine &engine) {
    registerFusionRulesStage1(engine);
    registerFusionRulesStage2(engine);
    registerFusionRulesStage3(engine);
}

} // namespace numkit
