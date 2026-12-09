// toolboxes/builtin/src/lang/arrays/manip.cpp
//
// Phase-5 array manipulation kernels. All input/output is column-major
// double; 3D layout stored as page-stride R*C. Most ops are pure data
// movement (memcpy where possible) — no SIMD opportunity beyond what
// the compiler auto-vectorises in the inner copy loops.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/linalg.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/builtin/ops.hpp>
#include <numkit/builtin/datafun.hpp>
#include <numkit/builtin/elfun.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/error.hpp>

#include <keel/math.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/vmath.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/value_factory.hpp>

#include "manip_internal.hpp"

namespace numkit::builtin {

namespace {

Value rot90CellStr(const Value &x, keel::i32 kMod, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("rot90: cell/string arrays support up to 2-D",
                    0, 0, "rot90", "", "numkit:rot90:cellRank");
    const keel::usize R = d.rows(), C = d.cols();
    const ValueType t = x.type();
    if (kMod == 0 || kMod == 2) {
        Value r = detail::makeCellOrString(t, R, C, mr);
        if (x.numel() == 0) return r;
        for (keel::usize c = 0; c < C; ++c)
            for (keel::usize rr = 0; rr < R; ++rr) {
                const keel::usize outIdx = c * R + rr;
                const keel::usize srcIdx = (kMod == 0)
                    ? (c * R + rr)
                    : ((C - 1 - c) * R + (R - 1 - rr));
                detail::copyCellElem(r, outIdx, x, srcIdx);
            }
        return r;
    }
    Value r = detail::makeCellOrString(t, C, R, mr);
    if (x.numel() == 0) return r;
    for (keel::usize c = 0; c < C; ++c)
        for (keel::usize rr = 0; rr < R; ++rr) {
            const keel::usize srcIdx = c * R + rr;
            const keel::usize outIdx = (kMod == 1)
                ? ((C - 1 - c) + rr * C)
                : (c + (R - 1 - rr) * C);
            detail::copyCellElem(r, outIdx, x, srcIdx);
        }
    return r;
}

} // namespace

// ────────────────────────────────────────────────────────────────────
// repmat
// ────────────────────────────────────────────────────────────────────
//
// Tile the input matrix m × n times (and optionally p times along
// pages for the 3D form). Output dims: (R*m) × (C*n) × (P*p).
Value repmat(const Value &x, keel::usize m, keel::usize n, keel::usize p, keel::Allocator *mr)
{
    // STRING / CELL / non-DOUBLE types delegate to the ND path which
    // handles them. The fast 2-D DOUBLE memcpy loop below assumes
    // contiguous double storage. See BUGS.md #6.
    const ValueType t = x.type();
    if (t != ValueType::DOUBLE) {
        const keel::usize tiles[3] = { m, n, p };
        const keel::usize nd = (p > 1 || x.dims().is3D()) ? 3 : 2;
        return repmatND(x, keel::ArrayRef<keel::usize>(tiles, nd), mr);
    }
    const auto &dd = x.dims();
    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    const keel::usize outR = R * m, outC = C * n, outP = P * p;
    const bool out3D = (outP > 1) || dd.is3D();

    auto r = out3D ? Value::matrix3d(outR, outC, outP, ValueType::DOUBLE, mr)
                   : Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (R == 0 || C == 0 || P == 0 || m == 0 || n == 0 || p == 0)
        return r;

    keel::linalg::repmat_3d_f64(
        x.doubleData(), R, C, P, m, n, p, r.doubleDataMut());
    return r;
}

// ND repmat — tile vector of arbitrary length. Outer-coord walk maps
// each output column-of-axis-0 back to its source column via per-axis
// modulo, then memcpys axis-0-bytes tilesPadded[0] times to fill the
// output column. Type-preserving via byte-copy (elementSize-based).
Value repmatND(const Value &x, keel::ArrayRef<keel::usize> tiles, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (t == ValueType::FUNC_HANDLE)
        throw Error(keel::format("repmat: ND repmat does not support type '{}'", mtypeName(t)),
                     0, 0, "repmat", "", "numkit:repmat:typeND");

    const auto &inDims = x.dims();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    const keel::i32 ntiles = keel::as<keel::i32>(tiles.size());
    keel::i32 outNdim = keel::max(inDims.ndim(), ntiles);
    if (outNdim > kMaxNd)
        throw Error("repmat: rank exceeds 32",
                     0, 0, "repmat", "", "numkit:repmat:tooManyDims");
    if (outNdim < 1) outNdim = 1;

    // OBJECT arrays store per-element state — build the tile→source index
    // map (per-axis modulo, same as the CELL path) and gather.
    if (x.isObject()) {
        keel::usize inDP[kMaxNd], tilesP[kMaxNd], outD[kMaxNd];
        for (keel::i32 i = 0; i < outNdim; ++i) {
            inDP[i] = (i < inDims.ndim()) ? inDims.dim(i) : 1;
            tilesP[i] = (i < ntiles) ? tiles[i] : 1;
            outD[i] = inDP[i] * tilesP[i];
        }
        Dims outDims(outD, outNdim);
        const keel::usize total = outDims.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> srcMap(total, keel::as<keel::usize>(0), scratch.allocator());
        if (x.numel() > 0 && total > 0) {
            keel::usize outStrides[kMaxNd], srcStrides[kMaxNd];
            computeStridesColMajor(outDims, outStrides);
            computeStridesColMajor(inDims, srcStrides);
            for (keel::i32 i = inDims.ndim(); i < outNdim; ++i) srcStrides[i] = 0;
            for (keel::usize outIdx = 0; outIdx < total; ++outIdx) {
                keel::usize rem = outIdx, srcIdx = 0;
                for (keel::i32 d = outNdim - 1; d >= 0; --d) {
                    const keel::usize coord = rem / outStrides[d];
                    rem -= coord * outStrides[d];
                    if (d < inDims.ndim())
                        srcIdx += (coord % inDP[d]) * srcStrides[d];
                }
                srcMap[outIdx] = srcIdx;
            }
        }
        return x.objectGather(srcMap.data(), outDims, mr);
    }

    // STRING / CELL / STRUCT store contents as non-POD containers, not a
    // contiguous byte buffer — the memcpy paths below would dereference
    // a null rawData(). Walk by element and copy Values directly.
    // See BUGS.md #6 and #7-related cell-array handling.
    if (t == ValueType::STRING || t == ValueType::CELL || t == ValueType::STRUCT) {
        keel::usize inDP[kMaxNd];
        keel::usize tilesP[kMaxNd];
        keel::usize outD[kMaxNd];
        for (keel::i32 i = 0; i < outNdim; ++i) {
            inDP[i]   = (i < inDims.ndim()) ? inDims.dim(i) : 1;
            tilesP[i] = (i < ntiles)        ? tiles[i]      : 1;
            outD[i]   = inDP[i] * tilesP[i];
        }
        keel::i32 effNdim = outNdim;
        while (effNdim > 2 && outD[effNdim - 1] == 1) --effNdim;
        // Build output of the same value-type (STRING, CELL, or STRUCT) with
        // the new shape.
        Value r;
        if (t == ValueType::STRING) {
            if (effNdim <= 2)
                r = Value::stringArray(outD[0], effNdim >= 2 ? outD[1] : 1, mr);
            else if (effNdim == 3)
                r = Value::stringArray3D(outD[0], outD[1], outD[2], mr);
            else
                throw Error("repmat: ND > 3 not supported for string",
                             0, 0, "repmat", "", "numkit:repmat:tooManyDimsStr");
        } else if (t == ValueType::CELL) {
            if (effNdim <= 2)
                r = Value::cell(outD[0], effNdim >= 2 ? outD[1] : 1, mr);
            else
                throw Error("repmat: ND > 2 not supported for cell",
                             0, 0, "repmat", "", "numkit:repmat:tooManyDimsCell");
        } else { // STRUCT
            if (effNdim <= 2) {
                r = Value::structArray(outD[0], effNdim >= 2 ? outD[1] : 1, mr);
            } else {
                r = Value::structArray(0, 0, mr);
                keel::usize maxCoords[kMaxNd];
                bool anyZero = false;
                for (keel::i32 i = 0; i < effNdim; ++i) {
                    if (outD[i] == 0) { anyZero = true; break; }
                    maxCoords[i] = outD[i] - 1;
                }
                if (!anyZero)
                    r.growStructArrayND(maxCoords, effNdim, mr);
            }
        }
        if (x.numel() == 0 || r.numel() == 0) return r;

        keel::usize outStrides[kMaxNd];
        computeStridesColMajor(r.dims(), outStrides);
        keel::usize srcStrides[kMaxNd];
        computeStridesColMajor(inDims, srcStrides);
        for (keel::i32 i = inDims.ndim(); i < outNdim; ++i) srcStrides[i] = 0;

        const keel::Array<keel::String> structFieldsOrder =
            (t == ValueType::STRUCT) ? x.fieldNamesInOrder() : keel::Array<keel::String>(mr);

        const keel::usize total = r.numel();
        for (keel::usize outIdx = 0; outIdx < total; ++outIdx) {
            // Recover output coord, map back to source coord by per-axis modulo.
            keel::usize rem = outIdx;
            keel::usize srcIdx = 0;
            for (keel::i32 d = outNdim - 1; d >= 0; --d) {
                const keel::usize coord = rem / outStrides[d];
                rem -= coord * outStrides[d];
                if (d < inDims.ndim())
                    srcIdx += (coord % inDP[d]) * srcStrides[d];
            }
            if (t == ValueType::STRING) {
                r.stringElemSet(outIdx, x.stringElem(srcIdx));
            } else if (t == ValueType::CELL) {
                r.cellAt(outIdx) = x.cellAt(srcIdx);
            } else {
                const auto &srcFields = x.isStructArray() ? x.structArrayElem(srcIdx) : x.structFields();
                for (const auto &fname : structFieldsOrder) {
                    const Value *val = srcFields.get(fname);
                    if (val)
                        r.setField(outIdx, fname, *val);
                }
            }
        }
        return r;
    }

    keel::usize inDimPadded[kMaxNd];
    keel::usize tilesPadded[kMaxNd];
    keel::usize outDim[kMaxNd];
    for (keel::i32 i = 0; i < outNdim; ++i) {
        inDimPadded[i] = (i < inDims.ndim()) ? inDims.dim(i) : 1;
        tilesPadded[i] = (i < ntiles) ? tiles[i] : 1;
        outDim[i] = inDimPadded[i] * tilesPadded[i];
    }

    auto r = Value::matrixND(outDim, outNdim, t, mr);
    if (r.numel() == 0 || x.numel() == 0) return r;

    const keel::usize es = elementSize(t);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());

    // 1D special case: input is a row/col, output is `tilesPadded[0]` copies.
    if (outNdim == 1) {
        for (keel::usize k = 0; k < tilesPadded[0]; ++k)
            keel::mem_copy(dst + k * inDimPadded[0] * es, src,
                        inDimPadded[0] * es);
        return r;
    }

    keel::usize outStrides[kMaxNd];
    computeStridesColMajor(r.dims(), outStrides);
    keel::usize srcStrides[kMaxNd];
    computeStridesColMajor(inDims, srcStrides);
    for (keel::i32 i = inDims.ndim(); i < outNdim; ++i) srcStrides[i] = 0;

    keel::usize outerDimsArr[kMaxNd];
    for (keel::i32 i = 1; i < outNdim; ++i) outerDimsArr[i - 1] = outDim[i];
    Dims outerIter(outerDimsArr, outNdim - 1);

    keel::usize outerCoords[kMaxNd] = {0};
    do {
        keel::usize srcOff = 0;
        keel::usize dstOff = 0;
        for (keel::i32 i = 1; i < outNdim; ++i) {
            const keel::usize oc = outerCoords[i - 1];
            const keel::usize inDimI = inDimPadded[i];
            srcOff += (oc % inDimI) * srcStrides[i];
            dstOff += oc * outStrides[i];
        }
        for (keel::usize k = 0; k < tilesPadded[0]; ++k)
            keel::mem_copy(dst + (dstOff + k * inDimPadded[0]) * es,
                        src + srcOff * es,
                        inDimPadded[0] * es);
    } while (incrementCoords(outerCoords, outerIter));

    return r;
}

Value repmat(const Value &x, const Value &reps, keel::ArrayRef<Value> extraReps, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> tiles(scratch.allocator());
    auto tileOf = [](keel::f64 d, keel::i32 argPos) {
        argcheck::expectedNonNegative(
            argcheck::expectedInteger(d, argPos, "tile", "repmat"), argPos, "tile", "repmat");
        return keel::as<keel::usize>(d);
    };

    if (extraReps.empty()) {
        const keel::usize k = reps.numel();
        if (k == 0u)
            throw Error("repmat: tile vector must not be empty",
                        0, 0, "repmat", "", "numkit:repmat:badTileVec");
        if (k == 1u) {
            const keel::usize s = tileOf(reps.toScalar(), 2);
            tiles.assign({s, s});
        } else {
            argcheck::arrayDimReal(reps, "repmat");
            const keel::ArrayRef<keel::f64> rv = reps.viewDouble(scratch);
            tiles.reserve(k);
            for (keel::usize i = 0u; i < k; ++i)
                tiles.push_back(tileOf(rv[i], 2));
        }
    } else {
        tiles.reserve(1u + extraReps.size());
        tiles.push_back(tileOf(argcheck::expectedReal(reps, 2, "tile", "repmat"), 2));
        for (keel::usize i = 0u; i < extraReps.size(); ++i) {
            const keel::i32 pos = keel::as<keel::i32>(i + 3u);
            tiles.push_back(tileOf(argcheck::expectedReal(extraReps[i], pos, "tile", "repmat"), pos));
        }
    }

    const auto &inDims = x.dims();
    const keel::i32 outNdim = keel::max(inDims.ndim(), keel::as<keel::i32>(tiles.size()));
    if (outNdim <= 3 && tiles.size() <= 3u && x.type() == ValueType::DOUBLE) {
        const keel::usize m = tiles[0];
        const keel::usize n = (tiles.size() >= 2u) ? tiles[1] : 1u;
        const keel::usize p = (tiles.size() >= 3u) ? tiles[2] : 1u;
        return numkit::narrowComplex(repmat(x, m, n, p, mr), mr);
    }
    return numkit::narrowComplex(
        repmatND(x, keel::ArrayRef<keel::usize>(tiles.data(), tiles.size()), mr), mr);
}

// ────────────────────────────────────────────────────────────────────
// fliplr / flipud
// ────────────────────────────────────────────────────────────────────


Value fliplr(const Value &x, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (detail::isCellOrString(x.type())) return detail::flipCellStr(x, 1, "fliplr", mr);
    if (x.isObject()) return detail::flipNDAlongAxis(x, 1, "fliplr", mr); // flip dim 2
    if (dd.ndim() >= 4) return detail::flipNDAlongAxis(x, 1, "fliplr", mr);

    const ValueType t = x.type();
    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    auto r = dd.is3D() ? Value::matrix3dUninit(R, C, P, t, mr)
                       : Value::matrixUninit(R, C, t, mr);
    if (x.numel() == 0) return r;

    keel::linalg::flip_bytes_bno(x.rawData(), r.rawDataMut(), R, C, P, elementSize(t));
    return numkit::narrowComplex(r, mr);
}

Value flipud(const Value &x, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (detail::isCellOrString(x.type())) return detail::flipCellStr(x, 0, "flipud", mr);
    if (x.isObject()) return detail::flipNDAlongAxis(x, 0, "flipud", mr); // flip dim 1
    if (dd.ndim() >= 4) return detail::flipNDAlongAxis(x, 0, "flipud", mr);

    const ValueType t = x.type();
    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    auto r = dd.is3D() ? Value::matrix3dUninit(R, C, P, t, mr)
                       : Value::matrixUninit(R, C, t, mr);
    if (x.numel() == 0) return r;

    keel::linalg::flip_bytes_bno(x.rawData(), r.rawDataMut(), 1u, R, C * P, elementSize(t));
    return numkit::narrowComplex(r, mr);
}

// ────────────────────────────────────────────────────────────────────
// rot90
// ────────────────────────────────────────────────────────────────────
//
// rot90(A) rotates 90° counter-clockwise. For 2D matrix R×C, output
// is C×R with element (rNew, cNew) = A(cNew, C-1-rNew). The k-arg
// generalisation: k mod 4 selects 0/90/180/270° rotation. Negative k
// is clockwise.

Value rot90(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    keel::i32 kMod = k % 4;
    if (kMod < 0) kMod += 4;

    if (detail::isCellOrString(x.type())) return rot90CellStr(x, kMod, mr);

    const auto &dd = x.dims();
    const keel::i32 nd = dd.ndim();
    const keel::usize R = dd.rows(), C = dd.cols();

    // OBJECT (2-D): rotate via the same index map as rot90CellStr (each
    // assignment is result[outIdx] = src[srcIdx]) → objectGather.
    if (x.isObject() && nd < 4) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> map(R * C, scratch.allocator());
        Dims outD = (kMod == 1 || kMod == 3) ? Dims(C, R) : Dims(R, C);
        for (keel::usize c = 0; c < C; ++c)
            for (keel::usize rr = 0; rr < R; ++rr) {
                if (kMod == 0)
                    map[c * R + rr] = c * R + rr;
                else if (kMod == 2)
                    map[c * R + rr] = (C - 1 - c) * R + (R - 1 - rr);
                else if (kMod == 1)
                    map[(C - 1 - c) + rr * C] = c * R + rr;
                else
                    map[c + (R - 1 - rr) * C] = c * R + rr;
            }
        return x.objectGather(map.data(), outD, mr);
    }

    // ND fallback (rank ≥ 4): rotate every (R×C) slice indexed by axes
    // 2..N-1. Output rank matches input; axes 0 and 1 swap for kMod 1/3.
    // Type-agnostic via byte-copy.
    if (nd >= 4) {
        const ValueType t = x.type();
        if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
            || t == ValueType::FUNC_HANDLE)
            throw Error(keel::format("rot90: ND fallback does not support type '{}'", mtypeName(t)),
                         0, 0, "rot90", "", "numkit:rot90:typeND");
        constexpr keel::i32 kMaxNd = Dims::kMaxRank;
        if (nd > kMaxNd)
            throw Error("rot90: rank exceeds 32",
                         0, 0, "rot90", "", "numkit:rot90:tooManyDims");
        keel::usize outDims[kMaxNd];
        outDims[0] = (kMod == 1 || kMod == 3) ? C : R;
        outDims[1] = (kMod == 1 || kMod == 3) ? R : C;
        for (keel::i32 i = 2; i < nd; ++i) outDims[i] = dd.dim(i);
        auto r = Value::matrixND(outDims, nd, t, mr);
        if (x.numel() == 0) return r;
        const keel::usize es = elementSize(t);
        const char *src = static_cast<const char *>(x.rawData());
        char *dst = static_cast<char *>(r.rawDataMut());
        const keel::usize pageElems = R * C;
        if (kMod == 0) {
            keel::mem_copy(dst, src, x.numel() * es);
        } else {
            forEachOuterPage(dd, [&](keel::usize pp, const keel::usize *) {
                keel::linalg::rot90_bytes_2d(
                    src + pp * pageElems * es,
                    dst + pp * pageElems * es, R, C, kMod, es);
            });
        }
        return r;
    }

    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    const bool is3D = dd.is3D();
    const ValueType t = x.type();
    const keel::usize es = elementSize(t);
    const bool swapDims = (kMod == 1 || kMod == 3);
    const keel::usize outR = swapDims ? C : R;
    const keel::usize outC = swapDims ? R : C;
    auto r = is3D ? Value::matrix3d(outR, outC, P, t, mr)
                  : Value::matrix(outR, outC, t, mr);
    if (x.numel() == 0) return r;

    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());
    for (keel::usize pp = 0; pp < P; ++pp) {
        keel::linalg::rot90_bytes_2d(
            src + pp * R * C * es,
            dst + pp * R * C * es,
            R, C, kMod, es);
    }
    return r;
}

Value rot90(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::i32 kVal = (!k.isUnset() && !k.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(k, 2, "k", "rot90"), 2, "k", "rot90")
        : 1;
    return numkit::narrowComplex(rot90(x, kVal, mr), mr);
}

} // namespace numkit::builtin
