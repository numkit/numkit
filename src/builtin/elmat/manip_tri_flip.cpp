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
#include <numkit/sys/reductions.hpp>

#include "manip_internal.hpp"

namespace numkit::builtin {

namespace detail {

Value flipCellStr(const Value &x, keel::i32 axis, const char *fn, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error(keel::format("{}: cell/string arrays support up to 2-D", fn),
                    0, 0, fn, "", keel::format("numkit:{}:cellRank", fn));
    const keel::usize R = d.rows(), C = d.cols();
    Value r = makeCellOrString(x.type(), R, C, mr);
    if (x.numel() == 0) return r;
    const keel::usize flipDim = (axis == 0) ? R : (axis == 1) ? C : 1;
    if (axis > 1 || flipDim <= 1) {
        for (keel::usize i = 0; i < x.numel(); ++i) copyCellElem(r, i, x, i);
        return r;
    }
    for (keel::usize c = 0; c < C; ++c)
        for (keel::usize rr = 0; rr < R; ++rr) {
            const keel::usize outIdx = c * R + rr;
            const keel::usize srcIdx = (axis == 0) ? (c * R + (R - 1 - rr))
                                                   : ((C - 1 - c) * R + rr);
            copyCellElem(r, outIdx, x, srcIdx);
        }
    return r;
}

Value flipNDAlongAxis(const Value &x, keel::i32 axis, const char *fn, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (isCellOrString(t)) return flipCellStr(x, axis, fn, mr);
    if (x.isObject()) {
        const auto &d = x.dims();
        const keel::i32 nd = d.ndim();
        const keel::usize flipDim = (axis < nd) ? d.dim(axis) : 1;
        const keel::usize total = d.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> map(total, scratch.allocator());
        if (flipDim <= 1) {
            for (keel::usize i = 0; i < total; ++i) map[i] = i;
        } else {
            keel::usize B = 1;
            for (keel::i32 i = 0; i < axis; ++i) B *= d.dim(i);
            keel::usize O = 1;
            for (keel::i32 i = axis + 1; i < nd; ++i) O *= d.dim(i);
            for (keel::usize o = 0; o < O; ++o) {
                const keel::usize outerBase = o * flipDim * B;
                for (keel::usize i = 0; i < flipDim; ++i)
                    for (keel::usize b = 0; b < B; ++b)
                        map[outerBase + i * B + b] = outerBase + (flipDim - 1 - i) * B + b;
            }
        }
        return x.objectGather(map.data(), d, mr);
    }
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE)
        throw Error(keel::format("{}: ND fallback does not support type '{}'", fn, mtypeName(t)),
                    0, 0, fn, "", keel::format("numkit:{}:typeND", fn));
    const auto &d = x.dims();
    const keel::i32 nd = d.ndim();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (nd > kMaxNd)
        throw Error(keel::format("{}: rank exceeds 32", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));

    keel::usize outDimArr[kMaxNd];
    for (keel::i32 i = 0; i < nd; ++i) outDimArr[i] = d.dim(i);
    auto r = Value::matrixNDUninit(outDimArr, nd, t, mr);
    if (x.numel() == 0) return r;

    const keel::usize flipDim = (axis < nd) ? d.dim(axis) : 1;
    keel::usize B = 1;
    for (keel::i32 i = 0; i < axis; ++i) B *= d.dim(i);
    keel::usize O = 1;
    for (keel::i32 i = axis + 1; i < nd; ++i) O *= d.dim(i);

    keel::linalg::flip_bytes_bno(
        x.rawData(), r.rawDataMut(), B, flipDim, O, elementSize(t));
    return r;
}

} // namespace detail

namespace {

inline void trilPageBytes(const char *src, char *dst, keel::usize R, keel::usize C,
                          keel::i32 k, keel::usize es)
{
    keel::linalg::tril_bytes_2d(src, dst, R, C, keel::as<keel::i64>(k), es);
}

inline void triuPageBytes(const char *src, char *dst, keel::usize R, keel::usize C,
                          keel::i32 k, keel::usize es)
{
    keel::linalg::triu_bytes_2d(src, dst, R, C, keel::as<keel::i64>(k), es);
}

template <typename PageBytesFn>
Value trilTriuND(const Value &x, keel::i32 k, PageBytesFn pageFn, const char *fn, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    const keel::i32 nd = dd.ndim();
    if (nd > kMaxNd)
        throw Error(keel::format("{}: rank exceeds 32", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
        || t == ValueType::FUNC_HANDLE)
        throw Error(keel::format("{}: ND fallback does not support type '{}'", fn, mtypeName(t)),
                    0, 0, fn, "", keel::format("numkit:{}:typeND", fn));

    const keel::usize R = dd.rows(), C = dd.cols();
    keel::usize outDimArr[kMaxNd];
    for (keel::i32 i = 0; i < nd; ++i) outDimArr[i] = dd.dim(i);
    auto r = Value::matrixND(outDimArr, nd, t, mr);
    if (x.numel() == 0) return r;

    const keel::usize es = elementSize(t);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());
    const keel::usize pageBytes = R * C * es;
    forEachOuterPage(dd, [&](keel::usize pp, const keel::usize *) {
        pageFn(src + pp * pageBytes, dst + pp * pageBytes, R, C, k, es);
    });
    return r;
}

keel::Array<keel::usize> repelemMap(const Value &counts, keel::usize dimLen, const keel::ArenaTemp &arena)
{
    keel::Array<keel::usize> map(arena.allocator());
    auto checkCount = [](keel::f64 c) -> keel::usize {
        if (!(c >= 0.0) || keel::floor(c) != c)
            throw Error("repelem: replication counts must be nonnegative integers",
                        0, 0, "repelem", "", "numkit:repelem:badCount");
        return keel::as<keel::usize>(c);
    };
    if (counts.isScalar()) {
        const keel::usize rep = checkCount(counts.toScalar());
        map.reserve(dimLen * rep);
        for (keel::usize i = 0; i < dimLen; ++i)
            for (keel::usize k = 0; k < rep; ++k) map.push_back(i);
        return map;
    }
    if (counts.type() != ValueType::DOUBLE)
        throw Error("repelem: count vector must be DOUBLE",
                    0, 0, "repelem", "", "numkit:repelem:type");
    if (counts.numel() != dimLen)
        throw Error("repelem: count vector length must equal the dimension size",
                    0, 0, "repelem", "", "numkit:repelem:countLen");
    const keel::f64 *cd = counts.doubleData();
    for (keel::usize i = 0; i < dimLen; ++i) {
        const keel::usize rep = checkCount(cd[i]);
        for (keel::usize k = 0; k < rep; ++k) map.push_back(i);
    }
    return map;
}

} // namespace


// ────────────────────────────────────────────────────────────────────
// tril / triu
// ────────────────────────────────────────────────────────────────────
//
// k is the diagonal offset:
//   k =  0  → main diagonal
//   k =  1  → first super-diagonal (above main)
//   k = -1  → first sub-diagonal (below main)
// tril keeps elements where col - row <= k. triu keeps col - row >= k.


// ND tril/triu: apply the 2D byte-level mask to every outer-axis slice.
// The first two axes form the matrix; axes 2..N-1 are "outer pages".
// All numeric types supported via byte-copy + memset(0) (zero bit pattern
// is the canonical zero for DOUBLE/SINGLE/integer/LOGICAL/COMPLEX).

Value tril(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (dd.ndim() >= 4)
        return trilTriuND(x, k, trilPageBytes, "tril", mr);

    // Type-preserving: keep the lower triangle, zero-fill the rest. The
    // zeroed bit pattern is the canonical zero for every supported type
    // (DOUBLE / SINGLE / int / LOGICAL / CHAR / COMPLEX). CELL / STRING /
    // STRUCT rejected, matching reference engine ("must be numeric, char, or logical").
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
        || t == ValueType::FUNC_HANDLE)
        throw Error("tril: inputs must be numeric, char, or logical",
                     0, 0, "tril", "", "numkit:tril:badType");

    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    auto r = dd.is3D() ? Value::matrix3d(R, C, P, t, mr)
                       : Value::matrix(R, C, t, mr);
    if (x.numel() == 0) return r;
    const keel::usize es = elementSize(t);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());
    for (keel::usize pp = 0; pp < P; ++pp)
        trilPageBytes(src + pp * R * C * es, dst + pp * R * C * es, R, C, k, es);
    return r;
}

Value triu(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (dd.ndim() >= 4)
        return trilTriuND(x, k, triuPageBytes, "triu", mr);

    // Type-preserving (see tril).
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
        || t == ValueType::FUNC_HANDLE)
        throw Error("triu: inputs must be numeric, char, or logical",
                     0, 0, "triu", "", "numkit:triu:badType");

    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    auto r = dd.is3D() ? Value::matrix3d(R, C, P, t, mr)
                       : Value::matrix(R, C, t, mr);
    if (x.numel() == 0) return r;
    const keel::usize es = elementSize(t);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());
    for (keel::usize pp = 0; pp < P; ++pp)
        triuPageBytes(src + pp * R * C * es, dst + pp * R * C * es, R, C, k, es);
    return r;
}

Value tril(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::i32 kVal = (!k.isUnset() && !k.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(k, 2, "k", "tril"), 2, "k", "tril")
        : 0;
    return numkit::narrowComplex(tril(x, kVal, mr), mr);
}

Value triu(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::i32 kVal = (!k.isUnset() && !k.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(k, 2, "k", "triu"), 2, "k", "triu")
        : 0;
    return numkit::narrowComplex(triu(x, kVal, mr), mr);
}

// ────────────────────────────────────────────────────────────────────
// flip — generalized N-D flip
// ────────────────────────────────────────────────────────────────────

Value flip(const Value &x, keel::i32 dim1Based, keel::Allocator *mr)
{
    return x.flip(dim1Based, mr);
}

Value flip(const Value &x, const Value &dim, keel::Allocator *mr)
{
    const keel::i32 d = (!dim.isUnset() && !dim.isEmpty())
        ? argcheck::dimArg(dim, "flip")
        : 0;
    return numkit::narrowComplex(flip(x, d, mr), mr);
}

// ────────────────────────────────────────────────────────────────────
// repelem — element-wise replication
// ────────────────────────────────────────────────────────────────────
//
// 1-D form: repelem(v, n) returns a vector where v(i) is repeated n
// times for each i. Output length = numel(v) * n. Result shape mirrors
// the input vector's row/column orientation (row → row, column →
// column, scalar → 1×n row).
//
// 2-D form: repelem(A, m, n) replaces each element a(i,j) with an
// m × n constant block of a(i,j) values. Output is (R*m) × (C*n).
//
// DOUBLE inputs only for now (covers ~all script use). Other types
// would need the typed-byte-copy treatment used by repmat / flip.

Value repelem(const Value &x, keel::usize n, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2 || (d.rows() != 1 && d.cols() != 1 && !x.isScalar()))
        throw Error("repelem: 1-arg form requires a vector input",
                     0, 0, "repelem", "", "numkit:repelem:notVector");
    if (x.type() != ValueType::DOUBLE)
        throw Error("repelem: only DOUBLE inputs are supported",
                     0, 0, "repelem", "", "numkit:repelem:type");

    const keel::usize inN = x.numel();
    const keel::usize outN = inN * n;
    // Preserve column-vector orientation; scalar → row vector of n.
    const bool isCol = (d.rows() > 1 && d.cols() == 1);
    auto r = isCol ? Value::matrix(outN, 1, ValueType::DOUBLE, mr)
                   : Value::matrix(1, outN, ValueType::DOUBLE, mr);
    if (outN == 0) return r;

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    for (keel::usize i = 0; i < inN; ++i) {
        const keel::f64 v = src[i];
        for (keel::usize k = 0; k < n; ++k)
            dst[i * n + k] = v;
    }
    return r;
}

Value repelem(const Value &x, keel::usize m, keel::usize n, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("repelem: 3-arg form is 2-D only",
                     0, 0, "repelem", "", "numkit:repelem:rank");
    if (x.type() != ValueType::DOUBLE)
        throw Error("repelem: only DOUBLE inputs are supported",
                     0, 0, "repelem", "", "numkit:repelem:type");

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize outR = R * m, outC = C * n;
    auto r = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (outR == 0 || outC == 0) return r;

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    // Column-major: walk output by (outRow, outCol) and pull from
    // src(outRow / m, outCol / n).
    for (keel::usize oc = 0; oc < outC; ++oc) {
        const keel::usize srcCol = oc / n;
        for (keel::usize orow = 0; orow < outR; ++orow) {
            const keel::usize srcRow = orow / m;
            dst[oc * outR + orow] = src[srcCol * R + srcRow];
        }
    }
    return r;
}


// repelem(v, counts): per-element counts (scalar or vector the length of v).
Value repelem(const Value &x, const Value &counts, keel::Allocator *mr)
{
    if (counts.isScalar())   // fast path / preserves scalar-form semantics
        return repelem(x, keel::as<keel::usize>(counts.toScalar()), mr);

    const auto &d = x.dims();
    if (d.ndim() > 2 || (d.rows() != 1 && d.cols() != 1 && !x.isScalar()))
        throw Error("repelem: vector-count form requires a vector input",
                     0, 0, "repelem", "", "numkit:repelem:notVector");
    if (x.type() != ValueType::DOUBLE)
        throw Error("repelem: only DOUBLE inputs are supported",
                     0, 0, "repelem", "", "numkit:repelem:type");

    keel::ArenaTemp arena = keel::get_scratch(mr);
    auto map = repelemMap(counts, x.numel(), arena);
    const keel::usize outN = map.size();
    const bool isCol = (d.rows() > 1 && d.cols() == 1);
    auto r = isCol ? Value::matrix(outN, 1, ValueType::DOUBLE, mr)
                   : Value::matrix(1, outN, ValueType::DOUBLE, mr);
    if (outN == 0) return r;

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    for (keel::usize k = 0; k < outN; ++k) dst[k] = src[map[k]];
    return r;
}

// repelem(A, r, c): per-row / per-column counts (each scalar or vector).
Value repelem(const Value &x, const Value &rCounts, const Value &cCounts,
              keel::Allocator *mr)
{
    if (cCounts.isUnset())
        return numkit::narrowComplex(repelem(x, rCounts, mr), mr);
    if (rCounts.isScalar() && cCounts.isScalar())   // fast path
        return numkit::narrowComplex(
            repelem(x, keel::as<keel::usize>(rCounts.toScalar()),
                       keel::as<keel::usize>(cCounts.toScalar()), mr), mr);

    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("repelem: 3-arg form is 2-D only",
                     0, 0, "repelem", "", "numkit:repelem:rank");
    if (x.type() != ValueType::DOUBLE)
        throw Error("repelem: only DOUBLE inputs are supported",
                     0, 0, "repelem", "", "numkit:repelem:type");

    const keel::usize R = d.rows(), C = d.cols();
    keel::ArenaTemp arena = keel::get_scratch(mr);
    auto rowMap = repelemMap(rCounts, R, arena);
    auto colMap = repelemMap(cCounts, C, arena);
    const keel::usize outR = rowMap.size(), outC = colMap.size();
    auto r = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (outR == 0 || outC == 0) return r;

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    for (keel::usize oc = 0; oc < outC; ++oc) {
        const keel::usize srcCol = colMap[oc];
        for (keel::usize orow = 0; orow < outR; ++orow)
            dst[oc * outR + orow] = src[srcCol * R + rowMap[orow]];
    }
    return r;
}


} // namespace numkit::builtin
