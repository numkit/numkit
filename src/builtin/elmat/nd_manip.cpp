// toolboxes/builtin/src/lang/arrays/nd_manip.cpp
//
// Phase 6: N-D array manipulation. nk's Value is capped at
// 3D so the perm vector must have length 2 or 3. The general
// approach: compute output dims from input dims via the permutation,
// then iterate over output indices and compute the corresponding
// input index. Pure scalar gather; no SIMD opportunity in the
// general case (input strides differ per axis after permutation).

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <numkit/builtin/elmat.hpp>

#include <numkit/builtin/elmat.hpp>  // reshape, horzcat, vertcat
#include <numkit/value/value.hpp>
#include <numkit/value/shape_ops.hpp>      // computeStridesColMajor, incrementCoords
#include <numkit/value/error.hpp>

#include <keel/complex.h>
#include <keel/linalg.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/math.h>
#include <keel/vmath.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/sys/parallel_for.hpp>


namespace numkit::builtin {

namespace {

#if defined(__EMSCRIPTEN__)
constexpr keel::usize kPermuteParallelBytes = 4u * 1024u * 1024u;
#else
constexpr keel::usize kPermuteParallelBytes = 256u * 1024u;
#endif

} // namespace

// ────────────────────────────────────────────────────────────────────
// permute / ipermute
// ────────────────────────────────────────────────────────────────────
//
// Semantics (reference engine):
//   B(i_1, i_2, ..., i_N) = A(i_{p_1}, i_{p_2}, ..., i_{p_N})
// i.e. output axis k corresponds to input axis perm[k]. So the size
// of output along axis k equals the size of input along perm[k].
Value permute(const Value &x, keel::ArrayRef<keel::i32> perm, keel::Allocator *mr)
{
    return x.permute(perm, mr);
}

Value ipermute(const Value &x, keel::ArrayRef<keel::i32> perm, keel::Allocator *mr)
{
    return x.ipermute(perm, mr);
}

namespace {

keel::Array<keel::i32> permFromValue(const Value &v, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> dv = v.viewDouble(scratch);
    keel::Array<keel::i32> p(mr);
    p.reserve(dv.size());
    for (keel::usize i = 0u; i < dv.size(); ++i)
        p.push_back(keel::as<keel::i32>(dv[i]));
    return p;
}

} // namespace

Value permute(const Value &x, const Value &order, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = permFromValue(order, scratch.allocator());
    return permute(x, keel::ArrayRef<keel::i32>(perm.data(), perm.size()), mr);
}

Value ipermute(const Value &x, const Value &order, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = permFromValue(order, scratch.allocator());
    return ipermute(x, keel::ArrayRef<keel::i32>(perm.data(), perm.size()), mr);
}

// ────────────────────────────────────────────────────────────────────
// squeeze
// ────────────────────────────────────────────────────────────────────
//
// reference engine squeeze removes singleton dimensions but leaves scalars and
// 2D matrices alone (it never reduces below 2D). So:
//   1×3×4  → 3×4
//   3×1×4  → 3×4
//   3×4×1  → 3×4 (already effectively 2D)
//   3×4    → 3×4 (no-op)
//   1×3    → 1×3 (no-op, reference engine convention)
//
// Since the underlying data is the same (column-major + page stride),
// squeeze is essentially reshape-with-new-dims. For 1×3×4 this means
// the data layout still matches: the singleton dim collapses cleanly
// because a stride of 1 doesn't introduce gaps.
Value squeeze(const Value &x, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    keel::i32 nd = dd.ndim();
    while (nd > 2 && dd.dim(nd - 1) == 1)
        --nd;

    // 2D and below: shape preserved (reference engine never collapses below 2D).
    if (nd <= 2)
        return reshape(x, dd.rows(), dd.cols(), 0, mr);

    // ND (≥ 3): drop every singleton dim, preserve the rest in order.
    // Pad to at least 2 dims with trailing 1s so a fully-singleton input
    // (1×1×1, 1×1×1×1, etc.) collapses to scalar shape (1×1) rather than
    // an invalid 0D shape.
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto kept = keel::Array<keel::usize>(scratch.allocator());
    kept.reserve(nd);
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::usize d = dd.dim(i);
        if (d != 1) kept.push_back(d);
    }
    while (kept.size() < 2) kept.push_back(1);

    return reshape(x, keel::ArrayRef<keel::usize>(kept.data(), kept.size()), mr);
}

// ────────────────────────────────────────────────────────────────────
// cat(dim, ...)
// ────────────────────────────────────────────────────────────────────
//
// dim=1 → vertcat (delegate); dim=2 → horzcat (delegate); dim=3 →
// stack 2D pages or extend 3D page count. Other dims throw.
namespace {

Value catDim3(const Value *values, keel::usize count, keel::Allocator *mr)
{
    if (count == 0) return Value();

    // First non-empty input fixes (R, C); empties are tolerated and
    // skipped (matches reference engine).
    keel::usize R = 0, C = 0;
    bool anchored = false;
    keel::usize totalPages = 0;
    ValueType outType = ValueType::DOUBLE;
    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        const ValueType t = v.type();
        // STRING / STRUCT / FUNC_HANDLE along dim 3 deferred; same-type only
        // (mixed-type promotion not implemented), matching ND cat.
        if (t == ValueType::STRING || t == ValueType::STRUCT
            || t == ValueType::FUNC_HANDLE)
            throw Error(keel::format("cat: dim 3 does not support type '{}'", mtypeName(t)),
                         0, 0, "cat", "", "numkit:cat:typeDim3");
        const auto &dd = v.dims();
        if (!anchored) {
            R = dd.rows();
            C = dd.cols();
            outType = t;
            anchored = true;
        } else {
            if (dd.rows() != R || dd.cols() != C)
                throw Error("cat: dim 3 inputs must agree on rows and cols",
                             0, 0, "cat", "", "numkit:cat:badDims");
            if (t != outType)
                throw Error("cat: dim 3 requires all inputs to share a type",
                             0, 0, "cat", "", "numkit:cat:typeMismatchDim3");
        }
        totalPages += dd.is3D() ? dd.pages() : 1;
    }
    if (!anchored) return Value();

    // OBJECT arrays: dim-3 cat is an ordered page-stack, i.e. appending each
    // input's column-major states in turn → exactly objectConcatN.
    if (outType == ValueType::OBJECT)
        return Value::objectConcatN(values, count, Dims(R, C, totalPages), mr);

    // CELL permutes element-wise (Value copy); POD types copy raw bytes.
    // cat is a pure rearrangement, so it is type-preserving.
    const bool isCell = (outType == ValueType::CELL);
    Value r = isCell ? Value::cell3D(R, C, totalPages, mr)
                     : Value::matrix3dUninit(R, C, totalPages, outType, mr);
    if (isCell) {
        keel::usize pageOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            const auto &v = values[i];
            if (v.isEmpty() || v.numel() == 0) continue;
            const keel::usize P = v.dims().is3D() ? v.dims().pages() : 1;
            const keel::usize base = pageOff * R * C, n = R * C * P;
            for (keel::usize e = 0; e < n; ++e) r.cellAt(base + e) = v.cellAt(e);
            pageOff += P;
        }
        return r;
    }
    const keel::usize es = elementSize(outType);
    char *dst = static_cast<char *>(r.rawDataMut());
    keel::usize pageOff = 0;
    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        const keel::usize P = v.dims().is3D() ? v.dims().pages() : 1;
        keel::mem_copy(dst + pageOff * R * C * es,
                    static_cast<const char *>(v.rawData()), R * C * P * es);
        pageOff += P;
    }
    return r;
}

// ND cat for dim >= 4. All non-cat axes must agree across inputs (treating
// ranks past an input's actual ndim as trailing 1s). Result rank =
// max(dim, max input ndim). All numeric types supported via byte-copy
// (elementSize-based). All inputs must share a type (no implicit
// promotion). CELL / STRUCT / STRING / FUNC_HANDLE rejected.
Value catND(keel::i32 dim, const Value *values, keel::usize count, keel::Allocator *mr)
{
    if (count == 0) return Value();
    const keel::i32 k = dim - 1;

    // Determine output rank: at least `dim`, plus any input may force higher.
    keel::i32 outNdim = dim;
    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        outNdim = keel::max(outNdim, v.dims().ndim());
    }
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (outNdim > kMaxNd)
        throw Error("cat: rank exceeds 32",
                     0, 0, "cat", "", "numkit:cat:tooManyDims");

    keel::usize outDim[kMaxNd];
    for (keel::i32 j = 0; j < outNdim; ++j) outDim[j] = 0;
    bool anchored = false;
    ValueType outType = ValueType::DOUBLE;

    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        const ValueType t = v.type();
        if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
            || t == ValueType::FUNC_HANDLE)
            throw Error(keel::format("cat: ND cat does not support type '{}'", mtypeName(t)),
                         0, 0, "cat", "", "numkit:cat:typeND");
        const auto &d = v.dims();
        if (!anchored) {
            for (keel::i32 j = 0; j < outNdim; ++j)
                outDim[j] = (j < d.ndim()) ? d.dim(j) : 1;
            outType = t;
            anchored = true;
        } else {
            if (t != outType)
                throw Error("cat: ND cat requires all inputs to share a type",
                             0, 0, "cat", "", "numkit:cat:typeMismatchND");
            for (keel::i32 j = 0; j < outNdim; ++j) {
                const keel::usize vd = (j < d.ndim()) ? d.dim(j) : 1;
                if (j == k) {
                    outDim[j] += vd;
                } else if (vd != outDim[j]) {
                    throw Error(keel::format("cat: dim {} inputs must agree on all axes except dim {}", dim, dim),
                                 0, 0, "cat", "", "numkit:cat:badDims");
                }
            }
        }
    }
    if (!anchored) return Value();

    // Inner block size B = prod(outDim[0..k-1]); outer count O = prod(outDim[k+1..]).
    keel::usize B = 1;
    for (keel::i32 j = 0; j < k; ++j) B *= outDim[j];
    keel::usize O = 1;
    for (keel::i32 j = k + 1; j < outNdim; ++j) O *= outDim[j];

    auto result = Value::matrixNDUninit(outDim, outNdim, outType, mr);
    if (B == 0 || O == 0 || outDim[k] == 0) return result;

    const keel::usize es = elementSize(outType);
    char *dst = static_cast<char *>(result.rawDataMut());
    const keel::usize resultOuterStride = outDim[k] * B;
    keel::usize accumK = 0;
    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        const auto &d = v.dims();
        const keel::usize inputDimK = (k < d.ndim()) ? d.dim(k) : 1;
        if (inputDimK == 0) continue;
        const char *src = static_cast<const char *>(v.rawData());
        const keel::usize inputOuterStride = inputDimK * B;
        const keel::usize blockBytes = inputDimK * B * es;
        if (O * blockBytes >= kPermuteParallelBytes && O >= 2u) {
            numkit::detail::parallel_for(O, 1u,
                [=](keel::usize o0, keel::usize o1) {
                    for (keel::usize o = o0; o < o1; ++o) {
                        keel::mem_copy(dst + (o * resultOuterStride + accumK * B) * es,
                                       src + o * inputOuterStride * es,
                                       blockBytes);
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
        } else {
            for (keel::usize o = 0; o < O; ++o) {
                keel::mem_copy(dst + (o * resultOuterStride + accumK * B) * es,
                               src + o * inputOuterStride * es,
                               blockBytes);
            }
        }
        accumK += inputDimK;
    }
    return result;
}

} // namespace

Value cat(keel::i32 dim, keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (dim < 1)
        throw Error("cat: dim must be a positive integer",
                     0, 0, "cat", "", "numkit:cat:badDim");
    switch (dim) {
        case 1: return vertcat(values, mr);
        case 2: return horzcat(values, mr);
        case 3: return catDim3(values.data(), values.size(), mr);
        default: return catND(dim, values.data(), values.size(), mr);
    }
}

Value cat(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 2u, "cat");
    const keel::i32 dim = argcheck::dimArg(args[0], "cat");
    return cat(dim, args.slice(1u), mr);
}

// ────────────────────────────────────────────────────────────────────
// blkdiag
// ────────────────────────────────────────────────────────────────────
//
// Block-diagonal matrix: diagonal blocks are the inputs (in order),
// off-diagonal regions are zero. 2D inputs only.
Value blkdiag(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    const keel::usize count = values.size();
    if (count == 0) return Value();

    // Type-preserving: anchor the output type on the first NON-EMPTY block
    // (empties contribute neither size on the diagonal mismatch nor a type
    // vote). CHAR / LOGICAL / SINGLE / int / COMPLEX preserved via raw-byte
    // copy into a zero-filled output. CELL / STRING / STRUCT rejected; mixed
    // input types deferred (reference engine would promote — out of scope here).
    keel::usize totalRows = 0, totalCols = 0;
    ValueType t = ValueType::DOUBLE;
    bool typeSet = false;
    for (keel::usize i = 0; i < count; ++i) {
        if (values[i].dims().is3D())
            throw Error("blkdiag: 3D inputs are not supported",
                         0, 0, "blkdiag", "", "numkit:blkdiag:3D");
        totalRows += values[i].dims().rows();
        totalCols += values[i].dims().cols();
        if (values[i].numel() == 0) continue;
        const ValueType vt = values[i].type();
        if (vt == ValueType::CELL || vt == ValueType::STRING ||
            vt == ValueType::STRUCT || vt == ValueType::FUNC_HANDLE)
            throw Error("blkdiag: inputs must be numeric, char, or logical",
                         0, 0, "blkdiag", "", "numkit:blkdiag:badType");
        if (!typeSet) { t = vt; typeSet = true; }
        else if (vt != t)
            throw Error("blkdiag: mixed input types are not supported",
                         0, 0, "blkdiag", "", "numkit:blkdiag:mixedType");
    }

    auto r = Value::matrix(totalRows, totalCols, t, mr);
    const keel::usize es = elementSize(t);
    char *dst = static_cast<char *>(r.rawDataMut());
    // Zero-init (matrix() may return an uninitialised buffer in some builds);
    // the zero byte pattern is the canonical zero for every supported type.
    keel::mem_zero(dst, totalRows * totalCols * es);

    keel::usize rowOff = 0, colOff = 0;
    for (keel::usize k = 0; k < count; ++k) {
        const auto &v = values[k];
        const keel::usize R = v.dims().rows(), C = v.dims().cols();
        if (v.numel() > 0) {
            const char *src = static_cast<const char *>(v.rawData());
            for (keel::usize c = 0; c < C; ++c) {
                const keel::usize dstColStart = ((colOff + c) * totalRows + rowOff) * es;
                keel::mem_copy(dst + dstColStart, src + c * R * es, R * es);
            }
        }
        rowOff += R;
        colOff += C;
    }
    return r;
}

// ────────────────────────────────────────────────────────────────────
// shiftdim
// ────────────────────────────────────────────────────────────────────
//
// shiftdim(A, n) cyclically shifts the dim ordering. n > 0 promotes
// permute([n+1..N, 1..n]); n < 0 prepends |n| singleton dims via
// reshape; n == 0 is the identity. The auto form `[B, k] =
// shiftdim(A)` drops leading singletons and reports the count.
//
// Cyclic semantics: n is taken mod N for n > 0 (so shiftdim(A, N) is
// the identity, matching reference engine).

Value shiftdim(const Value &x, keel::i32 n, keel::Allocator *mr)
{
    return x.shiftdim(n, mr);
}

ShiftDimAuto shiftdimAuto(const Value &x, keel::Allocator *mr)
{
    auto res = x.shiftdimAuto(mr);
    return { keel::move(res.first), res.second };
}

void shiftdim(const Value &x, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!n.isUnset() && !n.isEmpty()) {
        const keel::i32 nVal = argcheck::expectedInteger(
            argcheck::expectedReal(n, 2, "n", "shiftdim"), 2, "n", "shiftdim");
        if (!outs.empty())
            outs[0] = shiftdim(x, nVal, mr);
        return;
    }
    auto res = shiftdimAuto(x, mr);
    if (!outs.empty())
        outs[0] = keel::move(res.v);
    if (outs.size() > 1u)
        outs[1] = Value::scalar(keel::as<keel::f64>(res.dropped), mr);
}

} // namespace numkit::builtin
