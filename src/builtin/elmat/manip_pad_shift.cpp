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
#include <numkit/sys/plugin.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/error.hpp>

#include <keel/math.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/vmath.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/reductions.hpp>

namespace numkit::builtin {

namespace {

inline keel::usize wrap(keel::i64 k, keel::usize n)
{
    if (n == 0) return 0;
    keel::i64 m = k % keel::as<keel::i64>(n);
    if (m < 0) m += keel::as<keel::i64>(n);
    return keel::as<keel::usize>(m);
}

void shift2D(const keel::f64 *src, keel::f64 *dst, keel::usize R, keel::usize C,
             keel::i64 kRow, keel::i64 kCol)
{
    keel::linalg::circshift_2d_f64(src, dst, R, C, kRow, kCol);
}

inline bool isVectorLike(const Value &v)
{
    const auto &d = v.dims();
    return d.ndim() <= 2 && (d.rows() <= 1 || d.cols() <= 1 || v.isScalar());
}

} // namespace

//   circshift(M, [r c])    — shift rows by r, cols by c.
// Modulo arithmetic ensures shifts >= dim length wrap correctly.
// Negative shifts work via the same modulo (k%n then add n if negative).

Value circshift(const Value &x, keel::i64 k, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    // Non-DOUBLE (char / logical / complex / cell / string): circshift is a
    // pure rearrangement — route through the type-agnostic ND permute. Scalar
    // k shifts along the first non-singleton dimension.
    if (x.type() != ValueType::DOUBLE) {
        if (x.isScalar() || x.numel() == 0) return x;
        keel::i32 fnsd = 0;
        for (keel::i32 i = 0; i < dd.ndim(); ++i)
            if (dd.dim(i) > 1) { fnsd = i; break; }
        keel::i64 sh[Dims::kMaxRank] = {0};
        sh[fnsd] = k;
        return circshiftND(x, keel::ArrayRef<keel::i64>(sh, fnsd + 1), mr);
    }
    if (x.isScalar()) return Value::scalar(x.toScalar(), mr);
    if (dd.isVector()) {
        const keel::usize n = x.numel();
        auto r = Value::matrix(dd.rows(), dd.cols(), ValueType::DOUBLE, mr);
        const keel::usize sh = wrap(k, n);
        for (keel::usize i = 0; i < n; ++i)
            r.doubleDataMut()[i] = x.doubleData()[(i + n - sh) % n];
        return r;
    }
    // 2D / 3D matrix: scalar k shifts along first non-singleton dim.
    // For 2D matrices that's dim=1 (rows). For 3D, dim 1 too (since
    // rows is typically > 1).
    return circshift(x, k, 0, mr);
}

Value circshiftND(const Value &x, keel::ArrayRef<keel::i64> shifts, keel::Allocator *mr)
{
    const ValueType t = x.type();
    // STRING arrays + struct arrays + function-handle arrays are deferred.
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE
        || t == ValueType::STRING)
        throw Error(keel::format("circshift: does not support type '{}'", mtypeName(t)),
                     0, 0, "circshift", "", "numkit:circshift:typeND");
    const auto &d = x.dims();
    const keel::i32 nd = d.ndim();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (nd > kMaxNd)
        throw Error("circshift: rank exceeds 32",
                     0, 0, "circshift", "", "numkit:circshift:tooManyDims");

    const bool isCell = (t == ValueType::CELL);
    if (isCell && nd > 2)
        throw Error("circshift: cell array rank > 2 not supported",
                     0, 0, "circshift", "", "numkit:circshift:cellND");

    keel::usize outDims[kMaxNd];
    for (keel::i32 i = 0; i < nd; ++i) outDims[i] = d.dim(i);
    // CELL needs proper cell storage (Value::matrixND does not allocate it).
    Value r = isCell ? Value::cell(outDims[0], nd >= 2 ? outDims[1] : 1, mr)
                     : Value::matrixND(outDims, nd, t, mr);
    if (x.numel() == 0) return r;

    const keel::i32 nshifts = keel::as<keel::i32>(shifts.size());
    keel::usize shiftMod[kMaxNd] = {0};
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::i64 s = (i < nshifts) ? shifts[i] : 0;
        shiftMod[i] = wrap(s, d.dim(i));
    }

    // OBJECT: build the per-element shifted source map → objectGather.
    if (x.isObject()) {
        keel::usize strides[kMaxNd];
        computeStridesColMajor(d, strides);
        const keel::usize total = d.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> map(total, scratch.allocator());
        for (keel::usize dstLin = 0; dstLin < total; ++dstLin) {
            keel::usize rem = dstLin, srcLin = 0;
            for (keel::i32 i = nd - 1; i >= 0; --i) {
                const keel::usize coord = rem / strides[i];
                rem -= coord * strides[i];
                const keel::usize srcCoord = (coord + d.dim(i) - shiftMod[i]) % d.dim(i);
                srcLin += srcCoord * strides[i];
            }
            map[dstLin] = srcLin;
        }
        return x.objectGather(map.data(), d, mr);
    }

    // CELL permutes element-by-element (Value copy); POD types copy raw
    // bytes. circshift is a pure rearrangement, so it is type-agnostic.
    const keel::usize es = isCell ? 0 : elementSize(t);
    const char *src = isCell ? nullptr : static_cast<const char *>(x.rawData());
    char *dst = isCell ? nullptr : static_cast<char *>(r.rawDataMut());
    auto copyElem = [&](keel::usize dIdx, keel::usize sIdx) {
        if (isCell) r.cellAt(dIdx) = x.cellAt(sIdx);
        else        keel::mem_copy(dst + dIdx * es, src + sIdx * es, es);
    };
    const keel::usize R = d.dim(0);
    const keel::usize shift0 = shiftMod[0];

    if (nd == 1) {
        for (keel::usize i = 0; i < R; ++i)
            copyElem(i, (i + R - shift0) % R);
        return r;
    }

    keel::usize srcStrides[kMaxNd];
    computeStridesColMajor(d, srcStrides);

    keel::usize outerDimsArr[kMaxNd];
    for (keel::i32 i = 1; i < nd; ++i) outerDimsArr[i - 1] = d.dim(i);
    Dims outerIter(outerDimsArr, nd - 1);

    keel::usize outerCoords[kMaxNd] = {0};
    do {
        keel::usize srcOuterOff = 0, dstOuterOff = 0;
        for (keel::i32 i = 1; i < nd; ++i) {
            const keel::usize dimI = d.dim(i);
            const keel::usize srcCoord = (outerCoords[i - 1] + dimI - shiftMod[i]) % dimI;
            srcOuterOff += srcCoord * srcStrides[i];
            dstOuterOff += outerCoords[i - 1] * srcStrides[i];
        }
        if (shift0 == 0) {
            if (isCell)
                for (keel::usize i = 0; i < R; ++i) copyElem(dstOuterOff + i, srcOuterOff + i);
            else
                keel::mem_copy(dst + dstOuterOff * es, src + srcOuterOff * es, R * es);
        } else {
            for (keel::usize i = 0; i < R; ++i)
                copyElem(dstOuterOff + i, srcOuterOff + (i + R - shift0) % R);
        }
    } while (incrementCoords(outerCoords, outerIter));

    return r;
}

Value circshift(const Value &x, keel::i64 kRow, keel::i64 kCol, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    // Non-DOUBLE: route through the type-agnostic ND permute (shift dim1 by
    // kRow, dim2 by kCol; higher dims unshifted).
    if (x.type() != ValueType::DOUBLE) {
        if (x.isScalar() || x.numel() == 0) return x;
        const keel::i64 shifts[2] = {kRow, kCol};
        return circshiftND(x, keel::ArrayRef<keel::i64>(shifts, 2), mr);
    }
    if (x.isScalar()) return Value::scalar(x.toScalar(), mr);
    if (dd.is3D()) {
        const keel::usize R = dd.rows(), C = dd.cols(), P = dd.pages();
        auto r = Value::matrix3d(R, C, P, ValueType::DOUBLE, mr);
        for (keel::usize pp = 0; pp < P; ++pp)
            shift2D(x.doubleData() + pp * R * C,
                    r.doubleDataMut() + pp * R * C,
                    R, C, kRow, kCol);
        return r;
    }
    if (dd.ndim() >= 4) {
        const keel::i64 shifts[2] = {kRow, kCol};
        return circshiftND(x, keel::ArrayRef<keel::i64>(shifts, 2), mr);
    }
    const keel::usize R = dd.rows(), C = dd.cols();
    auto r = Value::matrix(R, C, ValueType::DOUBLE, mr);
    shift2D(x.doubleData(), r.doubleDataMut(), R, C, kRow, kCol);
    return r;
}

Value circshift(const Value &x, const Value &k, const Value &dim, keel::Allocator *mr)
{
    const keel::usize nk = k.numel();
    if (nk == 0u)
        throw Error("circshift: shift vector must not be empty",
                    0, 0, "circshift", "", "numkit:circshift:badShift");

    if (nk == 1u) {
        const keel::i64 kk = keel::as<keel::i64>(k.toScalar());
        if (!dim.isUnset() && !dim.isEmpty()) {
            const keel::i32 d = argcheck::dimArg(dim, "circshift");
            if (d < 1)
                throw Error("circshift: dim must be a positive integer",
                            0, 0, "circshift", "", "numkit:circshift:badDim");
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::Array<keel::i64> shifts(keel::as<keel::usize>(d), scratch.allocator());
            for (keel::i32 i = 0; i < d; ++i) shifts[i] = 0;
            shifts[d - 1] = kk;
            return numkit::narrowComplex(
                circshiftND(x, keel::ArrayRef<keel::i64>(shifts.data(), keel::as<keel::usize>(d)), mr), mr);
        }
        return numkit::narrowComplex(circshift(x, kk, mr), mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> kv = k.viewDouble(scratch);
    if (nk == 2u && x.dims().ndim() <= 3) {
        return numkit::narrowComplex(
            circshift(x, keel::as<keel::i64>(kv[0]), keel::as<keel::i64>(kv[1]), mr), mr);
    }
    keel::Array<keel::i64> shifts(nk, scratch.allocator());
    for (keel::usize i = 0u; i < nk; ++i)
        shifts[i] = keel::as<keel::i64>(kv[i]);
    return numkit::narrowComplex(
        circshiftND(x, keel::ArrayRef<keel::i64>(shifts.data(), nk), mr), mr);
}



// ────────────────────────────────────────────────────────────────────
// Pack 32: paddata / trimdata / resize
// ────────────────────────────────────────────────────────────────────
//
// Vector-only for now; row/column orientation is preserved. Numeric
// inputs only — the pad cell is `0` (matches reference engine R2024 default).


Value paddata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::f64 fillValue, keel::Allocator *mr)
{
    if (!v.isEmpty() && v.type() != ValueType::DOUBLE)
        throw Error("paddata: only DOUBLE inputs supported",
                     0, 0, "paddata", "", "numkit:paddata:type");
    const auto &d = v.dims();
    if (d.ndim() > 2)
        throw Error("paddata: only 1-D or 2-D inputs supported",
                     0, 0, "paddata", "", "numkit:paddata:rank");

    const bool isRight = side.equals_ignore_ascii_case("right") || side.equals_ignore_ascii_case("trailing");
    const bool isLeft = side.equals_ignore_ascii_case("left") || side.equals_ignore_ascii_case("leading");
    const bool isBoth = side.equals_ignore_ascii_case("both");
    if (!isRight && !isLeft && !isBoth)
        throw Error("paddata: side must be 'trailing', 'leading', or 'both'",
                     0, 0, "paddata", "", "numkit:paddata:badSide");

    // Determine operating dimension: 1 = rows, 2 = cols.
    keel::i32 opDim = dim;
    if (opDim <= 0) {
        if (d.rows() == 1 && d.cols() >= 1) opDim = 2;
        else if (d.rows() == 0 && d.cols() == 0) opDim = 2;
        else opDim = 1;
    }

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize cur = (opDim == 1) ? R : C;
    if (cur >= n) return v;

    const keel::usize padTotal = n - cur;
    keel::usize padBefore = 0;
    if (isLeft)      padBefore = padTotal;
    else if (isBoth) padBefore = padTotal / 2;

    if (opDim == 1) {
        const keel::usize outC = (R == 0 && C == 0) ? 1 : C;
        auto out = Value::matrix(n, outC, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0; i < n * outC; ++i) dst[i] = fillValue;
        if (R > 0 && C > 0) {
            const keel::f64 *src = v.doubleData();
            for (keel::usize c = 0; c < C; ++c)
                keel::copy_n(src + c * R, R, dst + c * n + padBefore);
        }
        return out;
    } else {
        const keel::usize outR = (R == 0 && C == 0) ? 1 : R;
        auto out = Value::matrix(outR, n, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0; i < outR * n; ++i) dst[i] = fillValue;
        if (R > 0 && C > 0) {
            const keel::f64 *src = v.doubleData();
            keel::copy_n(src, R * C, dst + padBefore * outR);
        }
        return out;
    }
}

Value paddata(const Value &v, keel::usize n, keel::Allocator *mr)
{
    if (!isVectorLike(v))
        throw Error("paddata: vector input required",
                     0, 0, "paddata", "", "numkit:paddata:notVector");
    return paddata(v, n, 0, "trailing", 0.0, mr);
}

Value paddata(const Value &x, keel::usize len, keel::i32 dim, keel::StringRef side, keel::Allocator *mr)
{
    return paddata(x, len, dim, side, 0.0, mr);
}

Value trimdata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::Allocator *mr)
{
    if (!v.isEmpty() && v.type() != ValueType::DOUBLE)
        throw Error("trimdata: only DOUBLE inputs supported",
                     0, 0, "trimdata", "", "numkit:trimdata:type");
    const auto &d = v.dims();
    if (d.ndim() > 2)
        throw Error("trimdata: only 1-D or 2-D inputs supported",
                     0, 0, "trimdata", "", "numkit:trimdata:rank");

    const bool isRight = side.equals_ignore_ascii_case("right") || side.equals_ignore_ascii_case("trailing");
    const bool isLeft = side.equals_ignore_ascii_case("left") || side.equals_ignore_ascii_case("leading");
    const bool isBoth = side.equals_ignore_ascii_case("both");
    if (!isRight && !isLeft && !isBoth)
        throw Error("trimdata: side must be 'trailing', 'leading', or 'both'",
                     0, 0, "trimdata", "", "numkit:trimdata:badSide");

    keel::i32 opDim = dim;
    if (opDim <= 0) {
        if (d.rows() == 1 && d.cols() >= 1) opDim = 2;
        else opDim = 1;
    }

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize cur = (opDim == 1) ? R : C;
    if (cur <= n) return v;

    const keel::usize trimTotal = cur - n;
    keel::usize keepStart = 0;
    if (isLeft)      keepStart = trimTotal;
    else if (isBoth) keepStart = trimTotal / 2;

    if (opDim == 1) {
        auto out = Value::matrix(n, C, ValueType::DOUBLE, mr);
        if (n > 0 && C > 0) {
            const keel::f64 *src = v.doubleData();
            keel::f64 *dst = out.doubleDataMut();
            for (keel::usize c = 0; c < C; ++c)
                keel::copy_n(src + c * R + keepStart, n, dst + c * n);
        }
        return out;
    } else {
        auto out = Value::matrix(R, n, ValueType::DOUBLE, mr);
        if (R > 0 && n > 0) {
            const keel::f64 *src = v.doubleData();
            keel::f64 *dst = out.doubleDataMut();
            keel::copy_n(src + keepStart * R, R * n, dst);
        }
        return out;
    }
}

Value trimdata(const Value &v, keel::usize n, keel::Allocator *mr)
{
    if (!isVectorLike(v))
        throw Error("trimdata: vector input required",
                     0, 0, "trimdata", "", "numkit:trimdata:notVector");
    return trimdata(v, n, 0, "trailing", mr);
}

Value resize(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::f64 fillValue, keel::Allocator *mr)
{
    const auto &d = v.dims();
    keel::i32 opDim = dim;
    if (opDim <= 0) {
        if (d.rows() == 1 && d.cols() >= 1) opDim = 2;
        else if (d.rows() == 0 && d.cols() == 0) opDim = 2;
        else opDim = 1;
    }
    const keel::usize cur = (opDim == 1) ? d.rows() : d.cols();
    return (cur < n) ? paddata(v, n, dim, side, fillValue, mr)
                     : trimdata(v, n, dim, side, mr);
}

Value resize(const Value &v, keel::usize n, keel::Allocator *mr)
{
    return (v.numel() < n) ? paddata(v, n, mr) : trimdata(v, n, mr);
}

namespace {

struct ResizeOpts {
    keel::i32 dim = 0;
    keel::String side{"trailing"};
    keel::f64 fillValue = 0.0;
};

ResizeOpts parseResizeOpts(keel::ArrayRef<Value> opts, bool allowFill, const char *fn)
{
    ResizeOpts out;
    if (opts.empty()) return out;
    if (!opts[0].isText()) {
        if (opts.size() > 2u)
            argcheck::checkNargin(2u + opts.size(), 3u, 4u, fn);
        out.dim = argcheck::dimArg(opts[0], fn);
        if (opts.size() >= 2u) {
            static const char *const kSides[] = {"trailing", "leading", "both", "right", "left"};
            const keel::usize sideIdx = argcheck::expectedChoice(
                opts[1], {"trailing", "leading", "both", "right", "left"}, 4, "Side", fn);
            out.side.assign(kSides[sideIdx]);
        }
        return out;
    }
    if ((opts.size() % 2u) != 0u) {
        throw Error(keel::format("{}: Name-Value arguments must occur in pairs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:unpairedNameValue", fn));
    }
    for (keel::usize i = 0u; i < opts.size(); i += 2u) {
        const keel::i32 namePos = keel::as<keel::i32>(i + 3u);
        const keel::i32 valPos = keel::as<keel::i32>(i + 4u);
        const keel::usize keyIdx = allowFill
            ? argcheck::expectedChoice(opts[i], {"dimension", "side", "fillvalue"}, namePos, "Name", fn)
            : argcheck::expectedChoice(opts[i], {"dimension", "side"}, namePos, "Name", fn);
        const Value &val = opts[i + 1u];
        if (keyIdx == 0u) {
            if (val.isText()) {
                argcheck::expectedChoice(val, {"auto"}, valPos, "Dimension", fn);
                out.dim = 0;
            } else {
                const keel::f64 dv = argcheck::expectedReal(val, valPos, "Dimension", fn);
                out.dim = argcheck::expectedInteger(dv, valPos, "Dimension", fn);
                argcheck::expectedPositive(dv, valPos, "Dimension", fn);
            }
        } else if (keyIdx == 1u) {
            static const char *const kSides[] = {"trailing", "leading", "both", "right", "left"};
            const keel::usize sideIdx = argcheck::expectedChoice(
                val, {"trailing", "leading", "both", "right", "left"}, valPos, "Side", fn);
            out.side.assign(kSides[sideIdx]);
        } else if (keyIdx == 2u) {
            out.fillValue = argcheck::expectedReal(val, valPos, "FillValue", fn);
        }
    }
    return out;
}

} // namespace

Value paddata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::usize n = argcheck::arrayDim(len, "paddata");
    if (opts.empty())
        return numkit::narrowComplex(paddata(x, n, mr), mr);
    const auto r = parseResizeOpts(opts, true, "paddata");
    return numkit::narrowComplex(paddata(x, n, r.dim, r.side, r.fillValue, mr), mr);
}

Value trimdata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::usize n = argcheck::arrayDim(len, "trimdata");
    if (opts.empty())
        return numkit::narrowComplex(trimdata(x, n, mr), mr);
    const auto r = parseResizeOpts(opts, false, "trimdata");
    return numkit::narrowComplex(trimdata(x, n, r.dim, r.side, mr), mr);
}

Value resize(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::usize n = argcheck::arrayDim(len, "resize");
    if (opts.empty())
        return numkit::narrowComplex(resize(x, n, mr), mr);
    const auto r = parseResizeOpts(opts, true, "resize");
    return numkit::narrowComplex(resize(x, n, r.dim, r.side, r.fillValue, mr), mr);
}

Value head(const Value &x, keel::usize k, keel::Allocator *mr)
{
    if (x.isEmpty()) return x;
    const auto &d = x.dims();
    const keel::usize R = d.rows();
    const keel::usize C = d.cols();
    const keel::usize r = keel::min(k, R);
    if (r == R) return x;
    const keel::usize totalElems = x.numel();
    const keel::usize elemSize = totalElems > 0 ? (x.rawBytes() / totalElems) : sizeof(keel::f64);
    auto out = Value::matrix(r, C, x.type(), mr);
    if (elemSize > 0 && x.rawData() != nullptr) {
        for (keel::usize c = 0; c < C; ++c) {
            const char *srcCol = static_cast<const char *>(x.rawData()) + c * R * elemSize;
            char *dstCol = static_cast<char *>(out.rawDataMut()) + c * r * elemSize;
            keel::mem_copy(dstCol, srcCol, r * elemSize);
        }
    }
    return out;
}

Value head(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::usize kVal = k.isUnset() ? 8u : argcheck::arrayDim(k, "head");
    return head(x, kVal, mr);
}

Value tail(const Value &x, keel::usize k, keel::Allocator *mr)
{
    if (x.isEmpty()) return x;
    const auto &d = x.dims();
    const keel::usize R = d.rows();
    const keel::usize C = d.cols();
    const keel::usize r = keel::min(k, R);
    if (r == R) return x;
    const keel::usize startRow = R - r;
    const keel::usize totalElems = x.numel();
    const keel::usize elemSize = totalElems > 0u ? (x.rawBytes() / totalElems) : sizeof(keel::f64);
    auto out = Value::matrix(r, C, x.type(), mr);
    if (elemSize > 0u && x.rawData() != nullptr) {
        for (keel::usize c = 0u; c < C; ++c) {
            const char *srcCol = static_cast<const char *>(x.rawData()) + (c * R + startRow) * elemSize;
            char *dstCol = static_cast<char *>(out.rawDataMut()) + c * r * elemSize;
            keel::mem_copy(dstCol, srcCol, r * elemSize);
        }
    }
    return out;
}

Value tail(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::usize kVal = k.isUnset() ? 8u : argcheck::arrayDim(k, "tail");
    return tail(x, kVal, mr);
}

Value bsxfun(keel::StringRef op, const Value &a, const Value &b, keel::Allocator *mr)
{
    if (op == "plus" || op == "@plus") return plus(a, b, mr);
    if (op == "minus" || op == "@minus") return minus(a, b, mr);
    if (op == "times" || op == "@times") return times(a, b, mr);
    if (op == "rdivide" || op == "@rdivide") return rdivide(a, b, mr);
    if (op == "ldivide" || op == "@ldivide") return ldivide(a, b, mr);
    if (op == "power" || op == "@power") return power(a, b, mr);
    if (op == "eq" || op == "@eq") return eq(a, b, mr);
    if (op == "ne" || op == "@ne") return ne(a, b, mr);
    if (op == "lt" || op == "@lt") return lt(a, b, mr);
    if (op == "le" || op == "@le") return le(a, b, mr);
    if (op == "gt" || op == "@gt") return gt(a, b, mr);
    if (op == "ge" || op == "@ge") return ge(a, b, mr);
    if (op == "and" || op == "@and") return logical_and(a, b, mr);
    if (op == "or" || op == "@or") return logical_or(a, b, mr);
    if (op == "xor" || op == "@xor") return logical_xor(a, b, mr);
    if (op == "max" || op == "@max") return max(a, b, mr);
    if (op == "min" || op == "@min") return min(a, b, mr);
    if (op == "atan2" || op == "@atan2") return atan2(a, b, mr);
    if (op == "hypot" || op == "@hypot") return hypot(a, b, mr);
    if (op == "mod" || op == "@mod") return mod(a, b, mr);
    if (op == "rem" || op == "@rem") return rem(a, b, mr);
    throw Error(keel::format("bsxfun: unsupported function '{}'", op), 0, 0, "bsxfun", "", "numkit:bsxfun:unsupported");
}

Value bsxfun(const Value &fn, const Value &a, const Value &b, PluginContext *pctx, keel::Allocator *mr)
{
    if (fn.isFuncHandle()) {
        const keel::StringRef name = fn.funcHandleNameRef();
        if (!name.empty() && name[0] != '@') {
            try {
                return bsxfun(name, a, b, mr);
            } catch (...) {
            }
        }
    } else if (fn.isText()) {
        try {
            return bsxfun(fn.asStringRef(), a, b, mr);
        } catch (...) {
        }
    }

    if (a.isEmpty() || b.isEmpty())
        return Value::Empty;

    const keel::usize ar = a.dims().rows(), ac = a.dims().cols();
    const keel::usize br = b.dims().rows(), bc = b.dims().cols();
    if ((ar != br && ar != 1u && br != 1u) || (ac != bc && ac != 1u && bc != 1u)) {
        throw Error("bsxfun: non-singleton dimensions must match",
                    0, 0, "bsxfun", "", "numkit:bsxfun:dimMismatch");
    }

    PluginContext::requireContext(pctx, "bsxfun", mr);

    const keel::usize outR = keel::max(ar, br);
    const keel::usize outC = keel::max(ac, bc);
    Value res;
    keel::f64 *outData = nullptr;
    keel::u8 *outLog = nullptr;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = a.isLogical() ? keel::ArrayRef<keel::f64>{} : a.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = b.isLogical() ? keel::ArrayRef<keel::f64>{} : b.viewDouble(scratch);
    for (keel::usize c = 0u; c < outC; ++c) {
        const keel::usize acIdx = (ac == 1u) ? 0u : c;
        const keel::usize bcIdx = (bc == 1u) ? 0u : c;
        for (keel::usize r = 0u; r < outR; ++r) {
            const keel::usize arIdx = (ar == 1u) ? 0u : r;
            const keel::usize brIdx = (br == 1u) ? 0u : r;
            Value elemA = a.isLogical() ? Value::logicalScalar(a.logicalData()[acIdx * ar + arIdx] != 0u, mr)
                                        : Value::scalar(av[acIdx * ar + arIdx], mr);
            Value elemB = b.isLogical() ? Value::logicalScalar(b.logicalData()[bcIdx * br + brIdx] != 0u, mr)
                                        : Value::scalar(bv[bcIdx * br + brIdx], mr);
            Value argsArr[2] = {elemA, elemB};
            Value callOut = pctx->callFunctionHandle(fn, keel::ArrayRef<Value>(argsArr, 2u));
            if (c == 0u && r == 0u) {
                if (callOut.isLogical()) {
                    res = Value::matrix(outR, outC, ValueType::LOGICAL, mr);
                    outLog = res.logicalDataMut();
                } else {
                    res = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
                    outData = res.doubleDataMut();
                }
            }
            if (outLog != nullptr)
                outLog[c * outR + r] = keel::as<keel::u8>(callOut.toScalar() != 0.0);
            else
                outData[c * outR + r] = callOut.toScalar();
        }
    }
    return res;
}

// ── sub2ind / ind2sub (see manip.hpp) ─────────────────────────────────

Value sub2ind(const Value &siz, keel::ArrayRef<Value> subs,
              keel::Allocator *mr)
{
    const keel::usize nDims = siz.numel();
    if (nDims == 0)
        throw Error("sub2ind: siz must not be empty",
                     0, 0, "sub2ind", "", "numkit:sub2ind:badSiz");
    if (subs.empty())
        throw Error("sub2ind: requires at least 1 subscript",
                     0, 0, "sub2ind", "", "numkit:sub2ind:nargin");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto dims = keel::Array<keel::usize>(nDims, scratch.allocator());
    const keel::ArrayRef<keel::f64> sizV = siz.viewDouble(scratch);
    for (keel::usize i = 0; i < nDims; ++i)
        dims[i] = keel::as<keel::usize>(sizV[i]);

    const keel::usize nSubs = subs.size();
    if (nSubs > nDims)
        throw Error("sub2ind: too many subscript arrays for given siz",
                     0, 0, "sub2ind", "", "numkit:sub2ind:tooManySubs");

    // All sub arrays must agree on shape; result inherits that shape.
    const Value &shapeRef = subs[0];
    const keel::usize outN = shapeRef.numel();
    for (keel::usize a = 0; a < nSubs; ++a)
        if (subs[a].numel() != outN)
            throw Error("sub2ind: subscript arrays must be the same size",
                         0, 0, "sub2ind", "", "numkit:sub2ind:shape");

    keel::Array<keel::ArrayRef<keel::f64>> subViews(nSubs, scratch.allocator());
    for (keel::usize d = 0; d < nSubs; ++d)
        subViews[d] = subs[d].viewDouble(scratch);

    auto r = (shapeRef.isScalar())
                ? Value::scalar(0.0, mr)
                : Value::matrix(shapeRef.dims().rows(), shapeRef.dims().cols(),
                                ValueType::DOUBLE, mr);
    keel::f64 *dst = r.doubleDataMut();
    // Strides for column-major: stride[0]=1, stride[1]=dim0, stride[2]=dim0*dim1.
    auto strideOfDim = [&](keel::usize d) {
        keel::usize s = 1;
        for (keel::usize i = 0; i < d && i < nDims; ++i) s *= dims[i];
        return s;
    };
    for (keel::usize k = 0; k < outN; ++k) {
        keel::usize lin = 0;
        for (keel::usize d = 0; d < nSubs; ++d) {
            const keel::f64 sd = subs[d].isScalar() ? subs[d].toScalar()
                                                 : subViews[d][k];
            const keel::usize idx = keel::as<keel::usize>(sd) - 1;  // 1-based → 0-based
            lin += idx * strideOfDim(d);
        }
        dst[k] = keel::as<keel::f64>(lin + 1);  // back to 1-based
    }
    return r;
}

keel::Array<Value> ind2sub(const Value &siz, const Value &ind, keel::usize nout,
                           keel::Allocator *mr)
{
    const keel::usize nDims = siz.numel();
    if (nDims == 0)
        throw Error("ind2sub: siz must not be empty",
                     0, 0, "ind2sub", "", "numkit:ind2sub:badSiz");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto dims = keel::Array<keel::usize>(nDims, scratch.allocator());
    const keel::ArrayRef<keel::f64> sizV = siz.viewDouble(scratch);
    for (keel::usize i = 0; i < nDims; ++i)
        dims[i] = keel::as<keel::usize>(sizV[i]);

    const keel::usize outDims = (nout == 0) ? nDims : nout;
    const keel::usize outN = ind.numel();

    // Build effective dim list: outDims entries. The first outDims-1
    // match siz; the last absorbs the product of remaining dims.
    auto effDim = [&](keel::usize d) -> keel::usize {
        if (d + 1 < outDims) return d < nDims ? dims[d] : 1;
        keel::usize r = 1;
        for (keel::usize i = d; i < nDims; ++i) r *= dims[i];
        return r ? r : 1;
    };
    keel::Array<keel::usize> stride(outDims, scratch.allocator());
    {
        keel::usize s = 1;
        for (keel::usize d = 0; d < outDims; ++d) {
            stride[d] = s;
            s *= effDim(d);
        }
    }

    auto makeLike = [&]() {
        return ind.isScalar()
                   ? Value::scalar(0.0, mr)
                   : Value::matrix(ind.dims().rows(), ind.dims().cols(),
                                   ValueType::DOUBLE, mr);
    };
    keel::Array<Value> rs(mr);
    rs.reserve(outDims);
    for (keel::usize i = 0; i < outDims; ++i) rs.push_back(makeLike());

    const keel::ArrayRef<keel::f64> indV = ind.isScalar() ? keel::ArrayRef<keel::f64>{} : ind.viewDouble(scratch);
    for (keel::usize k = 0; k < outN; ++k) {
        const keel::f64 iv = ind.isScalar() ? ind.toScalar() : indV[k];
        keel::usize lin = keel::as<keel::usize>(iv) - 1;
        for (keel::usize d = 0; d < outDims; ++d) {
            const keel::usize v = (d + 1 < outDims)
                                 ? (lin / stride[d]) % effDim(d)
                                 : (lin / stride[d]);
            rs[d].doubleDataMut()[k] = keel::as<keel::f64>(v + 1);
        }
    }
    return rs;
}

void ind2sub(const Value &siz, const Value &ind, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::Array<Value> rs = ind2sub(siz, ind, keel::max<keel::usize>(outs.size(), 1u), mr);
    for (keel::usize i = 0u; i < rs.size() && i < outs.size(); ++i)
        outs[i] = keel::move(rs[i]);
}

} // namespace numkit::builtin
