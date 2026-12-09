// src/builtin/datafun/cum_diff.cpp
//
// Option-aware cumulative scans (cumsum, cumprod, cummax, cummin),
// discrete differences (diff), grid vectors (linspace, logspace), and full().

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/builtin/datafun.hpp>
#include <numkit/builtin/elmat.hpp>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/reductions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {
namespace {

inline keel::i32 effectiveCumDim(const Value &v, keel::i32 dim) noexcept
{
    if (dim > 0) return dim;
    const auto &dd = v.dims();
    for (keel::i32 k = 0; k < dd.ndim(); ++k) {
        if (dd.dim(k) > 1u) return k + 1;
    }
    return 1;
}

void parseCumDirNan(keel::ArrayRef<Value> opts, const char *fn,
                    keel::i32 &dim, bool &reverse, bool &includeNan)
{
    dim = 0;
    reverse = false;
    includeNan = false;
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isText() && !opts[i].isEmpty()) {
        dim = argcheck::dimArg(opts[i], fn);
        ++i;
    }
    while (i < opts.size()) {
        if (!opts[i].isText()) {
            throw Error("cummax/cummin: trailing positional must be a string flag",
                        0, 0, "cummax/cummin", "", "numkit:cum:badArg");
        }
        keel::String s = opts[i].toString();
        s.to_ascii_lower_in_place();
        if      (s == "reverse")    reverse = true;
        else if (s == "forward")    reverse = false;
        else if (s == "omitnan")    includeNan = false;
        else if (s == "includenan") includeNan = true;
        else
            throw Error(keel::format("cummax/cummin: unknown flag '{}'", s),
                        0, 0, "cummax/cummin", "", "numkit:cum:flag");
        ++i;
    }
}

template <typename C>
void propagateNanComplexT(C *o, const C *s, keel::usize inner, keel::usize L, keel::usize outer)
{
    using Real = decltype(C{}.real());
    const Real qnan = keel::Limits<Real>::quiet_nan();
    for (keel::usize oc = 0u; oc < outer; ++oc) {
        for (keel::usize b = 0u; b < inner; ++b) {
            const keel::usize base = oc * inner * L + b;
            bool seenNaN = false;
            C fill{qnan, qnan};
            for (keel::usize k = 0u; k < L; ++k) {
                const C z = s[base + k * inner];
                if (!seenNaN && (keel::is_nan(z.real()) || keel::is_nan(z.imag()))) {
                    seenNaN = true;
                    fill = z;
                }
                if (seenNaN)
                    o[base + k * inner] = fill;
            }
        }
    }
}

void propagateNanFromSrc(Value &out, const Value &src, keel::i32 dim1Based)
{
    const auto &dd = out.dims();
    const keel::i32 nd = dd.ndim();
    if (dim1Based < 1 || dim1Based > nd) return;
    keel::usize inner = 1u;
    for (keel::i32 i = 0; i < dim1Based - 1; ++i) inner *= dd.dim(i);
    keel::usize outer = 1u;
    for (keel::i32 i = dim1Based; i < nd; ++i) outer *= dd.dim(i);
    const keel::usize L = dd.dim(dim1Based - 1);
    const keel::f64 qnan = keel::Limits<keel::f64>::quiet_nan();

    if (out.type() == ValueType::COMPLEX_SINGLE && src.type() == ValueType::COMPLEX_SINGLE) {
        propagateNanComplexT<keel::c32>(out.complexSingleDataMut(), src.complexSingleData(), inner, L, outer);
        return;
    }
    if (out.type() == ValueType::COMPLEX && src.type() == ValueType::COMPLEX) {
        propagateNanComplexT<keel::c64>(out.complexDataMut(), src.complexData(), inner, L, outer);
        return;
    }
    if (out.type() != ValueType::DOUBLE) return;
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> sv = src.viewDouble(scratch);
    keel::f64 *o = out.doubleDataMut();
    for (keel::usize oc = 0u; oc < outer; ++oc) {
        for (keel::usize b = 0u; b < inner; ++b) {
            const keel::usize base = oc * inner * L + b;
            bool seenNaN = false;
            for (keel::usize k = 0u; k < L; ++k) {
                if (!seenNaN && keel::is_nan(sv[base + k * inner]))
                    seenNaN = true;
                if (seenNaN)
                    o[base + k * inner] = qnan;
            }
        }
    }
}

template <bool IsMax>
Value computeCumExtremaIndices(const Value &x, keel::i32 effDim, bool reverse,
                               bool includeNan, keel::Allocator *mr)
{
    if (x.numel() == 0u)
        return Value::forDims(x.dims(), ValueType::DOUBLE, mr);

    Value idx = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *id = idx.doubleDataMut();
    if (effDim > x.dims().ndim()) {
        keel::fill_n(id, x.numel(), 1.0);
        return idx;
    }

    const auto ext = numkit::sys::bnoExtentForDim(x.dims(), effDim);
    const keel::usize B = ext.B;
    const keel::usize L = ext.N;
    const keel::usize O = ext.O;

    if (x.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);
        const keel::c64 *cd = cxv.data();
        auto isCNaN = [](keel::c64 z) noexcept {
            return keel::is_nan(z.real()) || keel::is_nan(z.imag());
        };
        auto isBetter = [](keel::c64 cand, keel::c64 best) noexcept {
            return IsMax ? sys::complexMagAngleLess(best, cand)
                         : sys::complexMagAngleLess(cand, best);
        };
        for (keel::usize oc = 0u; oc < O; ++oc) {
            for (keel::usize b = 0u; b < B; ++b) {
                const keel::usize base = oc * B * L + b;
                keel::c64 best{};
                keel::f64 bestIdx = 1.0;
                bool seenNonNan = false;
                bool seenNan = false;
                for (keel::usize step = 0u; step < L; ++step) {
                    const keel::usize k = reverse ? (L - 1u - step) : step;
                    const keel::f64 pos1 = keel::as<keel::f64>(k + 1u);
                    const keel::c64 z = cd[base + k * B];
                    const bool zNan = isCNaN(z);
                    if (step == 0u) {
                        best = z;
                        bestIdx = pos1;
                        seenNonNan = !zNan;
                        seenNan = zNan;
                    } else if (includeNan) {
                        if (!seenNan) {
                            if (zNan) {
                                seenNan = true;
                                bestIdx = pos1;
                            } else if (isBetter(z, best)) {
                                best = z;
                                bestIdx = pos1;
                            }
                        }
                    } else if (!zNan && (!seenNonNan || isBetter(z, best))) {
                        best = z;
                        bestIdx = pos1;
                        seenNonNan = true;
                    }
                    id[base + k * B] = bestIdx;
                }
            }
        }
        return idx;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize oc = 0u; oc < O; ++oc) {
        for (keel::usize b = 0u; b < B; ++b) {
            const keel::usize base = oc * B * L + b;
            keel::f64 best = 0.0;
            keel::f64 bestIdx = 1.0;
            bool seenNonNan = false;
            bool seenNan = false;
            for (keel::usize step = 0u; step < L; ++step) {
                const keel::usize k = reverse ? (L - 1u - step) : step;
                const keel::f64 pos1 = keel::as<keel::f64>(k + 1u);
                const keel::f64 v = xv[base + k * B];
                const bool vNan = keel::is_nan(v);
                if (step == 0u) {
                    best = v;
                    bestIdx = pos1;
                    seenNonNan = !vNan;
                    seenNan = vNan;
                } else if (includeNan) {
                    if (!seenNan) {
                        if (vNan) {
                            seenNan = true;
                            bestIdx = pos1;
                        } else if (IsMax ? (v > best) : (v < best)) {
                            best = v;
                            bestIdx = pos1;
                        }
                    }
                } else if (!vNan && (!seenNonNan || (IsMax ? (v > best) : (v < best)))) {
                    best = v;
                    bestIdx = pos1;
                    seenNonNan = true;
                }
                id[base + k * B] = bestIdx;
            }
        }
    }
    return idx;
}

template <bool IsMax>
void cumExtremaOptsImpl(const Value &x, keel::ArrayRef<Value> opts,
                        keel::MutArrayRef<Value> outs, const char *fn,
                        keel::Allocator *mr)
{
    if (opts.size() > 3u)
        argcheck::checkNargin(1u + opts.size(), 1u, 4u, fn);

    keel::i32 dim = 0;
    bool reverse = false;
    bool includeNan = false;
    parseCumDirNan(opts, fn, dim, reverse, includeNan);

    Value src = x;
    if (reverse) src = flip(src, dim, mr);
    Value out = IsMax ? cummax(src, dim, mr) : cummin(src, dim, mr);
    const keel::i32 effDim = effectiveCumDim(out, dim);
    if (includeNan)
        propagateNanFromSrc(out, src, effDim);
    if (reverse)
        out = flip(out, effDim, mr);

    out = numkit::narrowComplex(keel::move(out), mr);
    if (!outs.empty())
        outs[0] = keel::move(out);
    if (outs.size() > 1u)
        outs[1] = computeCumExtremaIndices<IsMax>(x, effectiveCumDim(x, dim), reverse, includeNan, mr);
}

Value cumScanOptsImpl(const Value &x, keel::ArrayRef<Value> opts, bool isProd,
                      const char *fn, keel::Allocator *mr)
{
    if (opts.size() > 3u)
        argcheck::checkNargin(1u + opts.size(), 1u, 4u, fn);

    keel::i32 dim = 0;
    bool reverse = false;
    bool omitnan = false;
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isEmpty() && !opts[i].isText()) {
        dim = argcheck::dimArg(opts[i], fn);
        ++i;
    }
    for (; i < opts.size(); ++i) {
        if (!opts[i].isText()) continue;
        keel::String s = opts[i].toString();
        s.to_ascii_lower_in_place();
        if      (s == "reverse")    reverse = true;
        else if (s == "forward")    reverse = false;
        else if (s == "omitnan")    omitnan = true;
        else if (s == "includenan") omitnan = false;
    }
    const keel::i32 effDim = effectiveCumDim(x, dim);
    Value src = x;
    if (omitnan && src.type() == ValueType::DOUBLE) {
        const keel::f64 id = isProd ? 1.0 : 0.0;
        keel::f64 *d = src.doubleDataMut();
        const keel::usize n = src.numel();
        for (keel::usize k = 0u; k < n; ++k) {
            if (keel::is_nan(d[k])) d[k] = id;
        }
    }
    if (reverse) src = flip(src, effDim, mr);
    Value out = isProd ? cumprod(src, effDim, mr) : cumsum(src, effDim, mr);
    if (reverse) out = flip(out, effDim, mr);
    return numkit::narrowComplex(keel::move(out), mr);
}

} // namespace

Value cumprod(const Value &x, keel::Allocator *mr) { return cumprod(x, 0, mr); }
Value cummax(const Value &x, keel::Allocator *mr)  { return cummax(x, 0, mr); }
Value cummin(const Value &x, keel::Allocator *mr)  { return cummin(x, 0, mr); }
Value diff(const Value &x, keel::Allocator *mr)    { return diff(x, 1, 0, mr); }

Value cumsum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return cumScanOptsImpl(x, opts, /*isProd=*/false, "cumsum", mr);
}

Value cumprod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return cumScanOptsImpl(x, opts, /*isProd=*/true, "cumprod", mr);
}

void cummax(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    cumExtremaOptsImpl<true>(x, opts, outs, "cummax", mr);
}

void cummin(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    cumExtremaOptsImpl<false>(x, opts, outs, "cummin", mr);
}

Value diff(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.size() > 2u)
        argcheck::checkNargin(1u + opts.size(), 1u, 3u, "diff");

    keel::i32 n = 1;
    keel::i32 dim = 0;
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (opts[0].numel() != 1u)
            throw Error("diff: Difference order N must be a positive integer scalar",
                        0, 0, "diff", "", "numkit:diff:badOrder");
        const keel::f64 nv = opts[0].toScalar();
        if (!keel::is_finite(nv) || nv != keel::floor(nv) || nv < 1.0)
            throw Error("diff: Difference order N must be a positive integer scalar",
                        0, 0, "diff", "", "numkit:diff:badOrder");
        n = keel::as<keel::i32>(nv);
    }
    if (opts.size() >= 2u && !opts[1].isEmpty())
        dim = argcheck::dimArg(opts[1], "diff");
    return numkit::narrowComplex(diff(x, n, dim, mr), mr);
}

// ── Grid Vectors & Storage Conversion ───────────────────────────────────────

Value linspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr)
{
    auto r = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    keel::vmath::linspace_f64(a, b, n, r.doubleDataMut());
    return r;
}

Value logspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr)
{
    auto r = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    keel::vmath::logspace_f64(a, b, n, r.doubleDataMut());
    return r;
}

Value linspace(const Value &d1, const Value &d2, const Value &n, keel::Allocator *mr)
{
    const keel::f64 a = d1.toScalar();
    const keel::f64 b = d2.toScalar();
    const keel::usize count = !n.isUnset()
        ? argcheck::floorLength(n, 3u, "n", "linspace") : 100u;
    return linspace(a, b, count, mr);
}

Value logspace(const Value &d1, const Value &d2, const Value &n, keel::Allocator *mr)
{
    const keel::f64 a = d1.toScalar();
    const keel::f64 b = d2.toScalar();
    const keel::usize count = !n.isUnset()
        ? argcheck::floorLength(n, 3u, "n", "logspace") : 50u;
    return logspace(a, b, count, mr);
}

Value full(const Value &x, keel::Allocator *mr)
{
    (void)mr;
    return x;
}

} // namespace numkit::builtin
