// src/builtin/elfun/exponents.cpp
//
// Unified exponentials, logarithms, powers, and roots backed by keel::vmath.

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/builtin/elfun.hpp>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/format.h>
#include <keel/ref.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <numkit/builtin/unary_hint.hpp>
#include "vmath_dispatch.hpp"

namespace numkit::builtin {

namespace {

inline bool inNonNegDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || (v >= 0.0);
}

inline bool inGeMinusOneDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || (v >= -1.0);
}

} // namespace

Value exp(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::exp(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::exp(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::exp(in, out, n); },
        [](keel::f64 v) { return keel::exp(v); },
        [](const keel::c64 &c) { return keel::exp(c); },
        mr);
}

Value expm1(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::expm1(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::expm1(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::expm1(in, out, n); },
        [](keel::f64 v) { return keel::expm1(v); },
        [](const keel::c64 &c) { return keel::expm1(c); },
        mr);
}

Value log(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_log(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_log(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::log(in, out, n); },
        inNonNegDomain,
        [](keel::f64 v) { return keel::log(v); },
        vmath_detail::logRealToComplex,
        [](const keel::c64 &c) { return keel::log(c); },
        mr);
}

Value log2(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_log2(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_log2(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::log2(in, out, n); },
        inNonNegDomain,
        [](keel::f64 v) { return keel::log2(v); },
        vmath_detail::log2RealToComplex,
        [](const keel::c64 &c) { return keel::log2(c); },
        mr);
}

Value log10(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_log10(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_log10(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::log10(in, out, n); },
        inNonNegDomain,
        [](keel::f64 v) { return keel::log10(v); },
        vmath_detail::log10RealToComplex,
        [](const keel::c64 &c) { return keel::log10(c); },
        mr);
}

Value log1p(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_log1p(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_log1p(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::log1p(in, out, n); },
        inGeMinusOneDomain,
        [](keel::f64 v) { return keel::log1p(v); },
        vmath_detail::log1pRealToComplex,
        [](const keel::c64 &c) { return keel::log1p(c); },
        mr);
}

Value sqrt(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_sqrt(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_sqrt(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::sqrt(in, out, n); },
        inNonNegDomain,
        [](keel::f64 v) { return keel::sqrt(v); },
        vmath_detail::sqrtRealToComplex,
        [](const keel::c64 &c) { return keel::sqrt(c); },
        mr);
}

Value cbrt(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cbrt(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cbrt(in, out, n); },
        [](keel::f64 v) { return keel::cbrt(v); },
        [](const keel::c64 &c) { return keel::pow(c, 1.0 / 3.0); },
        mr);
}

Value pow2(const Value &y, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        y, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::exp2(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::exp2(in, out, n); },
        [](keel::f64 v) { return keel::exp2(v); },
        mr);
}

Value reallog(const Value &x, Value *hint, keel::Allocator *mr)
{
    auto scalarOp = [](keel::f64 v) {
        if (v < 0.0)
            throw numkit::Error("reallog produced complex result — use log(...) instead");
        return keel::log(v);
    };
    if (!x.isComplex()) {
        if (x.type() == ValueType::SINGLE) {
            if (x.numel() == 0)
                return createLike(x, ValueType::SINGLE, mr);
            Value r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
            if (!keel::vmath::try_log(x.singleData(), r.singleDataMut(), r.numel()))
                throw numkit::Error("reallog produced complex result — use log(...) instead");
            return r;
        }
        if (x.type() == ValueType::DOUBLE && !x.isScalar()) {
            if (x.numel() == 0)
                return createLike(x, ValueType::DOUBLE, mr);
            Value r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
            if (!keel::vmath::try_log(x.doubleData(), r.doubleDataMut(), r.numel()))
                throw numkit::Error("reallog produced complex result — use log(...) instead");
            return r;
        }
    }
    return unaryDouble(x, scalarOp, mr);
}

Value realsqrt(const Value &x, Value *hint, keel::Allocator *mr)
{
    auto scalarOp = [](keel::f64 v) {
        if (v < 0.0)
            throw numkit::Error("realsqrt produced complex result — use sqrt(...) instead");
        return keel::sqrt(v);
    };
    if (!x.isComplex()) {
        if (x.type() == ValueType::SINGLE) {
            if (x.numel() == 0)
                return createLike(x, ValueType::SINGLE, mr);
            Value r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
            if (!keel::vmath::try_sqrt(x.singleData(), r.singleDataMut(), r.numel()))
                throw numkit::Error("realsqrt produced complex result — use sqrt(...) instead");
            return r;
        }
        if (x.type() == ValueType::DOUBLE && !x.isScalar()) {
            if (x.numel() == 0)
                return createLike(x, ValueType::DOUBLE, mr);
            Value r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
            if (!keel::vmath::try_sqrt(x.doubleData(), r.doubleDataMut(), r.numel()))
                throw numkit::Error("realsqrt produced complex result — use sqrt(...) instead");
            return r;
        }
    }
    return unaryDouble(x, scalarOp, mr);
}

#define NUMKIT_DEFINE_UNARY_FORWARDER(fn) \
    Value fn(const Value &x, keel::Allocator *mr) { return fn(x, nullptr, mr); }

NUMKIT_DEFINE_UNARY_FORWARDER(exp)
NUMKIT_DEFINE_UNARY_FORWARDER(expm1)
NUMKIT_DEFINE_UNARY_FORWARDER(log)
NUMKIT_DEFINE_UNARY_FORWARDER(log2)
NUMKIT_DEFINE_UNARY_FORWARDER(log10)
NUMKIT_DEFINE_UNARY_FORWARDER(log1p)
NUMKIT_DEFINE_UNARY_FORWARDER(sqrt)
NUMKIT_DEFINE_UNARY_FORWARDER(cbrt)
NUMKIT_DEFINE_UNARY_FORWARDER(pow2)
NUMKIT_DEFINE_UNARY_FORWARDER(reallog)
NUMKIT_DEFINE_UNARY_FORWARDER(realsqrt)

#undef NUMKIT_DEFINE_UNARY_FORWARDER

void log2(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty())
        return;
    if (outs.size() == 1u) {
        outs[0] = log2(x, &outs[0], mr);
        return;
    }

    const keel::usize n = x.numel();
    if (n == 0u) {
        if (x.isComplex()) {
            Value f = createLike(x, ValueType::COMPLEX, mr);
            if (x.isSingleComplex())
                f.setSingleComplex(true);
            outs[0] = keel::move(f);
        } else if (x.type() == ValueType::SINGLE) {
            outs[0] = createLike(x, ValueType::SINGLE, mr);
        } else {
            outs[0] = createLike(x, ValueType::DOUBLE, mr);
        }
        outs[1] = createLike(x, ValueType::DOUBLE, mr);
        return;
    }

    auto splitCx = [](const keel::c64 &z, keel::i32 &ei) noexcept -> keel::c64 {
        const keel::f64 re = z.real();
        const keel::f64 im = z.imag();
        if (!keel::is_finite(re) || !keel::is_finite(im)) {
            ei = 0;
            return z;
        }
        const keel::f64 m = keel::max(keel::abs(re), keel::abs(im));
        if (m == 0.0) {
            ei = 0;
            return z;
        }
        (void)keel::frexp(m, &ei);
        return keel::c64(keel::ldexp(re, -ei), keel::ldexp(im, -ei));
    };

    if (x.isComplex()) {
        const bool singleCx = x.isSingleComplex();
        if (x.isScalar() && !singleCx) {
            keel::i32 ei = 0;
            const keel::c64 fv = splitCx(x.toComplex(), ei);
            outs[0] = narrowComplex(Value::complexScalar(fv, mr), mr);
            outs[1] = Value::scalar(keel::as<keel::f64>(ei), mr);
            return;
        }
        Value f = vmath_detail::allocOrSteal(x, ValueType::COMPLEX, &outs[0], mr, singleCx);
        Value e = createLikeUninit(x, ValueType::DOUBLE, mr);
        const keel::c64 *src = x.complexData();
        keel::c64 *fd = f.complexDataMut();
        keel::f64 *ed = e.doubleDataMut();
        for (keel::usize i = 0u; i < n; ++i) {
            keel::i32 ei = 0;
            fd[i] = splitCx(src[i], ei);
            ed[i] = keel::as<keel::f64>(ei);
        }
        outs[0] = vmath_detail::finishComplexResult(keel::move(f), mr);
        outs[1] = keel::move(e);
        return;
    }

    if (x.type() == ValueType::SINGLE) {
        Value f = vmath_detail::allocOrSteal(x, ValueType::SINGLE, &outs[0], mr);
        Value e = createLikeUninit(x, ValueType::DOUBLE, mr);
        const keel::f32 *src = x.singleData();
        keel::f32 *fd = f.singleDataMut();
        keel::f64 *ed = e.doubleDataMut();
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f32 v = src[i];
            keel::i32 ei = 0;
            fd[i] = keel::is_finite(v) ? keel::frexp(v, &ei) : v;
            ed[i] = keel::as<keel::f64>(ei);
        }
        outs[0] = keel::move(f);
        outs[1] = keel::move(e);
        return;
    }

    if (x.isScalar()) {
        const keel::f64 v = x.toScalar();
        keel::i32 ei = 0;
        const keel::f64 fv = keel::is_finite(v) ? keel::frexp(v, &ei) : v;
        outs[0] = Value::scalar(fv, mr);
        outs[1] = Value::scalar(keel::as<keel::f64>(ei), mr);
        return;
    }

    Value f = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, &outs[0], mr);
    Value e = createLikeUninit(x, ValueType::DOUBLE, mr);
    keel::f64 *fd = f.doubleDataMut();
    keel::f64 *ed = e.doubleDataMut();
    if (x.type() == ValueType::DOUBLE) {
        const keel::f64 *src = x.doubleData();
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f64 v = src[i];
            keel::i32 ei = 0;
            fd[i] = keel::is_finite(v) ? keel::frexp(v, &ei) : v;
            ed[i] = keel::as<keel::f64>(ei);
        }
    } else {
        x.copyAsDouble(fd);
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f64 v = fd[i];
            keel::i32 ei = 0;
            fd[i] = keel::is_finite(v) ? keel::frexp(v, &ei) : v;
            ed[i] = keel::as<keel::f64>(ei);
        }
    }
    outs[0] = keel::move(f);
    outs[1] = keel::move(e);
}

Value pow2(const Value &f, const Value &e, keel::Allocator *mr)
{
    if (e.isUnset())
        return pow2(f, nullptr, mr);
    if (!f.isEmpty() && !e.isEmpty() && !f.isComplex() && !e.isComplex() && e.isScalar()) {
        const keel::f64 ef = keel::floor(e.toScalar());
        if (f.type() == ValueType::DOUBLE && e.type() == ValueType::DOUBLE &&
            ef >= -1021.0 && ef <= 1022.0) {
            const keel::f64 scale = keel::ldexp(1.0, keel::as<keel::i32>(ef));
            if (f.isScalar())
                return Value::scalar(f.toScalar() * scale, mr);
            Value r = createLikeUninit(f, ValueType::DOUBLE, mr);
            const keel::f64 *src = f.doubleData();
            keel::f64 *dst = r.doubleDataMut();
            const keel::usize n = f.numel();
            numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize end) {
                    for (keel::usize i = s; i < end; ++i) dst[i] = src[i] * scale;
                },
                numkit::detail::kElementwiseMaxWorkers);
            return r;
        }
        if (f.type() == ValueType::SINGLE &&
            (e.type() == ValueType::SINGLE || e.type() == ValueType::DOUBLE) &&
            ef >= -125.0 && ef <= 126.0) {
            const keel::f32 scale = keel::as<keel::f32>(keel::ldexp(1.0, keel::as<keel::i32>(ef)));
            Value r = createLikeUninit(f, ValueType::SINGLE, mr);
            const keel::f32 *src = f.singleData();
            keel::f32 *dst = r.singleDataMut();
            const keel::usize n = f.numel();
            numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
                [=](keel::usize s, keel::usize end) {
                    for (keel::usize i = s; i < end; ++i) dst[i] = src[i] * scale;
                },
                numkit::detail::kElementwiseMaxWorkers);
            return r;
        }
    }
    return elementwiseDouble(f, e,
        [](keel::f64 ff, keel::f64 ee) {
            return keel::ldexp(ff, keel::as<keel::i32>(keel::floor(ee)));
        }, mr);
}

Value nthroot(const Value &x, const Value &n, keel::Allocator *mr)
{
    return elementwiseDouble(x, n, [](keel::f64 xv, keel::f64 nv) {
        if (nv == 0.0) return keel::kNaN;
        if (xv >= 0.0) return keel::pow(xv, 1.0 / nv);
        const keel::f64 rounded = keel::round(nv);
        if (rounded != nv) return keel::kNaN;
        const keel::i64 ni = keel::as<keel::i64>(rounded);
        if (ni % 2 == 0) return keel::kNaN;
        return -keel::pow(-xv, 1.0 / nv);
    }, mr);
}

Value pow(const Value &x, const Value &y, keel::Allocator *mr)
{
    if (!x.isComplex() && !y.isComplex()
        && x.type() == ValueType::DOUBLE && y.type() == ValueType::DOUBLE
        && !x.isEmpty() && !y.isEmpty()) {
        const bool xs = x.isScalar();
        const bool ys = y.isScalar();
        if (xs && ys)
            return Value::scalar(keel::pow(x.toScalar(), y.toScalar()), mr);
        if (!xs && ys) {
            const keel::f64 expVal = y.toScalar();
            if (x.doubleData()[0] >= 0.0 || expVal == keel::floor(expVal)) {
                Value r = createLikeUninit(x, ValueType::DOUBLE, mr);
                keel::vmath::pow_scalar(x.doubleData(), expVal, r.doubleDataMut(), x.numel());
                return r;
            }
        }
        if (xs && !ys && x.toScalar() >= 0.0) {
            Value r = createLikeUninit(y, ValueType::DOUBLE, mr);
            keel::vmath::scalar_pow(x.toScalar(), y.doubleData(), r.doubleDataMut(), y.numel());
            return r;
        }
        if (!xs && !ys && x.dims() == y.dims()) {
            Value r = createLikeUninit(x, ValueType::DOUBLE, mr);
            keel::vmath::pow(x.doubleData(), y.doubleData(), r.doubleDataMut(), x.numel());
            return r;
        }
    }
    return elementwiseDouble(x, y, [](keel::f64 xx, keel::f64 yy) { return keel::pow(xx, yy); }, mr);
}

Value realpow(const Value &x, const Value &y, keel::Allocator *mr)
{
    auto checkPair = [](keel::f64 xx, keel::f64 yy) {
        if (xx < 0.0 && yy != keel::floor(yy)) {
            throw numkit::Error(
                "realpow produced complex result — use power(.^) instead");
        }
        return keel::pow(xx, yy);
    };
    return elementwiseDouble(x, y, checkPair, mr);
}

} // namespace numkit::builtin
