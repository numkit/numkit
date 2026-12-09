// src/builtin/elfun/rounding.cpp
//
// Unified magnitude, sign, rounding, and modulo/remainder builtins backed by
// keel::vmath.

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <numkit/builtin/elfun.hpp>
#include <numkit/sys/coercions.hpp>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/format.h>
#include <keel/ref.h>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <numkit/builtin/unary_hint.hpp>
#include "vmath_dispatch.hpp"

namespace numkit::builtin {

namespace {

inline keel::f64 roundNScalar(keel::f64 v, keel::i32 n, bool significant) noexcept
{
    if (!keel::is_finite(v))
        return v;
    keel::i32 digits = n;
    if (significant) {
        if (v == 0.0)
            return 0.0;
        digits = n - keel::as<keel::i32>(keel::floor(keel::log10(keel::abs(v)))) - 1;
    }
    const keel::f64 f = keel::pow(10.0, digits);
    return keel::round(v * f) / f;
}

template <typename F32BatchFn, typename F64BatchFn, typename ScalarF64Fn>
Value roundLikeDispatchHint(const Value &x, Value *hint,
                            F32BatchFn f32Fn, F64BatchFn f64Fn,
                            ScalarF64Fn scalarFn, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return copyIntegerSameClass(x, mr);
    if (x.isComplex()) {
        auto cxOp = [scalarFn](const keel::c64 &z) {
            return keel::c64(scalarFn(z.real()), scalarFn(z.imag()));
        };
        return vmath_detail::dispatchComplexScalarLoop(x, hint, cxOp, mr);
    }
    return vmath_detail::dispatchRealOnlyUnary(x, hint, f32Fn, f64Fn, scalarFn, mr);
}

template <typename Op>
Value modRemImpl(const Value &a, const Value &b, Op op, keel::Allocator *mr)
{
    const bool ai = isIntegerType(a.type());
    const bool bi = isIntegerType(b.type());
    if (!ai && !bi)
        return elementwiseDouble(a, b, op, mr);
    Value ad = ai ? sys::toDoubleArray(a, mr) : a;
    Value bd = bi ? sys::toDoubleArray(b, mr) : b;
    Value r = elementwiseDouble(ad, bd, op, mr);
    return Value::convertSaturateRound(r, ai ? a.type() : b.type(), mr);
}

} // namespace

Value abs(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return absIntegerSaturate(x, mr);

    if (x.isComplex()) {
        if (x.isSingleComplex()) {
            Value r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
            const keel::usize n = r.numel();
            if (n == 0)
                return r;
            const keel::c64 *src = x.complexData();
            keel::f32 *dst = r.singleDataMut();
            numkit::detail::parallel_for(n, vmath_detail::kCxParallelThreshold, [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    dst[i] = keel::as<keel::f32>(keel::abs(src[i]));
            });
            return r;
        }
        if (x.isScalar())
            return Value::scalar(keel::abs(x.toComplex()), mr);
        Value r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (r.numel() > 0)
            keel::vmath::abs(x.complexData(), r.doubleDataMut(), r.numel());
        return r;
    }

    if (x.type() == ValueType::SINGLE) {
        Value r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        if (r.numel() > 0)
            keel::vmath::abs(x.singleData(), r.singleDataMut(), r.numel());
        return r;
    }

    if (x.type() == ValueType::LOGICAL || x.type() == ValueType::CHAR) {
        Value r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0)
            return r;
        keel::f64 *out = r.doubleDataMut();
        if (x.type() == ValueType::LOGICAL) {
            const auto *in = x.logicalData();
            for (keel::usize i = 0; i < n; ++i)
                out[i] = in[i] ? 1.0 : 0.0;
        } else {
            const auto *in = x.charData();
            for (keel::usize i = 0; i < n; ++i)
                out[i] = keel::as<keel::f64>(keel::as<keel::u8>(in[i]));
        }
        return r;
    }

    if (x.isScalar())
        return Value::scalar(keel::abs(x.toScalar()), mr);

    Value r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    if (r.numel() > 0)
        keel::vmath::abs(x.doubleData(), r.doubleDataMut(), r.numel());
    return r;
}

Value floor(const Value &x, Value *hint, keel::Allocator *mr)
{
    return roundLikeDispatchHint(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::floor(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::floor(in, out, n); },
        [](keel::f64 v) { return keel::floor(v); },
        mr);
}

Value ceil(const Value &x, Value *hint, keel::Allocator *mr)
{
    return roundLikeDispatchHint(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::ceil(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::ceil(in, out, n); },
        [](keel::f64 v) { return keel::ceil(v); },
        mr);
}

Value round(const Value &x, Value *hint, keel::Allocator *mr)
{
    return roundLikeDispatchHint(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::round(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::round(in, out, n); },
        [](keel::f64 v) { return keel::round(v); },
        mr);
}

Value fix(const Value &x, Value *hint, keel::Allocator *mr)
{
    return roundLikeDispatchHint(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::trunc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::trunc(in, out, n); },
        [](keel::f64 v) { return keel::trunc(v); },
        mr);
}

Value roundN(const Value &x, keel::i32 n, bool significant, keel::Allocator *mr)
{
    return unaryDouble(x, [n, significant](keel::f64 v) { return roundNScalar(v, n, significant); }, mr);
}

Value round(const Value &x, const Value &n, const Value &type, keel::Allocator *mr)
{
    if (n.isUnset() || n.isEmpty())
        return round(x, nullptr, mr);
    const keel::i32 digits = argcheck::expectedInteger(
        argcheck::expectedReal(n, 2, "digits", "round"), 2, "digits", "round");
    bool significant = false;
    if (!type.isUnset() && type.isText()) {
        keel::String s = type.toString();
        s.to_ascii_lower_in_place();
        if      (s == "significant") significant = true;
        else if (s == "decimals")    significant = false;
        else
            throw Error("round: type must be 'decimals' or 'significant'",
                         0, 0, "round", "", "numkit:round:badType");
    }
    if (significant && digits < 1)
        throw Error("round: N must be >= 1 for 'significant'",
                     0, 0, "round", "", "numkit:round:badN");
    return roundN(x, digits, significant, mr);
}

Value sign(const Value &x, Value *hint, keel::Allocator *mr)
{
    auto signOp = [](keel::f64 v) {
        return keel::is_nan(v) ? v : (v > 0.0) ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
    };
    if (x.isComplex()) {
        auto unit = [](keel::c64 z) -> keel::c64 {
            const keel::f64 m = keel::abs(z);
            return m == 0.0 ? keel::c64(0.0, 0.0) : z / m;
        };
        if (x.isScalar() && !x.isSingleComplex())
            return Value::complexScalar(unit(x.toComplex()), mr);
        Value out = vmath_detail::allocOrSteal(x, ValueType::COMPLEX, hint, mr, x.isSingleComplex());
        const keel::usize n = out.numel();
        if (n == 0)
            return out;
        const keel::c64 *src = x.complexData();
        keel::c64 *dst = out.complexDataMut();
        numkit::detail::parallel_for(n, vmath_detail::kCxParallelThreshold, [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i)
                dst[i] = unit(src[i]);
        });
        return out;
    }
    if (isIntegerType(x.type())) {
        Value d = unaryDouble(sys::toDoubleArray(x, mr), signOp, mr);
        return Value::convertSaturateRound(d, x.type(), mr);
    }
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sign(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sign(in, out, n); },
        signOp,
        mr);
}

Value subplus(const Value &x, Value *hint, keel::Allocator *mr)
{
    auto spOp = [](keel::f64 v) { return keel::is_nan(v) ? v : keel::max(v, 0.0); };
    if (x.type() == ValueType::DOUBLE && !x.isScalar()) {
        Value r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        const keel::usize n = r.numel();
        const keel::f64 *src = x.doubleData();
        keel::f64 *dst = r.doubleDataMut();
        for (keel::usize i = 0; i < n; ++i)
            dst[i] = spOp(src[i]);
        return r;
    }
    return unaryDouble(x, spOp, mr);
}

#define NUMKIT_DEFINE_UNARY_FORWARDER(fn) \
    Value fn(const Value &x, keel::Allocator *mr) { return fn(x, nullptr, mr); }

NUMKIT_DEFINE_UNARY_FORWARDER(abs)
NUMKIT_DEFINE_UNARY_FORWARDER(floor)
NUMKIT_DEFINE_UNARY_FORWARDER(ceil)
NUMKIT_DEFINE_UNARY_FORWARDER(round)
NUMKIT_DEFINE_UNARY_FORWARDER(fix)
NUMKIT_DEFINE_UNARY_FORWARDER(sign)
NUMKIT_DEFINE_UNARY_FORWARDER(subplus)

#undef NUMKIT_DEFINE_UNARY_FORWARDER

Value mod(const Value &a, const Value &b, keel::Allocator *mr)
{
    if (!a.isEmpty() && !b.isEmpty() && !a.isComplex() && !b.isComplex()) {
        if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
            const bool aScalar = a.isScalar();
            const bool bScalar = b.isScalar();
            if (aScalar && bScalar) {
                const keel::f64 aa = a.toScalar(), bb = b.toScalar();
                return Value::scalar(bb != 0.0 ? aa - keel::floor(aa / bb) * bb : aa, mr);
            }
            if (!aScalar && bScalar) {
                Value r = createLikeUninit(a, ValueType::DOUBLE, mr);
                keel::vmath::mod_scalar(a.doubleData(), b.toScalar(), r.doubleDataMut(), a.numel());
                return r;
            }
            if (aScalar && !bScalar) {
                Value r = createLikeUninit(b, ValueType::DOUBLE, mr);
                keel::vmath::scalar_mod(a.toScalar(), b.doubleData(), r.doubleDataMut(), b.numel());
                return r;
            }
            return vmath_detail::dispatchRealBinarySameOrBroadcast(
                a, b,
                [](const keel::f32 *aa, const keel::f32 *bb, keel::f32 *out, keel::usize n) {
                    keel::vmath::mod(aa, bb, out, n);
                },
                [](const keel::f64 *aa, const keel::f64 *bb, keel::f64 *out, keel::usize n) {
                    keel::vmath::mod(aa, bb, out, n);
                },
                [](keel::f64 aa, keel::f64 bb) {
                    return bb != 0.0 ? aa - keel::floor(aa / bb) * bb : aa;
                },
                mr);
        }
        if ((a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) &&
            !isIntegerType(a.type()) && !isIntegerType(b.type()) &&
            (a.type() == ValueType::SINGLE || a.type() == ValueType::DOUBLE) &&
            (b.type() == ValueType::SINGLE || b.type() == ValueType::DOUBLE)) {
            if (a.type() == ValueType::SINGLE && b.isScalar()) {
                Value r = createLikeUninit(a, ValueType::SINGLE, mr);
                keel::vmath::mod_scalar(a.singleData(), keel::as<keel::f32>(b.toScalar()),
                                        r.singleDataMut(), a.numel());
                return r;
            }
            if (b.type() == ValueType::SINGLE && a.isScalar()) {
                Value r = createLikeUninit(b, ValueType::SINGLE, mr);
                keel::vmath::scalar_mod(keel::as<keel::f32>(a.toScalar()), b.singleData(),
                                        r.singleDataMut(), b.numel());
                return r;
            }
            if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
                return vmath_detail::dispatchRealBinarySameOrBroadcast(
                    a, b,
                    [](const keel::f32 *aa, const keel::f32 *bb, keel::f32 *out, keel::usize n) {
                        keel::vmath::mod(aa, bb, out, n);
                    },
                    [](const keel::f64 *aa, const keel::f64 *bb, keel::f64 *out, keel::usize n) {
                        keel::vmath::mod(aa, bb, out, n);
                    },
                    [](keel::f64 aa, keel::f64 bb) {
                        return bb != 0.0 ? aa - keel::floor(aa / bb) * bb : aa;
                    },
                    mr);
            }
        }
    }
    return modRemImpl(a, b,
                      [](keel::f64 aa, keel::f64 bb) {
                          return bb != 0.0 ? aa - keel::floor(aa / bb) * bb : aa;
                      },
                      mr);
}

Value rem(const Value &a, const Value &b, keel::Allocator *mr)
{
    if (!a.isEmpty() && !b.isEmpty() && !a.isComplex() && !b.isComplex()) {
        if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
            const bool aScalar = a.isScalar();
            const bool bScalar = b.isScalar();
            if (aScalar && bScalar)
                return Value::scalar(keel::fmod(a.toScalar(), b.toScalar()), mr);
            if (!aScalar && bScalar) {
                Value r = createLikeUninit(a, ValueType::DOUBLE, mr);
                keel::vmath::rem_scalar(a.doubleData(), b.toScalar(), r.doubleDataMut(), a.numel());
                return r;
            }
            if (aScalar && !bScalar) {
                Value r = createLikeUninit(b, ValueType::DOUBLE, mr);
                keel::vmath::scalar_rem(a.toScalar(), b.doubleData(), r.doubleDataMut(), b.numel());
                return r;
            }
            return vmath_detail::dispatchRealBinarySameOrBroadcast(
                a, b,
                [](const keel::f32 *aa, const keel::f32 *bb, keel::f32 *out, keel::usize n) {
                    keel::vmath::rem(aa, bb, out, n);
                },
                [](const keel::f64 *aa, const keel::f64 *bb, keel::f64 *out, keel::usize n) {
                    keel::vmath::rem(aa, bb, out, n);
                },
                [](keel::f64 aa, keel::f64 bb) { return keel::fmod(aa, bb); },
                mr);
        }
        if ((a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) &&
            !isIntegerType(a.type()) && !isIntegerType(b.type()) &&
            (a.type() == ValueType::SINGLE || a.type() == ValueType::DOUBLE) &&
            (b.type() == ValueType::SINGLE || b.type() == ValueType::DOUBLE)) {
            if (a.type() == ValueType::SINGLE && b.isScalar()) {
                Value r = createLikeUninit(a, ValueType::SINGLE, mr);
                keel::vmath::rem_scalar(a.singleData(), keel::as<keel::f32>(b.toScalar()),
                                        r.singleDataMut(), a.numel());
                return r;
            }
            if (b.type() == ValueType::SINGLE && a.isScalar()) {
                Value r = createLikeUninit(b, ValueType::SINGLE, mr);
                keel::vmath::scalar_rem(keel::as<keel::f32>(a.toScalar()), b.singleData(),
                                        r.singleDataMut(), b.numel());
                return r;
            }
            if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
                return vmath_detail::dispatchRealBinarySameOrBroadcast(
                    a, b,
                    [](const keel::f32 *aa, const keel::f32 *bb, keel::f32 *out, keel::usize n) {
                        keel::vmath::rem(aa, bb, out, n);
                    },
                    [](const keel::f64 *aa, const keel::f64 *bb, keel::f64 *out, keel::usize n) {
                        keel::vmath::rem(aa, bb, out, n);
                    },
                    [](keel::f64 aa, keel::f64 bb) { return keel::fmod(aa, bb); },
                    mr);
            }
        }
    }
    return modRemImpl(a, b,
                      [](keel::f64 aa, keel::f64 bb) { return keel::fmod(aa, bb); }, mr);
}

} // namespace numkit::builtin
