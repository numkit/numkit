// src/builtin/elfun/complex.cpp

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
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
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <numkit/builtin/unary_hint.hpp>
#include "vmath_dispatch.hpp"

namespace numkit::builtin {

Value real(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (!x.isComplex())
        return x;
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        auto r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0u)
            return r;
        keel::vmath::real<keel::c32>(x.complexSingleData(), r.singleDataMut(), n);
        return r;
    }
    if (x.isScalar())
        return Value::scalar(x.toComplex().real(), mr);
    auto r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    if (r.numel() > 0u)
        keel::vmath::real<keel::c64>(x.complexData(), r.doubleDataMut(), r.numel());
    return r;
}

Value imag(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (!x.isComplex()) {
        if (x.type() == ValueType::SINGLE)
            return createLike(x, ValueType::SINGLE, mr);
        if (x.isScalar())
            return Value::scalar(0.0, mr);
        return createLike(x, ValueType::DOUBLE, mr);
    }
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        auto r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0u)
            return r;
        keel::vmath::imag<keel::c32>(x.complexSingleData(), r.singleDataMut(), n);
        return r;
    }
    if (x.isScalar())
        return Value::scalar(x.toComplex().imag(), mr);
    auto r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    if (r.numel() > 0u)
        keel::vmath::imag<keel::c64>(x.complexData(), r.doubleDataMut(), r.numel());
    return r;
}

Value conj(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (!x.isComplex())
        return x;
    return vmath_detail::dispatchComplexBatch(
        x, hint,
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::conj(in, out, n); },
        [](const keel::c64 &c) { return keel::conj(c); },
        mr);
}

Value angle(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isComplex()) {
        if (x.type() == ValueType::COMPLEX_SINGLE) {
            auto r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
            const keel::usize n = r.numel();
            if (n == 0u)
                return r;
            keel::vmath::arg<keel::c32>(x.complexSingleData(), r.singleDataMut(), n);
            return r;
        }
        if (x.isScalar())
            return Value::scalar(keel::arg(x.toComplex()), mr);
        auto r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (r.numel() > 0u)
            keel::vmath::arg<keel::c64>(x.complexData(), r.doubleDataMut(), r.numel());
        return r;
    }
    if (x.type() == ValueType::SINGLE) {
        auto r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        const keel::usize n = r.numel();
        const keel::f32 *src = x.singleData();
        keel::f32 *dst = r.singleDataMut();
        for (keel::usize i = 0; i < n; ++i)
            dst[i] = keel::atan2(0.0f, src[i]);
        return r;
    }
    if (x.type() == ValueType::DOUBLE && !x.isScalar()) {
        auto r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        const keel::usize n = r.numel();
        const keel::f64 *src = x.doubleData();
        keel::f64 *dst = r.doubleDataMut();
        for (keel::usize i = 0; i < n; ++i)
            dst[i] = keel::atan2(0.0, src[i]);
        return r;
    }
    return unaryDouble(x, [](keel::f64 v) { return keel::atan2(0.0, v); }, mr);
}

Value real(const Value &x, keel::Allocator *mr)  { return real(x, nullptr, mr); }
Value imag(const Value &x, keel::Allocator *mr)  { return imag(x, nullptr, mr); }
Value conj(const Value &x, keel::Allocator *mr)  { return conj(x, nullptr, mr); }
Value angle(const Value &x, keel::Allocator *mr) { return angle(x, nullptr, mr); }

Value complex(const Value &re, keel::Allocator *mr)
{
    if (re.isComplex())
        return re;
    const bool outSingle = (re.type() == ValueType::SINGLE);
    if (re.isScalar() && !outSingle)
        return Value::complexScalar(re.toScalar(), 0.0, mr);
    const keel::usize n = re.numel();
    if (outSingle) {
        if (n == 0u)
            return createLike(re, ValueType::COMPLEX_SINGLE, mr);
        auto r = createLikeUninit(re, ValueType::COMPLEX_SINGLE, mr);
        keel::vmath::pack_complex_strided<keel::f32>(
            re.singleData(), 1u, nullptr, 0u, r.complexSingleDataMut(), n);
        return r;
    }
    if (n == 0u)
        return createLike(re, ValueType::COMPLEX, mr);
    auto r = createLikeUninit(re, ValueType::COMPLEX, mr);
    keel::c64 *dst = r.complexDataMut();
    if (re.type() == ValueType::DOUBLE) {
        keel::vmath::pack_complex_strided<keel::f64>(
            re.doubleData(), 1u, nullptr, 0u, dst, n);
        return r;
    }
    re.copyAsComplex({dst, n});
    return r;
}

Value complex(const Value &re, const Value &im, keel::Allocator *mr)
{
    if (im.isUnset())
        return complex(re, mr);
    const bool outSingle = (re.type() == ValueType::SINGLE || re.type() == ValueType::COMPLEX_SINGLE ||
                            im.type() == ValueType::SINGLE || im.type() == ValueType::COMPLEX_SINGLE);
    if (re.isScalar() && im.isScalar()) {
        if (outSingle)
            return Value::complexSingleScalar(keel::as<keel::f32>(re.toScalar()),
                                              keel::as<keel::f32>(im.toScalar()), mr);
        return Value::complexScalar(re.toScalar(), im.toScalar(), mr);
    }
    const Value &shape = re.isScalar() ? im : re;
    if (!re.isScalar() && !im.isScalar() && re.dims() != im.dims())
        throw Error("complex: real and imaginary parts must have matching dimensions",
                     0, 0, "complex", "", "numkit:complex:dimagree");
    const keel::usize n = shape.numel();
    const bool reSc = re.isScalar();
    const bool imSc = im.isScalar();
    if (outSingle) {
        if (n == 0u)
            return createLike(shape, ValueType::COMPLEX_SINGLE, mr);
        auto r = createLikeUninit(shape, ValueType::COMPLEX_SINGLE, mr);
        keel::c32 *dst = r.complexSingleDataMut();
        const keel::f32 reS = reSc ? keel::as<keel::f32>(re.toScalar()) : 0.0f;
        const keel::f32 imS = imSc ? keel::as<keel::f32>(im.toScalar()) : 0.0f;
        if ((re.type() == ValueType::SINGLE || reSc) && (im.type() == ValueType::SINGLE || imSc)) {
            keel::vmath::pack_complex_strided<keel::f32>(
                reSc ? &reS : re.singleData(), reSc ? 0u : 1u,
                imSc ? &imS : im.singleData(), imSc ? 0u : 1u,
                dst, n);
            return r;
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> rev = reSc ? keel::ArrayRef<keel::f64>{} : re.viewDouble(scratch);
        const keel::ArrayRef<keel::f64> imv = imSc ? keel::ArrayRef<keel::f64>{} : im.viewDouble(scratch);
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f32 r0 = reSc ? reS : keel::as<keel::f32>(rev[i]);
            const keel::f32 i0 = imSc ? imS : keel::as<keel::f32>(imv[i]);
            dst[i] = keel::c32(r0, i0);
        }
        return r;
    }
    if (n == 0u)
        return createLike(shape, ValueType::COMPLEX, mr);
    auto r = createLikeUninit(shape, ValueType::COMPLEX, mr);
    keel::c64 *dst = r.complexDataMut();
    const keel::f64 reS = reSc ? re.toScalar() : 0.0;
    const keel::f64 imS = imSc ? im.toScalar() : 0.0;
    if ((re.type() == ValueType::DOUBLE || reSc) && (im.type() == ValueType::DOUBLE || imSc)) {
        keel::vmath::pack_complex_strided<keel::f64>(
            reSc ? &reS : re.doubleData(), reSc ? 0u : 1u,
            imSc ? &imS : im.doubleData(), imSc ? 0u : 1u,
            dst, n);
        return r;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> rev = reSc ? keel::ArrayRef<keel::f64>{} : re.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> imv = imSc ? keel::ArrayRef<keel::f64>{} : im.viewDouble(scratch);
    for (keel::usize i = 0u; i < n; ++i)
        dst[i] = keel::c64(reSc ? reS : rev[i], imSc ? imS : imv[i]);
    return r;
}

Value isreal(const Value &x, keel::Allocator *mr)
{
    return Value::scalar(!x.isComplex() ? 1.0 : 0.0, mr);
}

Value unwrap(const Value &p, keel::f64 tol, keel::i32 /*dim*/, keel::Allocator *mr)
{
    if (p.isEmpty())
        return p;

    Value out = p;
    if (out.type() != ValueType::DOUBLE)
        out = sys::toDoubleArray(p, mr);
    else
        out = Value(p);

    keel::f64 *data = out.doubleDataMut();
    const keel::usize n = out.numel();
    if (n <= 1)
        return out;

    keel::f64 dp_corr = 0.0;

    for (keel::usize i = 1; i < n; ++i) {
        keel::f64 d = data[i] - data[i - 1];
        if (d > tol) {
            keel::f64 jumps = keel::floor((d + tol) / keel::kTau);
            dp_corr -= jumps * keel::kTau;
        } else if (d < -tol) {
            keel::f64 jumps = keel::floor((-d + tol) / keel::kTau);
            dp_corr += jumps * keel::kTau;
        }
        data[i] += dp_corr;
    }

    return out;
}

} // namespace numkit::builtin
