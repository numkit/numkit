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
#include <numkit/sys/parallel_for.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <numkit/builtin/unary_hint.hpp>
#include "vmath_dispatch.hpp"

namespace numkit::builtin {

Value real(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (!x.isComplex())
        return x;
    if (x.isSingleComplex()) {
        auto r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0)
            return r;
        keel::vmath::real_to_f32(x.complexData(), r.singleDataMut(), n);
        return r;
    }
    if (x.isScalar())
        return Value::scalar(x.toComplex().real(), mr);
    auto r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    if (r.numel() > 0)
        keel::vmath::real(x.complexData(), r.doubleDataMut(), r.numel());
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
    if (x.isSingleComplex()) {
        auto r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0)
            return r;
        keel::f32 *dst = r.singleDataMut();
        const keel::c64 *src = x.complexData();
        numkit::detail::parallel_for(n, vmath_detail::kCxParallelThreshold, [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i)
                dst[i] = keel::as<keel::f32>(src[i].imag());
        });
        return r;
    }
    if (x.isScalar())
        return Value::scalar(x.toComplex().imag(), mr);
    auto r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    if (r.numel() > 0)
        keel::vmath::imag(x.complexData(), r.doubleDataMut(), r.numel());
    return r;
}

Value conj(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (!x.isComplex())
        return x;
    return vmath_detail::dispatchComplexBatch(
        x, hint,
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::conj(in, out, n); },
        [](const keel::c64 &c) { return keel::conj(c); },
        mr);
}

Value angle(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isComplex()) {
        if (x.isSingleComplex()) {
            auto r = vmath_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
            const keel::usize n = r.numel();
            if (n == 0)
                return r;
            const keel::c64 *src = x.complexData();
            keel::f32 *dst = r.singleDataMut();
            numkit::detail::parallel_for(n, vmath_detail::kCxParallelThreshold, [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    dst[i] = keel::as<keel::f32>(keel::arg(src[i]));
            });
            return r;
        }
        if (x.isScalar())
            return Value::scalar(keel::arg(x.toComplex()), mr);
        auto r = vmath_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (r.numel() > 0)
            keel::vmath::arg(x.complexData(), r.doubleDataMut(), r.numel());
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
    if (n == 0) {
        auto r = createLike(re, ValueType::COMPLEX, mr);
        if (outSingle) r.setSingleComplex(true);
        return r;
    }
    auto r = createLikeUninit(re, ValueType::COMPLEX, mr);
    if (outSingle)
        r.setSingleComplex(true);
    keel::c64 *dst = r.complexDataMut();
    if (re.type() == ValueType::DOUBLE) {
        const keel::f64 *src = re.doubleData();
        numkit::detail::parallel_for(n, vmath_detail::kCxParallelThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    dst[i] = keel::c64(src[i], 0.0);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return r;
    }
    if (re.type() == ValueType::SINGLE) {
        const keel::f32 *src = re.singleData();
        numkit::detail::parallel_for(n, vmath_detail::kCxParallelThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    dst[i] = keel::c64(keel::as<keel::f64>(src[i]), 0.0);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return r;
    }
    re.copyAsComplex({dst, n});
    return r;
}

Value complex(const Value &re, const Value &im, keel::Allocator *mr)
{
    if (im.isUnset())
        return complex(re, mr);
    const bool outSingle = (re.type() == ValueType::SINGLE || re.isSingleComplex() ||
                            im.type() == ValueType::SINGLE || im.isSingleComplex());
    if (re.isScalar() && im.isScalar() && !outSingle)
        return Value::complexScalar(re.toScalar(), im.toScalar(), mr);
    const Value &shape = re.isScalar() ? im : re;
    if (!re.isScalar() && !im.isScalar() && re.dims() != im.dims())
        throw Error("complex: real and imaginary parts must have matching dimensions",
                     0, 0, "complex", "", "numkit:complex:dimagree");
    const keel::usize n = shape.numel();
    if (n == 0) {
        auto r = createLike(shape, ValueType::COMPLEX, mr);
        if (outSingle)
            r.setSingleComplex(true);
        return r;
    }
    auto r = createLikeUninit(shape, ValueType::COMPLEX, mr);
    if (outSingle)
        r.setSingleComplex(true);
    keel::c64 *dst = r.complexDataMut();
    const bool reSc = re.isScalar();
    const bool imSc = im.isScalar();
    const keel::f64 reS = reSc ? (outSingle ? keel::as<keel::f64>(keel::as<keel::f32>(re.toScalar())) : re.toScalar()) : 0.0;
    const keel::f64 imS = imSc ? (outSingle ? keel::as<keel::f64>(keel::as<keel::f32>(im.toScalar())) : im.toScalar()) : 0.0;

    if ((re.type() == ValueType::DOUBLE || reSc) && (im.type() == ValueType::DOUBLE || imSc) && !outSingle) {
        const keel::f64 *rp = reSc ? nullptr : re.doubleData();
        const keel::f64 *ip = imSc ? nullptr : im.doubleData();
        numkit::detail::parallel_for(n, vmath_detail::kCxParallelThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    dst[i] = keel::c64(reSc ? reS : rp[i], imSc ? imS : ip[i]);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return r;
    }
    if ((re.type() == ValueType::SINGLE || reSc) && (im.type() == ValueType::SINGLE || imSc) && outSingle) {
        const keel::f32 *rp = reSc ? nullptr : re.singleData();
        const keel::f32 *ip = imSc ? nullptr : im.singleData();
        numkit::detail::parallel_for(n, vmath_detail::kCxParallelThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    dst[i] = keel::c64(reSc ? reS : keel::as<keel::f64>(rp[i]),
                                       imSc ? imS : keel::as<keel::f64>(ip[i]));
            },
            numkit::detail::kElementwiseMaxWorkers);
        return r;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> rev = reSc ? keel::ArrayRef<keel::f64>{} : re.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> imv = imSc ? keel::ArrayRef<keel::f64>{} : im.viewDouble(scratch);
    for (keel::usize i = 0; i < n; ++i) {
        keel::f64 r0 = reSc ? reS : rev[i];
        keel::f64 i0 = imSc ? imS : imv[i];
        if (outSingle) {
            r0 = keel::as<keel::f64>(keel::as<keel::f32>(r0));
            i0 = keel::as<keel::f64>(keel::as<keel::f32>(i0));
        }
        dst[i] = keel::c64(r0, i0);
    }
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
