// src/builtin/elfun/trigonometry.cpp
//
// Unified trigonometric, hyperbolic, degree, pi-scaled, reciprocal, angle
// wrapping, and coordinate-transform implementations backed by keel::vmath.

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <numkit/builtin/elfun.hpp>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/format.h>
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

inline bool inUnitDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || (v >= -1.0 && v <= 1.0);
}

inline bool inGeOneDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || (v >= 1.0);
}

}

// ── Primary Radian Trigonometry ─────────────────────────────────────────────

Value sin(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sin(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sin(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::sin(in, out, n); },
        [](keel::f64 v) { return keel::sin(v); },
        [](const keel::c64 &c) { return keel::sin(c); },
        mr);
}

Value cos(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cos(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cos(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::cos(in, out, n); },
        [](keel::f64 v) { return keel::cos(v); },
        [](const keel::c64 &c) { return keel::cos(c); },
        mr);
}

Value tan(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::tan(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::tan(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::tan(in, out, n); },
        [](keel::f64 v) { return keel::tan(v); },
        [](const keel::c64 &c) { return keel::tan(c); },
        mr);
}

Value asin(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asin(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asin(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asin(in, out, n); },
        inUnitDomain,
        [](keel::f64 v) { return keel::asin(v); },
        vmath_detail::asinRealToComplex,
        [](const keel::c64 &c) { return keel::asin(c); },
        mr);
}

Value acos(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acos(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acos(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acos(in, out, n); },
        inUnitDomain,
        [](keel::f64 v) { return keel::acos(v); },
        vmath_detail::acosRealToComplex,
        [](const keel::c64 &c) { return keel::acos(c); },
        mr);
}

Value atan(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::atan(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::atan(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::atan(in, out, n); },
        [](keel::f64 v) { return keel::atan(v); },
        [](const keel::c64 &c) { return keel::atan(c); },
        mr);
}

Value atan2(const Value &y, const Value &x, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealBinarySameOrBroadcast(
        y, x,
        [](const keel::f32 *yy, const keel::f32 *xx, keel::f32 *out, keel::usize n) {
            keel::vmath::atan2(yy, xx, out, n);
        },
        [](const keel::f64 *yy, const keel::f64 *xx, keel::f64 *out, keel::usize n) {
            keel::vmath::atan2(yy, xx, out, n);
        },
        [](keel::f64 yy, keel::f64 xx) { return keel::atan2(yy, xx); },
        mr);
}

Value hypot(const Value &a, const Value &b, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealBinarySameOrBroadcast(
        a, b,
        [](const keel::f32 *aa, const keel::f32 *bb, keel::f32 *out, keel::usize n) {
            keel::vmath::hypot(aa, bb, out, n);
        },
        [](const keel::f64 *aa, const keel::f64 *bb, keel::f64 *out, keel::usize n) {
            keel::vmath::hypot(aa, bb, out, n);
        },
        [](keel::f64 aa, keel::f64 bb) { return keel::hypot(aa, bb); },
        mr);
}

// ── Hyperbolic Functions ────────────────────────────────────────────────────

Value sinh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sinh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sinh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::sinh(in, out, n); },
        [](keel::f64 v) { return keel::sinh(v); },
        [](const keel::c64 &c) { return keel::sinh(c); },
        mr);
}

Value cosh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cosh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cosh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::cosh(in, out, n); },
        [](keel::f64 v) { return keel::cosh(v); },
        [](const keel::c64 &c) { return keel::cosh(c); },
        mr);
}

Value tanh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::tanh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::tanh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::tanh(in, out, n); },
        [](keel::f64 v) { return keel::tanh(v); },
        [](const keel::c64 &c) { return keel::tanh(c); },
        mr);
}

Value asinh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::asinh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::asinh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asinh(in, out, n); },
        [](keel::f64 v) { return keel::asinh(v); },
        [](const keel::c64 &c) { return keel::asinh(c); },
        mr);
}

Value acosh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acosh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acosh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acosh(in, out, n); },
        inGeOneDomain,
        [](keel::f64 v) { return keel::acosh(v); },
        vmath_detail::acoshRealToComplex,
        [](const keel::c64 &c) { return keel::acosh(c); },
        mr);
}

Value atanh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_atanh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_atanh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::atanh(in, out, n); },
        inUnitDomain,
        [](keel::f64 v) { return keel::atanh(v); },
        vmath_detail::atanhRealToComplex,
        [](const keel::c64 &c) { return keel::atanh(c); },
        mr);
}

// ── Degree & Pi-Scaled Trigonometry ─────────────────────────────────────────

Value sind(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sind(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sind(in, out, n); },
        [](keel::f64 v) { return keel::sind(v); },
        [](const keel::c64 &c) { return keel::sin(c * keel::deg_to_rad(1.0)); },
        mr);
}

Value cosd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cosd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cosd(in, out, n); },
        [](keel::f64 v) { return keel::cosd(v); },
        [](const keel::c64 &c) { return keel::cos(c * keel::deg_to_rad(1.0)); },
        mr);
}

Value tand(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::tand(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::tand(in, out, n); },
        [](keel::f64 v) { return keel::tand(v); },
        [](const keel::c64 &c) { return keel::tan(c * keel::deg_to_rad(1.0)); },
        mr);
}

Value asind(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::asind(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::asind(in, out, n); },
        [](keel::f64 v) { return keel::asind(v); },
        [](const keel::c64 &c) { return keel::asin(c) * keel::rad_to_deg(1.0); },
        mr);
}

Value acosd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acosd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acosd(in, out, n); },
        [](keel::f64 v) { return keel::acosd(v); },
        [](const keel::c64 &c) { return keel::acos(c) * keel::rad_to_deg(1.0); },
        mr);
}

Value atand(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::atand(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::atand(in, out, n); },
        [](keel::f64 v) { return keel::atand(v); },
        [](const keel::c64 &c) { return keel::atan(c) * keel::rad_to_deg(1.0); },
        mr);
}

Value atan2d(const Value &y, const Value &x, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealBinarySameOrBroadcast(
        y, x,
        [](const keel::f32 *yy, const keel::f32 *xx, keel::f32 *out, keel::usize n) {
            keel::vmath::atan2d(yy, xx, out, n);
        },
        [](const keel::f64 *yy, const keel::f64 *xx, keel::f64 *out, keel::usize n) {
            keel::vmath::atan2d(yy, xx, out, n);
        },
        [](keel::f64 yy, keel::f64 xx) { return keel::atan2d(yy, xx); },
        mr);
}

Value sinpi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sinpi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sinpi(in, out, n); },
        [](keel::f64 v) { return keel::sinpi(v); },
        [](const keel::c64 &c) { return keel::sin(keel::kPi * c); },
        mr);
}

Value cospi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cospi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cospi(in, out, n); },
        [](keel::f64 v) { return keel::cospi(v); },
        [](const keel::c64 &c) { return keel::cos(keel::kPi * c); },
        mr);
}


#define NUMKIT_DEFINE_UNARY_FORWARDER(fn) \
    Value fn(const Value &x, keel::Allocator *mr) { return fn(x, nullptr, mr); }
NUMKIT_DEFINE_UNARY_FORWARDER(sin)
NUMKIT_DEFINE_UNARY_FORWARDER(cos)
NUMKIT_DEFINE_UNARY_FORWARDER(tan)
NUMKIT_DEFINE_UNARY_FORWARDER(asin)
NUMKIT_DEFINE_UNARY_FORWARDER(acos)
NUMKIT_DEFINE_UNARY_FORWARDER(atan)
NUMKIT_DEFINE_UNARY_FORWARDER(sinh)
NUMKIT_DEFINE_UNARY_FORWARDER(cosh)
NUMKIT_DEFINE_UNARY_FORWARDER(tanh)
NUMKIT_DEFINE_UNARY_FORWARDER(asinh)
NUMKIT_DEFINE_UNARY_FORWARDER(acosh)
NUMKIT_DEFINE_UNARY_FORWARDER(atanh)
NUMKIT_DEFINE_UNARY_FORWARDER(sind)
NUMKIT_DEFINE_UNARY_FORWARDER(cosd)
NUMKIT_DEFINE_UNARY_FORWARDER(tand)
NUMKIT_DEFINE_UNARY_FORWARDER(asind)
NUMKIT_DEFINE_UNARY_FORWARDER(acosd)
NUMKIT_DEFINE_UNARY_FORWARDER(atand)
NUMKIT_DEFINE_UNARY_FORWARDER(sinpi)
NUMKIT_DEFINE_UNARY_FORWARDER(cospi)
#undef NUMKIT_DEFINE_UNARY_FORWARDER
} // namespace numkit::builtin
