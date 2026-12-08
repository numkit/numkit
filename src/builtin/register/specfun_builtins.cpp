// src/bundle/src/register/builtin/builtin_specfun.cpp

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/complex.h>
#include <keel/math.h>
#include <numkit/builtin/specfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>

// Each registered adapter in specfun/*_reg.cpp enforces argcheck::checkNargin.
namespace numkit::builtin::detail {

void builtin_airy(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_besselh(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_besseli(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_besselj(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_besselk(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bessely(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_beta(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_betainc(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_betaincinv(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_betaln(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ellipj(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ellipke(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_erf(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_erfc(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_erfcinv(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_erfcx(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_erfinv(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_expint(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_factor(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_factorial(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_gamma(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_gammainc(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_gammaincinv(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_gammaln(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_gcd(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isprime(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_lcm(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_legendre(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_nchoosek(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_perms(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_primes(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_psi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);

} // namespace numkit::builtin::detail

namespace numkit::builtin::detail {

namespace {

keel::f64 evalPosCi(keel::f64 ax) {
    constexpr keel::f64 kGamma = keel::kEulerGamma;
    if (ax <= 4.0) {
        keel::f64 ci = kGamma + keel::log(ax);
        keel::f64 p = 1.0;
        for (keel::i32 k = 1; k < 60; ++k) {
            p *= -ax * ax / (keel::as<keel::f64>(2 * k - 1) * keel::as<keel::f64>(2 * k));
            keel::f64 term = p / keel::as<keel::f64>(2 * k);
            ci += term;
            if (keel::abs(term) < 1e-16 * keel::abs(ci)) break;
        }
        return ci;
    }
    keel::c64 z(0.0, ax);
    keel::c64 cf(0.0, 0.0);
    for (keel::i32 k = 120; k >= 1; --k) {
        keel::f64 kk = keel::as<keel::f64>(k);
        cf = keel::c64(-kk * kk, 0.0) / (z + keel::as<keel::f64>(2 * k + 1) + cf);
    }
    keel::c64 h = 1.0 / (z + 1.0 + cf);
    keel::f64 f = -h.imag();
    keel::f64 g = h.real();
    return f * keel::sin(ax) - g * keel::cos(ax);
}

keel::f64 evalLambertW(keel::i32 k, keel::f64 z) {
    if (keel::is_nan(z)) return z;
    const keel::f64 negInvE = -1.0 / keel::exp(1.0);
    if (k == 0) {
        if (z == 0.0) return 0.0;
        if (keel::is_inf(z) && z > 0.0) return z;
        if (z < negInvE) return keel::Limits<keel::f64>::quiet_nan();
        if (keel::abs(z - negInvE) <= 1e-15) return -1.0;
        keel::f64 w;
        if (z < -0.3) {
            keel::f64 p = keel::sqrt(2.0 * (keel::exp(1.0) * z + 1.0));
            w = -1.0 + p - p * p / 3.0;
        } else if (z < 1.0) {
            w = z * (1.0 - z + 1.5 * z * z) / (1.0 + 0.5 * z * z);
        } else {
            keel::f64 lz = keel::log(z);
            w = lz - (lz > 0.0 ? keel::log(lz) : 0.0);
        }
        for (keel::i32 it = 0; it < 50; ++it) {
            keel::f64 ew = keel::exp(w);
            keel::f64 wew = w * ew;
            keel::f64 f = wew - z;
            if (keel::abs(f) <= 1e-15 * (keel::abs(z) + 1.0)) break;
            keel::f64 wp1 = w + 1.0;
            keel::f64 denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
            if (denom == 0.0) break;
            keel::f64 dw = f / denom;
            w -= dw;
            if (keel::abs(dw) <= 1e-15 * keel::abs(w)) break;
        }
        return w;
    }
    if (k == -1) {
        if (z < negInvE || z >= 0.0) return keel::Limits<keel::f64>::quiet_nan();
        if (keel::abs(z - negInvE) <= 1e-15) return -1.0;
        keel::f64 w = (z > -0.2) ? (keel::log(-z) - keel::log(-keel::log(-z)))
                                 : (-1.0 - keel::sqrt(2.0 * (keel::exp(1.0) * z + 1.0)));
        for (keel::i32 it = 0; it < 50; ++it) {
            keel::f64 ew = keel::exp(w);
            keel::f64 f = w * ew - z;
            if (keel::abs(f) <= 1e-15 * (keel::abs(z) + 1.0)) break;
            keel::f64 wp1 = w + 1.0;
            keel::f64 denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
            if (denom == 0.0) break;
            keel::f64 dw = f / denom;
            w -= dw;
            if (keel::abs(dw) <= 1e-15 * keel::abs(w)) break;
        }
        return w;
    }
    return keel::Limits<keel::f64>::quiet_nan();
}

void builtin_heaviside(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                   CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 1, "heaviside");
    keel::Allocator *mr = ctx.engine->allocator();
    const Value &x = args[0];
    Value out = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    const keel::usize n = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < n; ++i) {
        keel::f64 v = xv[i];
        if (keel::is_nan(v)) dst[i] = v;
        else if (v < 0.0)  dst[i] = 0.0;
        else if (v == 0.0) dst[i] = 0.5;
        else               dst[i] = 1.0;
    }
    outs[0] = keel::move(out);
}

void builtin_sinint(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 1, "sinint");
    keel::Allocator *mr = ctx.engine->allocator();
    const Value &x = args[0];
    Value out = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    const keel::usize n = x.numel();
    constexpr keel::f64 kPi2 = keel::kHalfPi;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < n; ++i) {
        keel::f64 v = xv[i];
        if (keel::is_nan(v)) { dst[i] = v; continue; }
        if (keel::is_inf(v)) { dst[i] = (v > 0.0) ? kPi2 : -kPi2; continue; }
        if (v == 0.0) { dst[i] = 0.0; continue; }
        keel::f64 sgn = (v < 0.0) ? -1.0 : 1.0;
        keel::f64 ax = keel::abs(v);
        keel::f64 si = 0.0;
        if (ax <= 4.0) {
            si = ax;
            keel::f64 p = ax;
            for (keel::i32 k = 1; k < 60; ++k) {
                p *= -ax * ax / (keel::as<keel::f64>(2 * k) * keel::as<keel::f64>(2 * k + 1));
                keel::f64 term = p / keel::as<keel::f64>(2 * k + 1);
                si += term;
                if (keel::abs(term) < 1e-16 * keel::abs(si)) break;
            }
        } else {
            keel::c64 z(0.0, ax);
            keel::c64 cf(0.0, 0.0);
            for (keel::i32 k = 120; k >= 1; --k) {
                keel::f64 kk = keel::as<keel::f64>(k);
                cf = keel::c64(-kk * kk, 0.0) / (z + keel::as<keel::f64>(2 * k + 1) + cf);
            }
            keel::c64 h = 1.0 / (z + 1.0 + cf);
            keel::f64 f = -h.imag();
            keel::f64 g = h.real();
            si = kPi2 - f * keel::cos(ax) - g * keel::sin(ax);
        }
        dst[i] = sgn * si;
    }
    outs[0] = keel::move(out);
}

void builtin_cosint(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 1, "cosint");
    keel::Allocator *mr = ctx.engine->allocator();
    const Value &x = args[0];
    const keel::usize n = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    bool hasNeg = false;
    for (keel::usize i = 0; i < n; ++i) {
        if (xv[i] < 0.0) { hasNeg = true; break; }
    }
    constexpr keel::f64 kPi = keel::kPi;
    if (!hasNeg) {
        Value out = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0; i < n; ++i) {
            keel::f64 v = xv[i];
            if (keel::is_nan(v)) dst[i] = v;
            else if (v == 0.0) dst[i] = -keel::Limits<keel::f64>::infinity();
            else if (keel::is_inf(v)) dst[i] = 0.0;
            else dst[i] = evalPosCi(v);
        }
        outs[0] = keel::move(out);
    } else {
        Value out = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::COMPLEX, mr);
        auto *dst = out.complexDataMut();
        for (keel::usize i = 0; i < n; ++i) {
            keel::f64 v = xv[i];
            if (keel::is_nan(v)) dst[i] = {v, v};
            else if (v == 0.0) dst[i] = {-keel::Limits<keel::f64>::infinity(), 0.0};
            else if (keel::is_inf(v)) dst[i] = {0.0, (v < 0.0) ? kPi : 0.0};
            else dst[i] = {evalPosCi(keel::abs(v)), (v < 0.0) ? kPi : 0.0};
        }
        outs[0] = keel::move(out);
    }
}

void builtin_lambertw(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                  CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 2, "lambertw");
    auto *mr = ctx.engine->allocator();
    keel::i32 branch = 0;
    const Value &x = (args.size() == 2) ? args[1] : args[0];
    if (args.size() == 2)
        branch = argcheck::expectedInteger(
            argcheck::expectedReal(args[0], 1, "k", "lambertw"), 1, "k", "lambertw");
    if (!x.isNumeric() && !x.isLogical())
        throw Error("lambertw: input X must be numeric",
                    0, 0, "lambertw", "", "numkit:lambertw:invalidInput");
    const keel::usize n = x.numel();
    if (n == 1 && !x.isComplex()) {
        outs[0] = Value::scalar(evalLambertW(branch, x.toScalar()), mr);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    if (n == 1) {
        outs[0] = Value::scalar(evalLambertW(branch, xv[0]), mr);
        return;
    }
    Value out = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0; i < n; ++i)
        dst[i] = evalLambertW(branch, xv[i]);
    outs[0] = keel::move(out);
}

void builtin_debug_noop(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs,
                    CallContext &) {
    outs[0] = Value();
}

} // namespace

void register_specfun(Engine &engine) {
    engine.registerFunction("airy",        &::numkit::builtin::detail::builtin_airy);
    engine.registerFunction("besselh",     &::numkit::builtin::detail::builtin_besselh);
    engine.registerFunction("besseli",     &::numkit::builtin::detail::builtin_besseli);
    engine.registerFunction("besselj",     &::numkit::builtin::detail::builtin_besselj);
    engine.registerFunction("besselk",     &::numkit::builtin::detail::builtin_besselk);
    engine.registerFunction("bessely",     &::numkit::builtin::detail::builtin_bessely);
    engine.registerFunction("beta",        &::numkit::builtin::detail::builtin_beta);
    engine.registerFunction("betainc",     &::numkit::builtin::detail::builtin_betainc);
    engine.registerFunction("betaincinv",  &::numkit::builtin::detail::builtin_betaincinv);
    engine.registerFunction("betaln",      &::numkit::builtin::detail::builtin_betaln);
    engine.registerFunction("ellipj",      &::numkit::builtin::detail::builtin_ellipj);
    engine.registerFunction("ellipke",     &::numkit::builtin::detail::builtin_ellipke);
    engine.registerFunction("erf",         &::numkit::builtin::detail::builtin_erf);
    engine.registerFunction("erfc",        &::numkit::builtin::detail::builtin_erfc);
    engine.registerFunction("erfcinv",     &::numkit::builtin::detail::builtin_erfcinv);
    engine.registerFunction("erfcx",       &::numkit::builtin::detail::builtin_erfcx);
    engine.registerFunction("erfinv",      &::numkit::builtin::detail::builtin_erfinv);
    engine.registerFunction("expint",      &::numkit::builtin::detail::builtin_expint);
    engine.registerFunction("factor",      &::numkit::builtin::detail::builtin_factor);
    engine.registerFunction("factorial",   &::numkit::builtin::detail::builtin_factorial);
    engine.registerFunction("gamma",       &::numkit::builtin::detail::builtin_gamma);
    engine.registerFunction("gammainc",    &::numkit::builtin::detail::builtin_gammainc);
    engine.registerFunction("gammaincinv", &::numkit::builtin::detail::builtin_gammaincinv);
    engine.registerFunction("gammaln",     &::numkit::builtin::detail::builtin_gammaln);
    engine.registerFunction("gcd",         &::numkit::builtin::detail::builtin_gcd);
    engine.registerFunction("isprime",     &::numkit::builtin::detail::builtin_isprime);
    engine.registerFunction("lcm",         &::numkit::builtin::detail::builtin_lcm);
    engine.registerFunction("legendre",    &::numkit::builtin::detail::builtin_legendre);
    engine.registerFunction("nchoosek",    &::numkit::builtin::detail::builtin_nchoosek);
    engine.registerFunction("perms",       &::numkit::builtin::detail::builtin_perms);
    engine.registerFunction("primes",      &::numkit::builtin::detail::builtin_primes);
    engine.registerFunction("psi",         &::numkit::builtin::detail::builtin_psi);
    engine.registerFunction("heaviside",   &builtin_heaviside);
    engine.registerFunction("sinint",      &builtin_sinint);
    engine.registerFunction("cosint",      &builtin_cosint);
    engine.registerFunction("lambertw",    &builtin_lambertw);
    engine.registerFunction("dbstop",      &builtin_debug_noop);
    engine.registerFunction("dbclear",     &builtin_debug_noop);
    engine.registerFunction("dbstatus",    &builtin_debug_noop);
    engine.registerFunction("dbcont",      &builtin_debug_noop);
    engine.registerFunction("dbquit",      &builtin_debug_noop);
    engine.registerFunction("keyboard",    &builtin_debug_noop);
}

} // namespace numkit::builtin::detail
