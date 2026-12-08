// toolboxes/signal/src/math/special/builtin_special.cpp
//
// CallContext register half of math/special/special.cpp (Phase 2b compute/register split).
// Engine-coupled glue: marshals CallContext args/outs into the engine-free
// compute API declared in the headers below. See project_layering_refactor.
#include <keel/core.h>
#include <keel/arena.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <numkit/core/engine.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/builtin/detail/elfun/_unary_hint.hpp>
#include <numkit/builtin/specfun.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/error.hpp>


namespace numkit::builtin {
using namespace numkit::builtin;  // C4c localized (umbrella removed)

namespace detail {

#define NUMKIT_UNARY_ADAPTER(name, fn)                                              \
    void builtin_##name(keel::ArrayRef<Value> args, keel::usize /*nargout*/,                \
                    keel::MutArrayRef<Value> outs, CallContext &ctx)                        \
    {                                                                            \
        if (args.empty())                                                        \
            throw Error(#name ": requires 1 argument",                          \
                         0, 0, #name, "", "numkit:" #name ":nargin");                 \
        outs[0] = fn(args[0], ctx.engine->allocator());                          \
    }

#define NUMKIT_UNARY_ADAPTER_HINT(name, fn)                                         \
    void builtin_##name(keel::ArrayRef<Value> args, keel::usize /*nargout*/,                \
                    keel::MutArrayRef<Value> outs, CallContext &ctx)                        \
    {                                                                            \
        if (args.empty())                                                        \
            throw Error(#name ": requires 1 argument",                          \
                         0, 0, #name, "", "numkit:" #name ":nargin");                 \
        outs[0] = fn(args[0], &outs[0], ctx.engine->allocator());                \
    }

NUMKIT_UNARY_ADAPTER_HINT(gamma,   gamma)
NUMKIT_UNARY_ADAPTER_HINT(gammaln, gammaln)
NUMKIT_UNARY_ADAPTER_HINT(erf,     erf)
NUMKIT_UNARY_ADAPTER_HINT(erfc,    erfc)
NUMKIT_UNARY_ADAPTER(erfinv,  erfinv)
NUMKIT_UNARY_ADAPTER(erfcinv, erfcinv)
NUMKIT_UNARY_ADAPTER_HINT(erfcx,   erfcx)
NUMKIT_UNARY_ADAPTER(expint,  expint)

#undef NUMKIT_UNARY_ADAPTER_HINT
#undef NUMKIT_UNARY_ADAPTER

namespace {

keel::f64 polygammaScalar(keel::i32 k, keel::f64 x)
{
    if (keel::is_nan(x)) return x;
    if (x <= 0.0 && x == keel::floor(x)) {
        return (k % 2 == 1) ? keel::Limits<keel::f64>::infinity()
                            : -keel::Limits<keel::f64>::infinity();
    }
    keel::f64 factK = 1.0;
    for (keel::i32 i = 2; i <= k; ++i) factK *= keel::as<keel::f64>(i);
    const keel::f64 sign = (k % 2 == 1) ? 1.0 : -1.0;

    keel::f64 r = 0.0;
    keel::f64 y = x;
    while (y < 12.0) {
        r += sign * factK / keel::pow(y, k + 1);
        y += 1.0;
    }
    const keel::f64 invY = 1.0 / y;
    const keel::f64 invY2 = invY * invY;
    const keel::f64 yk = keel::pow(invY, k);
    const keel::f64 factKm1 = factK / keel::as<keel::f64>(k);

    // Bernoulli numbers B_2..B_10
    static constexpr keel::f64 B[5] = {
        1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0, 5.0 / 66.0
    };
    keel::f64 series = factKm1 + 0.5 * factK * invY;
    keel::f64 powY2 = invY2;
    keel::f64 binomNum = factKm1; // (2m + k - 1)! / (2m)! starts at (k - 1)! for m = 0
    for (keel::i32 m = 1; m <= 5; ++m) {
        const keel::i32 twoM = 2 * m;
        binomNum *= keel::as<keel::f64>((twoM + k - 2) * (twoM + k - 1))
                  / keel::as<keel::f64>((twoM - 1) * twoM);
        series += B[m - 1] * binomNum * powY2;
        powY2 *= invY2;
    }
    return r + sign * yk * series;
}

} // namespace

void builtin_psi(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "psi");
    auto *mr = ctx.engine->allocator();
    if (args.size() == 1) {
        outs[0] = psi(args[0], mr);
        return;
    }
    const keel::f64 kv = argcheck::expectedReal(args[0], 1, "k", "psi");
    argcheck::expectedInteger(kv, 1, "k", "psi");
    argcheck::expectedNonNegative(kv, 1, "k", "psi");
    const keel::i32 k = keel::as<keel::i32>(kv);
    if (k == 0) {
        outs[0] = psi(args[1], mr);
        return;
    }
    const Value &X = args[1];
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = X.viewDouble(scratch);
    Value out = ops::createLike(X, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < xv.size(); ++i)
        od[i] = polygammaScalar(k, xv[i]);
    if (X.type() == ValueType::SINGLE) {
        Value sOut = ops::createLike(X, ValueType::SINGLE, mr);
        keel::f32 *sd = sOut.singleDataMut();
        for (keel::usize i = 0; i < X.numel(); ++i)
            sd[i] = keel::as<keel::f32>(od[i]);
        outs[0] = keel::move(sOut);
    } else {
        outs[0] = keel::move(out);
    }
}

void builtin_beta(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
              CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "beta");
    argcheck::checkNargin(args.size(), 2, 2, "beta");
    outs[0] = beta(args[0], args[1], ctx.engine->allocator());
}

void builtin_betaln(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
                CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "betaln");
    argcheck::checkNargin(args.size(), 2, 2, "betaln");
    outs[0] = betaln(args[0], args[1], ctx.engine->allocator());
}

void builtin_gammainc(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "gammainc");
    argcheck::checkNargin(args.size(), 2, 3, "gammainc");
    outs[0] = gammainc(args[0], args[1], ctx.engine->allocator());
}

void builtin_betainc(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "betainc");
    argcheck::checkNargin(args.size(), 3, 4, "betainc");
    outs[0] = betainc(args[0], args[1], args[2], ctx.engine->allocator());
}

void builtin_legendre(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "legendre");
    argcheck::checkNargin(args.size(), 2, 3, "legendre");
    const keel::f64 nv = argcheck::expectedReal(args[0], 1, "n", "legendre");
    argcheck::expectedInteger(nv, 1, "n", "legendre");
    argcheck::expectedNonNegative(nv, 1, "n", "legendre");
    const keel::i32 n = keel::as<keel::i32>(nv);
    outs[0] = legendre(n, args[1], ctx.engine->allocator());
}

#define NUMKIT_BESSEL_REG(name)                                                       \
    void builtin_##name(keel::ArrayRef<Value> args, keel::usize /*nargout*/,                  \
                    keel::MutArrayRef<Value> outs, CallContext &ctx)                          \
    {                                                                              \
        if (args.size() < 2)                                                       \
            throw Error(#name ": requires (nu, x)",                              \
                         0, 0, #name, "", "numkit:" #name ":nargin");                  \
        outs[0] = name(args[0], args[1], ctx.engine->allocator());                \
    }

NUMKIT_BESSEL_REG(besselj)
NUMKIT_BESSEL_REG(bessely)
NUMKIT_BESSEL_REG(besseli)
NUMKIT_BESSEL_REG(besselk)

#undef NUMKIT_BESSEL_REG

void builtin_besselh(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "besselh");
    argcheck::checkNargin(args.size(), 2, 4, "besselh");
    auto *mr = ctx.engine->allocator();
    if (args.size() == 2) {
        // 2-arg form defaults to k = 1.
        outs[0] = besselh(args[0], 1, args[1], mr);
        return;
    }
    const keel::i32 k = argcheck::expectedInteger(
        argcheck::expectedReal(args[1], 2, "k", "besselh"), 2, "k", "besselh");
    outs[0] = besselh(args[0], k, args[2], mr);
}

void builtin_ellipke(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "ellipke");
    auto res = ellipke(args[0], ctx.engine->allocator());
    outs[0] = keel::move(res.K);
    if (nargout > 1) outs[1] = keel::move(res.E);
}

void builtin_airy(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
              CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "airy");
    auto *mr = ctx.engine->allocator();
    if (args.size() == 1) {
        outs[0] = airy(0, args[0], mr);  // default Ai
        return;
    }
    keel::i32 k = argcheck::expectedOneOf(
        argcheck::expectedReal(args[0], 1, "k", "airy"), {0, 1, 2, 3}, 1, "k", "airy");
    outs[0] = airy(k, args[1], mr);
}

void builtin_gammaincinv(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                     CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "gammaincinv");
    argcheck::checkNargin(args.size(), 2, 3, "gammaincinv");
    outs[0] = gammaincinv(args[0], args[1], ctx.engine->allocator());
}

void builtin_betaincinv(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                    CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "betaincinv");
    argcheck::checkNargin(args.size(), 3, 4, "betaincinv");
    outs[0] = betaincinv(args[0], args[1], args[2], ctx.engine->allocator());
}

void builtin_ellipj(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "ellipj");
    argcheck::checkNargin(args.size(), 2, 3, "ellipj");
    auto r = ellipj(args[0], args[1], ctx.engine->allocator());
    outs[0] = keel::move(r.sn);
    if (nargout > 1) outs[1] = keel::move(r.cn);
    if (nargout > 2) outs[2] = keel::move(r.dn);
}

} // namespace detail

} // namespace numkit::builtin
