// src/builtin/register/builtin_math_trigonometry.cpp

#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/builtin/unary_hint.hpp>
#include <numkit/builtin/elfun.hpp>
#include <numkit/core/engine.hpp>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

#define NUMKIT_UNARY_ADAPTER_HINT(name, fn)                                         \
    void builtin_##name(keel::ArrayRef<Value> args, keel::usize /*nargout*/,            \
                    keel::MutArrayRef<Value> outs, CallContext &ctx)                \
    {                                                                               \
        if (args.empty())                                                           \
            throw Error(#name ": requires 1 argument",                              \
                         0, 0, #name, "", "numkit:" #name ":nargin");               \
        outs[0] = fn(args[0], &outs[0], ctx.engine->allocator());                   \
    }

NUMKIT_UNARY_ADAPTER_HINT(tan,   tan)
NUMKIT_UNARY_ADAPTER_HINT(asin,  asin)
NUMKIT_UNARY_ADAPTER_HINT(acos,  acos)
NUMKIT_UNARY_ADAPTER_HINT(atan,  atan)

NUMKIT_UNARY_ADAPTER_HINT(sinh,  sinh)
NUMKIT_UNARY_ADAPTER_HINT(cosh,  cosh)
NUMKIT_UNARY_ADAPTER_HINT(tanh,  tanh)
NUMKIT_UNARY_ADAPTER_HINT(asinh, asinh)
NUMKIT_UNARY_ADAPTER_HINT(acosh, acosh)
NUMKIT_UNARY_ADAPTER_HINT(atanh, atanh)

NUMKIT_UNARY_ADAPTER_HINT(sind,  sind)
NUMKIT_UNARY_ADAPTER_HINT(cosd,  cosd)
NUMKIT_UNARY_ADAPTER_HINT(tand,  tand)
NUMKIT_UNARY_ADAPTER_HINT(asind, asind)
NUMKIT_UNARY_ADAPTER_HINT(acosd, acosd)
NUMKIT_UNARY_ADAPTER_HINT(atand, atand)

NUMKIT_UNARY_ADAPTER_HINT(sinpi, sinpi)
NUMKIT_UNARY_ADAPTER_HINT(cospi, cospi)

NUMKIT_UNARY_ADAPTER_HINT(sec,   sec)
NUMKIT_UNARY_ADAPTER_HINT(csc,   csc)
NUMKIT_UNARY_ADAPTER_HINT(cot,   cot)
NUMKIT_UNARY_ADAPTER_HINT(sech,  sech)
NUMKIT_UNARY_ADAPTER_HINT(csch,  csch)
NUMKIT_UNARY_ADAPTER_HINT(coth,  coth)
NUMKIT_UNARY_ADAPTER_HINT(secd,  secd)
NUMKIT_UNARY_ADAPTER_HINT(cscd,  cscd)
NUMKIT_UNARY_ADAPTER_HINT(cotd,  cotd)
NUMKIT_UNARY_ADAPTER_HINT(asec,  asec)
NUMKIT_UNARY_ADAPTER_HINT(acsc,  acsc)
NUMKIT_UNARY_ADAPTER_HINT(acot,  acot)
NUMKIT_UNARY_ADAPTER_HINT(asech, asech)
NUMKIT_UNARY_ADAPTER_HINT(acsch, acsch)
NUMKIT_UNARY_ADAPTER_HINT(acoth, acoth)
NUMKIT_UNARY_ADAPTER_HINT(asecd, asecd)
NUMKIT_UNARY_ADAPTER_HINT(acscd, acscd)
NUMKIT_UNARY_ADAPTER_HINT(acotd, acotd)

#undef NUMKIT_UNARY_ADAPTER_HINT

void builtin_atan2(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "atan2");
    argcheck::checkNargin(args.size(), 2, 2, "atan2");
    outs[0] = atan2(args[0], args[1], ctx.engine->allocator());
}

void builtin_atan2d(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "atan2d");
    argcheck::checkNargin(args.size(), 2, 2, "atan2d");
    outs[0] = atan2d(args[0], args[1], ctx.engine->allocator());
}

void builtin_cart2pol(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "cart2pol");
    argcheck::checkNargin(args.size(), 2, 3, "cart2pol");
    auto *mr = ctx.engine->allocator();
    if (args.size() >= 3) {
        auto [theta, rho, z] = cart2pol(args[0], args[1], args[2], mr);
        outs[0] = keel::move(theta);
        if (nargout > 1) outs[1] = keel::move(rho);
        if (nargout > 2) outs[2] = keel::move(z);
        return;
    }
    auto [theta, rho] = cart2pol(args[0], args[1], mr);
    outs[0] = keel::move(theta);
    if (nargout > 1) outs[1] = keel::move(rho);
}

void builtin_pol2cart(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "pol2cart");
    argcheck::checkNargin(args.size(), 2, 3, "pol2cart");
    auto *mr = ctx.engine->allocator();
    if (args.size() >= 3) {
        auto [xv, yv, zv] = pol2cart(args[0], args[1], args[2], mr);
        outs[0] = keel::move(xv);
        if (nargout > 1) outs[1] = keel::move(yv);
        if (nargout > 2) outs[2] = keel::move(zv);
        return;
    }
    auto [xv, yv] = pol2cart(args[0], args[1], mr);
    outs[0] = keel::move(xv);
    if (nargout > 1) outs[1] = keel::move(yv);
}

void builtin_cart2sph(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "cart2sph");
    argcheck::checkNargin(args.size(), 3, 3, "cart2sph");
    auto [az, el, r] = cart2sph(args[0], args[1], args[2], ctx.engine->allocator());
    outs[0] = keel::move(az);
    if (nargout > 1) outs[1] = keel::move(el);
    if (nargout > 2) outs[2] = keel::move(r);
}

void builtin_sph2cart(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "sph2cart");
    argcheck::checkNargin(args.size(), 3, 3, "sph2cart");
    auto [xv, yv, zv] = sph2cart(args[0], args[1], args[2], ctx.engine->allocator());
    outs[0] = keel::move(xv);
    if (nargout > 1) outs[1] = keel::move(yv);
    if (nargout > 2) outs[2] = keel::move(zv);
}

} // namespace numkit::builtin::detail
