// src/builtin/register/builtin_math_exponents.cpp

#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/builtin/detail/elfun/_unary_hint.hpp>
#include <numkit/builtin/elfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/ops/helpers.hpp>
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

NUMKIT_UNARY_ADAPTER_HINT(sqrt,     sqrt)
NUMKIT_UNARY_ADAPTER_HINT(log2,     log2)
NUMKIT_UNARY_ADAPTER_HINT(log10,    log10)
NUMKIT_UNARY_ADAPTER_HINT(expm1,    expm1)
NUMKIT_UNARY_ADAPTER_HINT(log1p,    log1p)
NUMKIT_UNARY_ADAPTER_HINT(reallog,  reallog)
NUMKIT_UNARY_ADAPTER_HINT(realsqrt, realsqrt)

#undef NUMKIT_UNARY_ADAPTER_HINT

void builtin_pow2(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "pow2");
    auto *mr = ctx.engine->allocator();
    if (args.size() >= 2)
        outs[0] = pow2(args[0], args[1], mr);
    else
        outs[0] = pow2(args[0], &outs[0], mr);
}

void builtin_realpow(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "realpow");
    argcheck::checkNargin(args.size(), 2, 2, "realpow");
    outs[0] = realpow(args[0], args[1], ctx.engine->allocator());
}

} // namespace numkit::builtin::detail
