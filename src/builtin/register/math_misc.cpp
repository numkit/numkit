// src/builtin/register/builtin_math_misc.cpp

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

NUMKIT_UNARY_ADAPTER_HINT(deg2rad,   deg2rad)
NUMKIT_UNARY_ADAPTER_HINT(rad2deg,   rad2deg)
NUMKIT_UNARY_ADAPTER_HINT(wrapToPi,  wrapToPi)
NUMKIT_UNARY_ADAPTER_HINT(wrapTo2Pi, wrapTo2Pi)
NUMKIT_UNARY_ADAPTER_HINT(wrapTo180, wrapTo180)
NUMKIT_UNARY_ADAPTER_HINT(wrapTo360, wrapTo360)

#undef NUMKIT_UNARY_ADAPTER_HINT

void builtin_mod(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "mod");
    argcheck::checkNargin(args.size(), 2, 2, "mod");
    outs[0] = mod(args[0], args[1], ctx.engine->allocator());
}

void builtin_rem(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "rem");
    argcheck::checkNargin(args.size(), 2, 2, "rem");
    outs[0] = rem(args[0], args[1], ctx.engine->allocator());
}

void builtin_hypot(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "hypot");
    argcheck::checkNargin(args.size(), 2, 2, "hypot");
    outs[0] = hypot(args[0], args[1], ctx.engine->allocator());
}

void builtin_nthroot(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "nthroot");
    argcheck::checkNargin(args.size(), 2, 2, "nthroot");
    outs[0] = nthroot(args[0], args[1], ctx.engine->allocator());
}

} // namespace numkit::builtin::detail
