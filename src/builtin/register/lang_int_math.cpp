// toolboxes/signal/src/language/bitwise/builtin_int_math.cpp
//
// CallContext register half of language/bitwise/int_math.cpp (Phase 2b compute/register split).
// Engine-coupled glue: marshals CallContext args/outs into the engine-free
// compute API declared in the headers below. See project_layering_refactor.
#include <keel/core.h>
#include <keel/algo.h>
#include <numkit/core/engine.hpp>
#include <numkit/builtin/ops.hpp>
#include <numkit/builtin/specfun.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

#define NUMKIT_BIN_REG_BIT(name, fn)                                           \
    void builtin_##name(keel::ArrayRef<Value> args, keel::usize /*nargout*/,        \
                    keel::MutArrayRef<Value> outs, CallContext &ctx)            \
    {                                                                           \
        argcheck::checkNargin(args.size(), 2, 3, #name);                        \
        outs[0] = fn(args[0], args[1], ctx.engine->allocator());                \
    }

#define NUMKIT_BIN_REG(name, fn)                                               \
    void builtin_##name(keel::ArrayRef<Value> args, keel::usize /*nargout*/,        \
                    keel::MutArrayRef<Value> outs, CallContext &ctx)            \
    {                                                                           \
        argcheck::checkNargin(args.size(), 2, 2, #name);                        \
        outs[0] = fn(args[0], args[1], ctx.engine->allocator());                \
    }

NUMKIT_BIN_REG(lcm,      lcm)
NUMKIT_BIN_REG_BIT(bitand,   bitand_)
NUMKIT_BIN_REG_BIT(bitor,    bitor_)
NUMKIT_BIN_REG_BIT(bitxor,   bitxor_)
NUMKIT_BIN_REG_BIT(bitshift, bitshift)

#undef NUMKIT_BIN_REG
#undef NUMKIT_BIN_REG_BIT

void builtin_gcd(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
             CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "gcd");
    const keel::usize nOut = keel::min<keel::usize>(outs.size(), keel::max<keel::usize>(nargout, 1u));
    gcd(args[0], args[1], outs.slice(0, nOut), ctx.engine->allocator());
}

void builtin_bitcmp(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
                CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "bitcmp");
    auto *mr = ctx.engine->allocator();
    outs[0] = (args.size() >= 2) ? bitcmp(args[0], args[1], mr) : bitcmp(args[0], Value::Empty, mr);
}

void builtin_bitset(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
                CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 4, "bitset");
    outs[0] = bitset(args[0], args[1],
                     (args.size() >= 3) ? args[2] : Value::Empty,
                     ctx.engine->allocator());
}

void builtin_bitget(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
                CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "bitget");
    outs[0] = bitget(args[0], args[1], ctx.engine->allocator());
}

} // namespace numkit::builtin::detail
