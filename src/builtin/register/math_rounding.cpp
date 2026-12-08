// src/builtin/register/builtin_math_rounding.cpp

#include <keel/core.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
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

NUMKIT_UNARY_ADAPTER_HINT(floor,   floor)
NUMKIT_UNARY_ADAPTER_HINT(ceil,    ceil)
NUMKIT_UNARY_ADAPTER_HINT(fix,     fix)
NUMKIT_UNARY_ADAPTER_HINT(sign,    sign)
NUMKIT_UNARY_ADAPTER_HINT(subplus, subplus)

#undef NUMKIT_UNARY_ADAPTER_HINT

void builtin_round(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 5, "round");
    auto *mr = ctx.engine->allocator();
    if (args.size() < 2 || args[1].isEmpty()) {
        outs[0] = round(args[0], &outs[0], mr);
        return;
    }
    const keel::i32 n = argcheck::expectedInteger(
        argcheck::expectedReal(args[1], 2, "digits", "round"), 2, "digits", "round");
    bool significant = false;
    if (args.size() >= 3 && args[2].isText()) {
        keel::String s = args[2].toString();
        s.to_ascii_lower_in_place();
        if      (s == "significant") significant = true;
        else if (s == "decimals")    significant = false;
        else
            throw Error("round: type must be 'decimals' or 'significant'",
                         0, 0, "round", "", "numkit:round:badType");
    }
    if (significant && n < 1)
        throw Error("round: N must be >= 1 for 'significant'",
                     0, 0, "round", "", "numkit:round:badN");
    outs[0] = roundN(args[0], n, significant, mr);
}

} // namespace numkit::builtin::detail
