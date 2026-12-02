// src/builtin/register/math_rounding_reg.cpp

#include <keel/core.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/builtin/detail/elfun/_unary_hint.hpp>
#include <numkit/builtin/elfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

#define NUMKIT_UNARY_ADAPTER_HINT(name, fn)                                         \
    void name##_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/,            \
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

void round_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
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
    if (args.size() >= 3 && (args[2].isChar() || args[2].isString())) {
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
