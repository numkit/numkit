// src/builtin/register/builtin_math_complex.cpp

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

void builtin_real(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "real");
    outs[0] = real(args[0], &outs[0], ctx.engine->allocator());
}

void builtin_imag(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "imag");
    outs[0] = imag(args[0], &outs[0], ctx.engine->allocator());
}

void builtin_conj(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "conj");
    outs[0] = conj(args[0], &outs[0], ctx.engine->allocator());
}

void builtin_complex(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "complex");
    if (args.size() == 1)
        outs[0] = complex(args[0], ctx.engine->allocator());
    else
        outs[0] = complex(args[0], args[1], ctx.engine->allocator());
}

void builtin_angle(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "angle");
    outs[0] = angle(args[0], &outs[0], ctx.engine->allocator());
}

} // namespace numkit::builtin::detail
