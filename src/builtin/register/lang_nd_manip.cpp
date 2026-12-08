// toolboxes/signal/src/language/arrays/builtin_nd_manip.cpp
//
// CallContext register half of language/arrays/nd_manip.cpp (Phase 2b compute/register split).
// Engine-coupled glue: marshals CallContext args/outs into the engine-free
// compute API declared in the headers below. See project_layering_refactor.
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <numkit/core/engine.hpp>
#include <numkit/builtin/elmat.hpp>  // reshape, horzcat, vertcat
#include <numkit/builtin/elmat.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>      // computeStridesColMajor, incrementCoords
#include <numkit/value/value.hpp>
#include <keel/algo.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/vmath.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/error.hpp>


namespace numkit::builtin {
using namespace numkit::builtin;  // C4c localized (umbrella removed)

namespace detail {

namespace {

keel::Array<keel::i32> permFromValue(const Value &v, keel::Allocator *mr)
{
    keel::Array<keel::i32> p(mr);
    p.reserve(v.numel());
    for (keel::usize i = 0; i < v.numel(); ++i)
        p.push_back(keel::as<keel::i32>(v.doubleData()[i]));
    return p;
}

} // namespace

void builtin_permute(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
                 CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "permute");
    argcheck::checkNargin(args.size(), 2, 2, "permute");
    auto *mr = ctx.engine->allocator();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = permFromValue(args[1], scratch.allocator());
    outs[0] = permute(args[0], keel::ArrayRef<keel::i32>(perm.data(), perm.size()), mr);
}

void builtin_ipermute(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
                  CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "ipermute");
    argcheck::checkNargin(args.size(), 2, 2, "ipermute");
    auto *mr = ctx.engine->allocator();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = permFromValue(args[1], scratch.allocator());
    outs[0] = ipermute(args[0], keel::ArrayRef<keel::i32>(perm.data(), perm.size()), mr);
}

void builtin_squeeze(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
                 CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "squeeze");
    outs[0] = squeeze(args[0], ctx.engine->allocator());
}

void builtin_cat(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
             CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "cat");
    const keel::i32 dim = argcheck::dimArg(args[0], "cat");
    // Pass &args[1] as the start of the values array.
    outs[0] = cat(dim, args.slice(1), ctx.engine->allocator());
}

void builtin_blkdiag(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
                 CallContext &ctx)
{
    outs[0] = blkdiag(args, ctx.engine->allocator());
}

void builtin_shiftdim(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                  CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "shiftdim");
    auto *mr = ctx.engine->allocator();
    if (args.size() >= 2 && !args[1].isEmpty()) {
        const keel::i32 n = argcheck::expectedInteger(
        argcheck::expectedReal(args[1], 2, "n", "shiftdim"), 2, "n", "shiftdim");
        outs[0] = shiftdim(args[0], n, mr);
        return;
    }
    // Auto form: [B, k] = shiftdim(A).
    auto res = shiftdimAuto(args[0], mr);
    outs[0] = keel::move(res.v);
    if (nargout > 1)
        outs[1] = Value::scalar(keel::as<keel::f64>(res.dropped), mr);
}

} // namespace detail

} // namespace numkit::builtin
