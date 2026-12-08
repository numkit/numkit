// toolboxes/signal/src/language/strings/builtin_scan.cpp
//
// CallContext register half of language/strings/scan.cpp (Phase 2b compute/register split).
// Engine-coupled glue: marshals CallContext args/outs into the engine-free
// compute API declared in the headers below. See project_layering_refactor.
#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/core/engine.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/runtime/io.hpp>
#include <numkit/builtin/strfun.hpp>
#include <numkit/builtin/iofun.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/ops/io_helpers.hpp>


namespace numkit::builtin {
using namespace numkit::builtin;

namespace detail {

inline keel::MutArrayRef<Value> sliceRequestedOuts(keel::MutArrayRef<Value> outs, keel::usize nargout) noexcept
{
    const keel::usize want = (nargout == 0u) ? 1u : nargout;
    return keel::MutArrayRef<Value>(outs.data(), want < outs.size() ? want : outs.size());
}

void builtin_fscanf(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "fscanf");
    ::numkit::runtime::fscanf(coreEngine(ctx), args, sliceRequestedOuts(outs, nargout));
}

void builtin_sscanf(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "sscanf");
    sscanf(args, sliceRequestedOuts(outs, nargout), ctx.engine->allocator());
}

void builtin_textscan(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    ::numkit::runtime::textscan(coreEngine(ctx), args, sliceRequestedOuts(outs, nargout));
}

void builtin_textread(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "textread");
    ::numkit::runtime::textread(coreEngine(ctx), args, sliceRequestedOuts(outs, nargout));
}

} // namespace detail

} // namespace numkit::builtin
