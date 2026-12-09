// src/builtin/register/elmat_builtins.cpp
//
// Declarative registration table for elmat builtins + the 4 object-dispatch
// wrappers (colon, cat, horzcat, vertcat) and BsxfunCallbackBuiltin.

#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/builtin/ops.hpp>
#include <numkit/core/engine.hpp>
#include "core/engine/callback_builtin.hpp"
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

struct BsxfunCallbackBuiltin : CallbackBuiltin
{
    // Single-shot: bsxfun forwards the WHOLE arrays to the handle in one
    // call (the pinned contract, debug_session_test BreakInsideBsxfunCallback
    // — one pausable frame).
    keel::Arc<VmContinuation> tryStart(keel::ArrayRef<Value> args, keel::usize nargout,
                                       Value *dest, Engine &eng) override
    {
        if (args.size() < 3u || nargout > 1u)
            return nullptr;
        if (!eng.isUserCodeHandle(args[0]))
            return nullptr;
        Value arg1 = args[1];
        Value arg2 = args[2];
        auto cont = keel::make_arc<LoopContinuation>();
        cont->handle = args[0];
        cont->n = 1u;
        cont->dest = dest;
        cont->makeArgs = [arg1, arg2](keel::usize) -> keel::Array<Value> {
            keel::Array<Value> callArgs;
            callArgs.reserve(2u);
            callArgs.push_back(arg1);
            callArgs.push_back(arg2);
            return callArgs;
        };
        cont->pack = [](keel::Array<Value> &results) -> Value {
            return results.empty() ? Value() : keel::move(results[0]);
        };
        cont->results.reserve(1u);
        return cont;
    }
};

namespace {

void dispatch_colon(keel::ArrayRef<Value> args, keel::usize nargout,
                    keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2u, 3u, "colon");
    argcheck::checkNargout(nargout, 1u, "colon");
    for (keel::usize i = 0u; i < args.size(); ++i) {
        if (args[i].isObject()) {
            if (const BuiltinClass *cls = ctx.engine ? ctx.engine->findClass(args[i].objectClassNameRef()) : nullptr) {
                if (const ObjectMethod *op = cls->ops.get("colon")) {
                    Value self = args[i];
                    (*op)(self, args, 1u, outs, ctx);
                    return;
                }
            }
            break;
        }
    }
    if (!outs.empty())
        outs[0] = numkit::builtin::colon(args, ctx.engine ? ctx.engine->allocator() : nullptr);
}

void dispatch_cat(keel::ArrayRef<Value> args, keel::usize nargout,
                  keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2u, "cat");
    argcheck::checkNargout(nargout, 1u, "cat");
    for (keel::usize i = 1u; i < args.size(); ++i) {
        if (args[i].isObject()) {
            if (const BuiltinClass *cls = ctx.engine ? ctx.engine->findClass(args[i].objectClassNameRef()) : nullptr) {
                if (const ObjectMethod *op = cls->ops.get("cat")) {
                    Value self = args[i];
                    (*op)(self, args, nargout, outs, ctx);
                    return;
                }
            }
            break;
        }
    }
    if (!outs.empty())
        outs[0] = numkit::builtin::cat(args, ctx.engine ? ctx.engine->allocator() : nullptr);
}

void dispatch_horzcat(keel::ArrayRef<Value> args, keel::usize nargout,
                      keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargout(nargout, 1u, "horzcat");
    if (!args.empty() && args[0].isObject()) {
        if (const BuiltinClass *bc = ctx.engine ? ctx.engine->findClass(args[0].objectClassNameRef()) : nullptr) {
            if (const ObjectMethod *op = bc->ops.get("horzcat")) {
                Value lhs = args[0];
                (*op)(lhs, args.slice(1u), nargout, outs, ctx);
                return;
            }
        }
    }
    if (!outs.empty())
        outs[0] = numkit::builtin::horzcat(args, ctx.engine ? ctx.engine->allocator() : nullptr);
}

void dispatch_vertcat(keel::ArrayRef<Value> args, keel::usize nargout,
                      keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargout(nargout, 1u, "vertcat");
    if (!args.empty() && args[0].isObject()) {
        if (const BuiltinClass *bc = ctx.engine ? ctx.engine->findClass(args[0].objectClassNameRef()) : nullptr) {
            if (const ObjectMethod *op = bc->ops.get("vertcat")) {
                Value lhs = args[0];
                (*op)(lhs, args.slice(1u), nargout, outs, ctx);
                return;
            }
        }
    }
    if (!outs.empty())
        outs[0] = numkit::builtin::vertcat(args, ctx.engine ? ctx.engine->allocator() : nullptr);
}

using sys::entry;
using sys::entryMulti;
using sys::entryMultiOpts;
using sys::entryN;
using sys::entryNCtx;
using sys::entryOpts;
using sys::entryOptsRng;

constexpr keel::usize kMaxRank = keel::usize{Dims::kMaxRank};

constexpr BuiltinEntry kElmatBuiltins[] = {
    entryOpts<"blkdiag", 0u, &blkdiag>(),
    {"cat", &dispatch_cat},
    entryN<"circshift", 2u, 3u, &circshift>(),
    {"colon", &dispatch_colon},
    entry<"compan", &compan>(),
    entryMulti<"cylinder", 0u, 2u, 3u, &cylinder>(),
    entryN<"diag", 1u, 2u, &diag>(),
    entryMulti<"ellipsoid", 6u, 7u, 3u, &ellipsoid>(),
    entryOpts<"eye", 1u, 0u, &eye>(),
    entryOpts<"false", 0u, &falseArray>(),
    entryMulti<"find", 1u, 3u, 3u, &find>(),
    entryN<"flip", 1u, 2u, &flip>(),
    entryN<"flipdim", 1u, 2u, &flip>(),
    entry<"fliplr", &fliplr>(),
    entry<"flipud", &flipud>(),
    entryN<"hadamard", 1u, 1u, &hadamard>(),
    entryN<"hankel", 1u, 2u, &hankel>(),
    entryN<"hilb", 1u, 1u, &hilb>(),
    {"horzcat", &dispatch_horzcat},
    entryN<"ichol", 1u, 2u, &ichol>(),
    entryMulti<"ind2sub", 2u, 2u, kMaxRank, &ind2sub>(),
    entryOpts<"inf", 0u, &infArray>(),
    entryOpts<"Inf", 0u, &infArray>(),
    entryN<"invhilb", 1u, 1u, &invhilb>(),
    entryN<"ipermute", 2u, 2u, &ipermute>(),
    entry<"length", &length>(),
    entryN<"magic", 1u, 1u, &magic>(),
    entryMulti<"meshgrid", 1u, 3u, 3u, &meshgrid>(),
    entryOpts<"nan", 0u, &nanArray>(),
    entryOpts<"NaN", 0u, &nanArray>(),
    entryMultiOpts<"ndgrid", 1u, kMaxRank, &ndgrid>(),
    entry<"ndims", &ndims>(),
    entry<"nnz", &nnz>(),
    entry<"nonzeros", &nonzeros>(),
    entry<"numel", &numel>(),
    entryOpts<"ones", 0u, &ones>(),
    entry<"pagectranspose", &pagectranspose>(),
    entryN<"pagemtimes", 2u, 4u, &pagemtimes>(),
    entry<"pagetranspose", &pagetranspose>(),
    entry<"pascal", &pascalMatrix>(),
    entryMulti<"peaks", 0u, 1u, 3u, &peaks>(),
    entryN<"permute", 2u, 2u, &permute>(),
    entryN<"repelem", 2u, 3u, &repelem>(),
    entryOpts<"repmat", 2u, &repmat>(),
    entryOpts<"reshape", 2u, &reshape>(),
    entryOpts<"resize", 2u, &resize>(),
    entry<"rosser", &rosser>(),
    entryN<"rot90", 1u, 2u, &rot90>(),
    entryMulti<"shiftdim", 1u, 2u, 2u, &shiftdim>(),
    entryMulti<"size", 1u, 2u, kMaxRank, &size>(),
    entryMultiOpts<"sort", 1u, 2u, &sort>(),
    entryMultiOpts<"sortrows", 1u, 2u, &sortrows>(),
    entryOpts<"sparse", 1u, 0u, &sparse>(),
    entryMultiOpts<"spdiags", 0u, 2u, &spdiags>(),
    entryMulti<"sphere", 0u, 1u, 3u, &sphere>(),
    entry<"squeeze", &squeeze>(),
    entryOpts<"sub2ind", 2u, 1u, &sub2ind>(),
    entryN<"toeplitz", 1u, 2u, &toeplitz>(),
    entryMultiOpts<"topkrows", 2u, 2u, &topkrows>(),
    entry<"transpose", &transposeNC>(),
    entryN<"tril", 1u, 2u, &tril>(),
    entryN<"triu", 1u, 2u, &triu>(),
    entryOpts<"true", 0u, &trueArray>(),
    entry<"vander", &vander>(),
    {"vertcat", &dispatch_vertcat},
    entryN<"wilkinson", 1u, 1u, &wilkinson>(),
    entryOptsRng<"rands", 0u, &rands>(),
    entryOpts<"zeros", 0u, &zeros>(),
    entryOpts<"paddata", 2u, &paddata>(),
    entryOpts<"trimdata", 2u, &trimdata>(),
    entryN<"head", 1u, 2u, &head>(),
    entryN<"tail", 1u, 2u, &tail>(),
    entryNCtx<"bsxfun", 3u, 3u, &bsxfun>(),
    entryN<"eps", 0u, 1u, &numkit::builtin::detail::epsEntry>(),
};

} // namespace

void register_elmat(Engine &engine)
{
    engine.registerFunctions(keel::ArrayRef<BuiltinEntry>(kElmatBuiltins));
    engine.registerCallbackBuiltin("bsxfun", keel::make_arc<BsxfunCallbackBuiltin>());
}

} // namespace numkit::builtin::detail
