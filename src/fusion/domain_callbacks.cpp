// src/fusion/domain_callbacks.cpp
//
// Domain-coupled pausable VM CallbackBuiltins (`splitapply`, `bsxfun`) and
// master fusion/callback installer (`numkit::fusion::install`).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/hash_map.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include "engine/callback_builtin.hpp"
#include <numkit/core/engine.hpp>
#include <numkit/value/value.hpp>
#include "vm/vm.hpp"

namespace numkit {

void registerFusionRules(Engine &engine);

namespace fusion {

void registerMatmulMulSumDimRule(Engine &engine);

namespace {

struct SplitapplyCallbackBuiltin : CallbackBuiltin
{
    keel::Arc<VmContinuation> tryStart(keel::ArrayRef<Value> args, keel::usize nargout,
                                       Value *dest, Engine &eng) override
    {
        if (args.size() < 3u || nargout > 1u)
            return nullptr;
        if (!eng.isUserCodeHandle(args[0]))
            return nullptr;
        const Value &G = args[args.size() - 1u];
        const keel::usize nIn = args.size() - 2u;
        if (nIn == 0u)
            return nullptr;
        const keel::usize n = G.numel();
        for (keel::usize k = 0u; k < nIn; ++k) {
            if (args[1u + k].numel() != n)
                return nullptr; // shape error -> synchronous path reports it
        }
        auto *mr = eng.allocator();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto gVals = G.viewDouble(scratch);
        keel::HashMap<keel::i32, keel::Array<keel::usize>> buckets;
        for (keel::usize i = 0u; i < n; ++i)
            buckets.get_or_insert(keel::as<keel::i32>(gVals[i])).push_back(i);
        keel::Array<keel::i32> gids;
        gids.reserve(buckets.size());
        for (auto [k, v] : buckets) {
            (void)v;
            gids.push_back(k);
        }
        keel::sort(gids);

        auto groups = keel::make_arc<keel::Array<keel::Array<keel::usize>>>();
        groups->reserve(gids.size());
        for (keel::i32 gid : gids) {
            if (auto *arr = buckets.get(gid))
                groups->push_back(keel::move(*arr));
        }

        auto inputs = keel::make_arc<keel::Array<Value>>();
        inputs->reserve(nIn);
        for (keel::usize k = 0u; k < nIn; ++k) {
            if (args[1u + k].type() == ValueType::DOUBLE) {
                inputs->push_back(args[1u + k]);
            } else {
                Value dv = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
                args[1u + k].copyAsDouble(dv.doubleDataMut());
                inputs->push_back(keel::move(dv));
            }
        }

        auto cont = keel::make_arc<LoopContinuation>();
        cont->handle = args[0];
        cont->n = groups->size();
        cont->dest = dest;
        cont->makeArgs = [inputs, groups, mr](keel::usize i) -> keel::Array<Value> {
            const auto &idxs = (*groups)[i];
            keel::Array<Value> callArgs(inputs->size(), mr);
            for (keel::usize k = 0u; k < inputs->size(); ++k) {
                auto sub = Value::matrix(idxs.size(), 1u, ValueType::DOUBLE, mr);
                keel::f64 *sd = sub.doubleDataMut();
                const keel::f64 *src = (*inputs)[k].doubleData();
                for (keel::usize j = 0u; j < idxs.size(); ++j)
                    sd[j] = src[idxs[j]];
                callArgs[k] = keel::move(sub);
            }
            return callArgs;
        };
        cont->pack = [mr](keel::Array<Value> &results) -> Value {
            auto out = Value::matrix(results.size(), 1u, ValueType::DOUBLE, mr);
            keel::f64 *d = out.doubleDataMut();
            for (keel::usize i = 0u; i < results.size(); ++i)
                d[i] = results[i].toScalar();
            return out;
        };
        cont->results.reserve(cont->n);
        return cont;
    }
};

struct BsxfunCallbackBuiltin : CallbackBuiltin
{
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

} // namespace

void install(Engine &engine)
{
    ::numkit::registerFusionRules(engine);
    registerMatmulMulSumDimRule(engine);
    engine.registerCallbackBuiltin("splitapply", keel::make_arc<SplitapplyCallbackBuiltin>());
    engine.registerCallbackBuiltin("bsxfun",     keel::make_arc<BsxfunCallbackBuiltin>());
}

} // namespace fusion

} // namespace numkit
