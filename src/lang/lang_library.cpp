// src/lang/lang_library.cpp
//
// Master installer for the pure language runtime (numkit::lang).

#include "lang/lang_internal.hpp"
#include <numkit/core/lang.hpp>
#include <numkit/core/engine.hpp>
#include "engine/callback_builtin.hpp"
#include "vm/vm.hpp"

namespace numkit::lang {

namespace {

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
    registerEvalFamily(engine);
    registerWorkspaceRuntime(engine);
    registerFunctionHandles(engine);
    registerContainersRuntime(engine);
    registerCellsRuntime(engine);
    registerStructuresRuntime(engine);
    registerReflectionRuntime(engine);
    registerDiagnosticsRuntime(engine);
    registerEnvAndProcessRuntime(engine);
    registerStrfunBuiltins(engine);
    registerTimefunBuiltins(engine);
    registerSplitapplyCallbackBuiltin(engine);
    engine.registerCallbackBuiltin("bsxfun", keel::make_arc<BsxfunCallbackBuiltin>());
}

} // namespace numkit::lang
