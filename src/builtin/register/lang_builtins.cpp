// src/bundle/src/register/builtin/builtin_lang.cpp

#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/builtin/lang.hpp>
#include <numkit/value/error.hpp>
#include <numkit/core/engine.hpp>
#include "core/engine/callback_builtin.hpp"
#include <numkit/core/types.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include "core/vm/vm.hpp"
#include <numkit/runtime/runtime.hpp>


namespace numkit::builtin::detail {
void builtin_runNative(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_system(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
struct FevalCallbackBuiltin : CallbackBuiltin
{
    keel::Arc<VmContinuation> tryStart(keel::ArrayRef<Value> args, keel::usize nargout,
                                       Value *dest, Engine &eng) override
    {
        if (args.empty() || nargout > 1)
            return nullptr;
        if (!eng.isUserCodeHandle(args[0]))
            return nullptr; // name/string/builtin handle -> synchronous feval
        keel::Array<Value> callArgs;
        callArgs.reserve(args.size() - 1);
        for (keel::usize i = 1; i < args.size(); ++i)
            callArgs.push_back(args[i]);
        auto cont = keel::make_arc<LoopContinuation>();
        cont->handle = args[0];
        cont->n = 1;
        cont->dest = dest;
        cont->makeArgs = [callArgs = keel::move(callArgs)](keel::usize) -> keel::Array<Value> {
            return callArgs.clone();
        };
        cont->pack = [](keel::Array<Value> &results) -> Value {
            return results.empty() ? Value() : keel::move(results[0]);
        };
        cont->results.reserve(1);
        return cont;
    }
};
} // namespace numkit::builtin::detail


namespace numkit::builtin::detail {

namespace {

void builtin_feval(keel::ArrayRef<Value> args, keel::usize nargout,
               keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "feval");
    Value handle;
    if (args[0].isFuncHandle()) {
        handle = args[0];
    } else if (args[0].isText()) {
        handle = Value::funcHandle(args[0].toString(), ctx.engine->allocator());
    } else {
        throw numkit::Error("feval: first argument must be a function handle or name");
    }
    keel::ArrayRef<Value> callArgs(args.data() + 1, args.size() - 1);
    if (nargout <= 1) {
        outs[0] = ctx.engine->callFunctionHandle(handle, callArgs, ctx.env);
    } else {
        auto rs = ctx.engine->callFunctionHandleMulti(handle, callArgs, nargout, ctx.env);
        for (keel::usize i = 0; i < nargout && i < outs.size() && i < rs.size(); ++i)
            outs[i] = keel::move(rs[i]);
    }
}

void builtin_fwdCall(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "__numkit_fwd_call__");
    keel::i64 nll = keel::as<keel::i64>(args[0].toScalar());
    keel::usize n = (nll > 0) ? keel::as<keel::usize>(nll) : 1;
    keel::ArrayRef<Value> callArgs(args.data() + 2, args.size() - 2);
    keel::Array<Value> rs(ctx.engine->allocator());
    bool done = false;
    if (args[1].isText()) {
        const keel::String fname = args[1].toString();
        if (const ExternalFunc *ef = ctx.engine->findExternal(fname, ctx.env)) {
            rs.resize(n);
            (*ef)(callArgs, n, keel::MutArrayRef<Value>(rs.data(), n), ctx);
            done = true;
        }
    }
    if (!done) {
        Value handle = args[1].isFuncHandle()
                           ? args[1]
                           : Value::funcHandle(args[1].toString(), ctx.engine->allocator());
        rs = ctx.engine->callFunctionHandleMulti(handle, callArgs, n, ctx.env);
    }
    Value cell = Value::cell(1, n, ctx.engine->allocator());
    for (keel::usize i = 0; i < n && i < rs.size(); ++i)
        cell.cellAt(i) = keel::move(rs[i]);
    outs[0] = keel::move(cell);
}

void builtin_iskeyword(keel::ArrayRef<Value> args, keel::usize,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, 1, "iskeyword");
    outs[0] = ::numkit::builtin::iskeyword(args, ctx.engine->allocator());
}

void builtin_nargchk(keel::ArrayRef<Value> args, keel::usize,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 4, "nargchk");
    auto *mr = ctx.engine->allocator();
    keel::f64 lo = args[0].toScalar(), hi = args[1].toScalar(), n = args[2].toScalar();
    if (n < lo) outs[0] = Value::fromString("Not enough input arguments.", mr);
    else if (n > hi) outs[0] = Value::fromString("Too many input arguments.", mr);
    else outs[0] = Value::logicalScalar(false, mr);
}

void builtin_narginchk(keel::ArrayRef<Value> args, keel::usize,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "narginchk");
    const keel::f64 lo = args[0].toScalar();
    const keel::f64 hi = args[1].toScalar();
    const keel::i64 n = coreEngine(ctx).currentFunctionNargin();
    if (n >= 0) {
        if (keel::as<keel::f64>(n) < lo)
            throw Error("Not enough input arguments.",
                        0, 0, "narginchk", "", "numkit:narginchk:notEnoughInputs");
        if (keel::as<keel::f64>(n) > hi)
            throw Error("Too many input arguments.",
                        0, 0, "narginchk", "", "numkit:narginchk:tooManyInputs");
    }
    outs[0] = Value();
}

void builtin_nargoutchk(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                    keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 4, "nargoutchk");
    auto *mr = ctx.engine->allocator();
    const keel::f64 lo = args[0].toScalar();
    const keel::f64 hi = args[1].toScalar();
    if (args.size() >= 3) {
        const keel::f64 n = args[2].toScalar();
        if (n < lo) outs[0] = Value::fromString("Not enough output arguments.", mr);
        else if (n > hi) outs[0] = Value::fromString("Too many output arguments.", mr);
        else outs[0] = Value::fromString("", mr);
        return;
    }
    const keel::i64 n = coreEngine(ctx).currentFunctionNargout();
    if (n >= 0) {
        if (keel::as<keel::f64>(n) < lo)
            throw Error("Not enough output arguments.",
                        0, 0, "nargoutchk", "", "numkit:nargoutchk:notEnoughOutputs");
        if (keel::as<keel::f64>(n) > hi)
            throw Error("Too many output arguments.",
                        0, 0, "nargoutchk", "", "numkit:nargoutchk:tooManyOutputs");
    }
    outs[0] = Value();
}

void builtin_memoize(keel::ArrayRef<Value> args, keel::usize,
                 keel::MutArrayRef<Value> outs, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "memoize");
    outs[0] = args[0];
}

void builtin_savepath(keel::ArrayRef<Value>, keel::usize,
                  keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    outs[0] = Value::scalar(0.0, ctx.engine->allocator());
}

void builtin_isvarname(keel::ArrayRef<Value> args, keel::usize,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "isvarname");
    outs[0] = ::numkit::builtin::isvarname(args, ctx.engine->allocator());
}

} // namespace

void register_lang(Engine &engine)
{
    // OS process execution built-ins
    engine.registerFunction("system",              &builtin_system);
    engine.registerFunction("runNative",           &builtin_runNative);

    // Function handles and language helpers
    engine.registerFunction("feval",               &builtin_feval);
    engine.registerCallbackBuiltin("feval",        keel::make_arc<FevalCallbackBuiltin>());
    engine.registerFunction("__numkit_fwd_call__", &builtin_fwdCall);
    engine.registerFunction("iskeyword",           &builtin_iskeyword);
    engine.registerFunction("nargchk",             &builtin_nargchk);
    engine.registerFunction("narginchk",           &builtin_narginchk);
    engine.registerFunction("nargoutchk",          &builtin_nargoutchk);
    engine.registerFunction("memoize",             &builtin_memoize);
    engine.registerFunction("savepath",            &builtin_savepath);
    engine.registerFunction("isvarname",           &builtin_isvarname);
}


} // namespace numkit::builtin::detail
