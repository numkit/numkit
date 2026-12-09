// src/bundle/src/register/builtin/builtin_lang.cpp

#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/builtin/iofun.hpp>
#include <numkit/builtin/lang.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/value/error.hpp>
#include <numkit/core/engine.hpp>
#include "core/engine/callback_builtin.hpp"
#include <numkit/core/types.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include "core/vm/vm.hpp"
#include <numkit/runtime/runtime.hpp>


namespace numkit::builtin::detail {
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

void builtin_str2num(keel::ArrayRef<Value> args, keel::usize nargout,
                     keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "str2num");
    // reference engine str2num evaluates the (bracket-wrapped) string as an expression,
    // so it parses matrices, ranges and arithmetic — str2num('[1 2;3 4]')=
    // [1 2;3 4], '1:5'=1..5, '2+3'=5. For a multi-row char matrix, each row
    // forms a row of the numeric output (separated by ';'). Any parse/eval
    // failure (or a non-numeric result) yields [] (0x0 double); the optional
    // 2nd output is a logical success flag: [X, tf] = str2num(s).
    bool ok = false;
    Value result = Value::Empty;
    auto *mr = ctx.engine->allocator();
    if (args[0].isText()) {
        const Value &s = args[0];
        const keel::usize rows = s.dims().rows();
        const keel::usize cols = s.dims().cols();
        if (s.isChar() && !s.dims().is3D() && rows > 1 && cols == 1) {
            const char *cd = s.charData();
            bool allDigits = true;
            for (keel::usize r = 0; r < rows; ++r) {
                if (cd[r] < '0' || cd[r] > '9') {
                    allDigits = false;
                    break;
                }
            }
            if (allDigits) {
                result = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
                keel::f64 *dd = result.doubleDataMut();
                for (keel::usize r = 0; r < rows; ++r)
                    dd[r] = keel::as<keel::f64>(cd[r] - '0');
                ok = true;
            }
        }
        if (!ok) {
            try {
                keel::String expr = keel::String::from("[", mr);
                if (s.isChar() && !s.dims().is3D() && rows > 1) {
                    const char *cd = s.charData();
                    expr.reserve(rows * (cols + 1) + 2);
                    for (keel::usize r = 0; r < rows; ++r) {
                        if (r > 0) expr.push_back(';');
                        for (keel::usize c = 0; c < cols; ++c)
                            expr.push_back(cd[r + c * rows]);
                    }
                } else {
                    const keel::String ts = s.toString();
                    expr.append(ts.as_ref());
                }
                expr.push_back(']');
                Value v = coreEngine(ctx).eval(expr, /*suppressTopLevelDisplay=*/true);
                if (v.isNumeric() || v.isLogical()) {
                    result = keel::move(v);
                    ok = true;
                }
            } catch (...) {
                ok = false;
            }
        }
    }
    outs[0] = ok ? keel::move(result) : Value::Empty;
    if (nargout >= 2 && outs.size() >= 2)
        outs[1] = Value::logicalScalar(ok, mr);
}

} // namespace

void register_lang(Engine &engine)
{
    // OS process execution built-ins
    engine.registerFunction("system",              &sys::bindMulti<"system", 1u, 2u, 2u, &builtin::systemCmd>);
    engine.registerFunction("runNative",           &sys::bindMulti<"runNative", 1u, 1u, 2u, &builtin::runNative>);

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
    engine.registerFunction("str2num",             &builtin_str2num);
}


} // namespace numkit::builtin::detail
