// toolboxes/builtin/src/lang/commands/env.cpp
//
// Process-environment builtins (setenv / getenv).

#include <keel/core.h>
#include <keel/env.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/runtime/env.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/core/plugin_loader.hpp>

#include <numkit/sys/env.hpp>
#include <numkit/core/types.hpp>

namespace numkit::runtime {

// ════════════════════════════════════════════════════════════════════════
// setenv / getenv — process-environment access.
// Session-scoped (does not persist across restarts).
//
//   setenv(name)           → set name to empty string
//   setenv(name, value)    → set name to value
//   v = getenv(name)       → value, or '' if not set
// ════════════════════════════════════════════════════════════════════════

void setenv(keel::ArrayRef<Value> args)
{
    if (args.empty() || !args[0].isChar())
        throw Error("setenv: first argument must be a variable name");
    keel::String name = args[0].toString();
    if (name.empty())
        throw Error("setenv: variable name cannot be empty");
    if (name.find('=') != keel::kInvalidIndex)
        throw Error("setenv: variable name cannot contain '='");
    keel::String value;
    if (args.size() >= 2) {
        if (!args[1].isChar())
            throw Error("setenv: value must be a char array");
        value = args[1].toString();
    }
    (void)keel::env_set(name, value);
}

Value getenv(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty() || !args[0].isChar())
        throw Error("getenv: argument must be a variable name");
    return Value::fromString(numkit::envGet(args[0].toString().as_ref()).as_ref(), mr);
}

// ════════════════════════════════════════════════════════════════════════
// Adapters
// ════════════════════════════════════════════════════════════════════════

namespace detail {

void rt_setenv(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)nargout;
    (void)outs;
    if (args.empty() || !args[0].isText())
        throw Error("setenv: first argument must be a variable name");
    keel::String name = args[0].toString();
    if (name.empty())
        throw Error("setenv: variable name cannot be empty");
    if (name.find('=') != keel::kInvalidIndex)
        throw Error("setenv: variable name cannot contain '='");
    keel::String value;
    if (args.size() >= 2) {
        if (!args[1].isText())
            throw Error("setenv: value must be a char array");
        value = args[1].toString();
    }
    coreEngine(ctx).setEnvVar(name.as_ref(), value.as_ref());
}

void rt_getenv(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)nargout;
    if (args.empty() || !args[0].isText())
        throw Error("getenv: argument must be a variable name");
    outs[0] = Value::fromString(coreEngine(ctx).getEnvVar(args[0].toString().as_ref()).as_ref(),
                                ctx.engine->allocator());
}

void rt_loadmodule(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty() || !args[0].isChar())
        throw Error("loadmodule: first argument must be a module path or library name");
    keel::String path = args[0].toString();
    keel::String targetNs;
    if (args.size() >= 2) {
        if (!args[1].isChar())
            throw Error("loadmodule: second argument must be a namespace string");
        targetNs = args[1].toString();
    }
    bool ok = coreEngine(ctx).pluginLoader().loadModule(path.as_ref(), targetNs.as_ref());
    if (nargout > 0 && !outs.empty()) {
        outs[0] = Value::logicalScalar(ok);
    }
}

void rt_loadedmodules(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)args;
    (void)nargout;
    auto mods = coreEngine(ctx).pluginLoader().loadedModules();
    Value c = Value::cell(1, mods.size(), ctx.engine->allocator());
    for (keel::usize i = 0; i < mods.size(); ++i) {
        c.cellAt(i) = Value::fromString(mods[i].as_ref(), ctx.engine->allocator());
    }
    outs[0] = keel::move(c);
}

} // namespace detail

void registerEnvRuntime(Engine &engine)
{
    engine.registerFunction("setenv", &detail::rt_setenv);
    engine.registerFunction("getenv", &detail::rt_getenv);
    engine.registerFunction("loadmodule", &detail::rt_loadmodule);
    engine.registerFunction("loadedmodules", &detail::rt_loadedmodules);
}

} // namespace numkit::runtime
