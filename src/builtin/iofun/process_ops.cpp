// src/builtin/iofun/process_ops.cpp
//
// Engine-free OS process execution builtins for numkit::builtin:
//   [status, cmdout] = system(cmd)
//   [status, out] = runNative(script)

#include <keel/core.h>
#include <keel/env.h>
#include <keel/format.h>
#include <keel/process.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/builtin/iofun.hpp>
#include <numkit/sys/process.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

void systemCmd(const Value &cmd, const Value &echoOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)echoOpt;
#ifdef __EMSCRIPTEN__
    (void)cmd;
    if (!outs.empty())
        outs[0] = Value::scalar(-1.0, mr);
    if (outs.size() >= 2u)
        outs[1] = Value::fromString("system: not available in a WASM build — a native "
                                    "process cannot be spawned from the browser.", mr);
    return;
#else
    if (!cmd.isText())
        throw Error("system: argument must be a char command string",
                    0, 0, "system", "", "numkit:system:nargin");
    const auto r = numkit::sys::runProcess(cmd.toString(), mr);
    if (!outs.empty())
        outs[0] = Value::scalar(keel::as<keel::f64>(r.exitCode), mr);
    if (outs.size() >= 2u)
        outs[1] = Value::fromString(r.output, mr);
#endif
}

void runNative(const Value &script, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
#ifdef __EMSCRIPTEN__
    (void)script;
    if (!outs.empty())
        outs[0] = Value::scalar(-1.0, mr);
    if (outs.size() >= 2u)
        outs[1] = Value::fromString("runNative: not available in a WASM build — a native "
                                    "process cannot be spawned from the browser.", mr);
    return;
#else
    if (!script.isText())
        throw Error("runNative: argument must be a char script path",
                    0, 0, "runNative", "", "numkit:runNative:nargin");
    const auto interpOpt = keel::env_get("NUMKIT_INTERP");
    if (!interpOpt.has_value() || interpOpt->empty())
        throw Error("runNative: NUMKIT_INTERP is not set — set it to the path "
                    "of the native numkit interpreter (e.g. "
                    "setenv('NUMKIT_INTERP','numkit')).",
                    0, 0, "runNative", "", "numkit:runNative:nointerp");
    const keel::String scriptPath = script.toString();
    const keel::StringRef argv[] = {interpOpt->as_ref(), scriptPath.as_ref()};
    keel::ProcessOptions opts;
    opts.capture_stdout = true;
    opts.capture_stderr = true;
    opts.merge_stderr = true;
    auto res = keel::process_run(keel::ArrayRef<keel::StringRef>(argv, 2u), opts, mr);
    if (res.is_ok()) {
        if (!outs.empty())
            outs[0] = Value::scalar(keel::as<keel::f64>(res->exit_code), mr);
        if (outs.size() >= 2u)
            outs[1] = Value::fromString(res->stdout_text, mr);
    } else {
        if (!outs.empty())
            outs[0] = Value::scalar(-1.0, mr);
        if (outs.size() >= 2u) {
            const keel::String errMsg = keel::format(
                "runNative: failed to spawn '{}' ({})", *interpOpt, keel::error_message(res.error()));
            outs[1] = Value::fromString(errMsg, mr);
        }
    }
#endif
}

} // namespace numkit::builtin
