// src/lang/env_process.cpp
//
// Process environment, reserved keywords, OS command execution, workspace/session
// diagnostics, path management, and debug stub builtins for numkit::lang.

#include <keel/array.h>
#include <keel/core.h>
#include <keel/env.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/memory.h>
#include <keel/process.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>

#include <numkit/core/build_info.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/core/lang.hpp>
#include <numkit/core/plugin_loader.hpp>
#include <numkit/core/types.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/env.hpp>
#include <numkit/sys/process.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "lang/lang_internal.hpp"

namespace numkit::lang {

// ── Public C++ Language / Environment API (<numkit/core/lang.hpp>) ─────────

void setenv(keel::StringRef name, keel::StringRef value)
{
    if (name.empty())
        throw numkit::Error("setenv: variable name cannot be empty");
    if (name.find('=') != keel::kInvalidIndex)
        throw numkit::Error("setenv: variable name cannot contain '='");
    (void)keel::env_set(name, value);
}

keel::String getenv(keel::StringRef name)
{
    return keel::env_get_or_empty(name);
}

Value getenv(const Value &name, keel::Allocator *mr)
{
    if (!name.isText())
        throw numkit::Error("getenv: argument must be a variable name");
    return Value::fromString(sys::envGet(name.toString(), mr), mr);
}

const keel::Array<keel::String> &keywords()
{
    static const keel::Array<keel::String> kw = [] {
        static constexpr const char *kNames[] = {
            "break", "case", "catch", "classdef", "continue", "else",
            "elseif", "end", "for", "function", "global", "if",
            "otherwise", "parfor", "persistent", "return", "spmd",
            "switch", "try", "while"
        };
        keel::Array<keel::String> out;
        out.reserve(sizeof(kNames) / sizeof(kNames[0]));
        for (const char *s : kNames)
            out.push_back(keel::String(s));
        return out;
    }();
    return kw;
}

bool iskeyword(keel::StringRef name)
{
    const auto &kw = keywords();
    for (const auto &k : kw)
        if (k == name)
            return true;
    return false;
}

Value iskeyword(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    const auto &kw = keywords();
    if (args.empty()) {
        auto c = Value::cell(kw.size(), 1, mr);
        for (keel::usize i = 0; i < kw.size(); ++i)
            c.cellAt(i) = Value::fromString(kw[i], mr);
        return c;
    }
    const keel::String s = args[0].toString();
    return Value::logicalScalar(iskeyword(s), mr);
}

bool isvarname(keel::StringRef s)
{
    if (s.empty()) return false;
    if (keel::is_ascii_alpha(s[0]) == 0) return false;
    for (keel::usize i = 1; i < s.size(); ++i) {
        const keel::u8 c = keel::as<keel::u8>(s[i]);
        if (!(keel::is_ascii_alnum(c) || c == '_')) return false;
    }
    return !iskeyword(s);
}

Value isvarname(const Value &a, keel::Allocator *mr)
{
    const bool isText = a.isChar() || (a.isString() && a.numel() == 1);
    if (!isText) return Value::logicalScalar(false, mr);
    const keel::String s = a.toString();
    return Value::logicalScalar(isvarname(s), mr);
}

Value isvarname(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        throw numkit::Error("isvarname requires 1 argument");
    return isvarname(args[0], mr);
}

// ── Internal OS process helpers ────────────────────────────────────────────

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

// ── Engine Builtin Adapters ────────────────────────────────────────────────

namespace {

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
    if (nargout > 0 && !outs.empty())
        outs[0] = Value::logicalScalar(ok, ctx.engine->allocator());
}

void rt_loadedmodules(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)args;
    (void)nargout;
    auto mods = coreEngine(ctx).pluginLoader().loadedModules();
    Value c = Value::cell(1, mods.size(), ctx.engine->allocator());
    for (keel::usize i = 0; i < mods.size(); ++i)
        c.cellAt(i) = Value::fromString(mods[i].as_ref(), ctx.engine->allocator());
    outs[0] = keel::move(c);
}

void builtin_iskeyword(keel::ArrayRef<Value> args, keel::usize,
                       keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, 1, "iskeyword");
    outs[0] = iskeyword(args, ctx.engine->allocator());
}

void builtin_isvarname(keel::ArrayRef<Value> args, keel::usize,
                       keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "isvarname");
    outs[0] = isvarname(args, ctx.engine->allocator());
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

void builtin_nargoutchk(keel::ArrayRef<Value> args, keel::usize,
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

void builtin_clc(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    coreEngine(ctx).outputText("__CLEAR__\n");
    outs[0] = Value();
}

void builtin_noop(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &)
{
    outs[0] = Value();
}

void builtin_which(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                   CallContext &ctx)
{
    if (args.empty())
        throw numkit::Error("which requires a name argument");
    auto *mr = ctx.engine->allocator();
    keel::String qname = args[0].isText() ? args[0].toString() : keel::String(mr);
    keel::StringRef baseName = qname.as_ref();
    if (baseName.size() > 2 && baseName.ends_with(".m"))
        baseName = baseName.substr(0, baseName.size() - 2);
    auto *env = ctx.env;

    keel::String res(mr);
    bool isFound = true;
    if (env->getLocal(baseName)
        || (env->isGlobal(baseName) && env->globalsEnv()
            && env->globalsEnv()->get(baseName)))
        res.assign("variable");
    else if (coreEngine(ctx).hasUserFunction(baseName))
        res = keel::format("{} is a user-defined function.", baseName);
    else if (coreEngine(ctx).hasExternalFunction(baseName))
        res = keel::format("built-in ({})", baseName);
    else {
        auto *ext = ctx.engine->findExternal(baseName, env);
        if (ext) {
            auto qualified = coreEngine(ctx).bareNameSource(baseName);
            if (qualified.empty())
                res = keel::format("built-in ({})", baseName);
            else
                res.assign(qualified);
        } else {
            bool found = false;
            const bool hasNonMExt = (qname.find('.') != keel::kInvalidIndex && qname.as_ref() == baseName);
            const keel::String candName = hasNonMExt ? qname.clone(mr) : keel::format("{}.m", baseName);
            try {
                auto rp = ctx.engine->resolvePath(candName);
                if (rp.fs && rp.fs->exists(rp.path)) {
                    res.assign(rp.path);
                    found = true;
                }
            } catch (...) {}
            if (!found) {
                for (const auto &dir : coreEngine(ctx).path()) {
                    keel::String p = dir.clone(mr);
                    if (!p.empty() && p.back() != '/' && p.back() != '\\') p.push_back('/');
                    p.append(candName);
                    try {
                        auto rp = ctx.engine->resolvePath(p);
                        if (rp.fs && rp.fs->exists(rp.path)) {
                            res.assign(rp.path);
                            found = true;
                            break;
                        }
                    } catch (...) {}
                }
            }
            if (!found) {
                isFound = false;
                res = keel::format("'{}' not found.", qname);
            }
        }
    }

    if (nargout == 0) {
        res.push_back('\n');
        coreEngine(ctx).outputText(res);
        outs[0] = Value();
    } else {
        outs[0] = Value::fromString(isFound ? res.as_ref() : keel::StringRef(""), mr);
    }
}

void builtin_addpath(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                     CallContext &ctx)
{
    for (const auto &a : args) {
        if (a.isChar()) coreEngine(ctx).addPath(a.toString());
    }
    outs[0] = Value();
}

void builtin_rmpath(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                    CallContext &ctx)
{
    for (const auto &a : args) {
        if (a.isChar()) coreEngine(ctx).rmPath(a.toString());
    }
    outs[0] = Value();
}

void builtin_path(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                  CallContext &ctx)
{
    auto *mr = ctx.engine->allocator();
    if (args.empty()) {
        const auto &paths = coreEngine(ctx).path();
        if (nargout == 0) {
            keel::String out(mr);
            for (const auto &p : paths) {
                out.append(p);
                out.push_back('\n');
            }
            coreEngine(ctx).outputText(out);
            outs[0] = Value();
        } else {
            keel::String out(mr);
            for (keel::usize i = 0; i < paths.size(); ++i) {
                if (i) out.push_back('\n');
                out.append(paths[i]);
            }
            outs[0] = Value::fromString(out, mr);
        }
        return;
    }
    auto current = coreEngine(ctx).path().clone(mr);
    for (const auto &p : current) coreEngine(ctx).rmPath(p);
    for (const auto &a : args) {
        if (a.isChar()) coreEngine(ctx).addPath(a.toString());
    }
    outs[0] = Value();
}

void builtin_rehash(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs,
                    CallContext &ctx)
{
    coreEngine(ctx).rehashMFiles();
    outs[0] = Value();
}

void builtin_version(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs,
                     CallContext &ctx)
{
    outs[0] = Value::fromString(numkit::buildTimestamp(), ctx.engine->allocator());
}

void builtin_delete(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                    CallContext &ctx)
{
    for (const auto &a : args) {
        if (a.isObject() && a.objectCount() > 0) {
            if (coreEngine(ctx).notifyAttachmentsDeleteObject(a))
                continue;
            if (a.objectIsHandle()) {
                coreEngine(ctx).deleteHandleObject(a);
                continue;
            }
        } else if (a.isObject() && a.objectIsHandle()) {
            continue;
        }
        if (a.isNumeric() || a.isEmpty())
            continue;
        if (!a.isText())
            throw numkit::Error("delete: filename must be a string");
        keel::String p = a.toString();
        auto rp = ctx.engine->resolvePath(p);
        if (!rp.fs)
            throw numkit::Error(keel::format("delete: cannot resolve '{}'", p).c_str());
        rp.fs->unlink(rp.path);
    }
    outs[0] = Value();
}

void builtin_formatteddisplaytext(keel::ArrayRef<Value> args, keel::usize,
                                  keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty())
        throw numkit::Error("formatteddisplaytext requires 1 argument");
    if (args[0].isObject()) {
        outs[0] = Value::fromString(coreEngine(ctx).formatObjectDisplay("", args[0]),
                                    ctx.engine->allocator());
        return;
    }
    outs[0] = Value::fromString(args[0].formatDisplay(""), ctx.engine->allocator());
}

void builtin_format(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                    CallContext &)
{
    if (!args.empty()) {
        if (!args[0].isText())
            throw numkit::Error("format: argument must be a string");
        static constexpr keel::StringRef kKnown[] = {
            "short", "long", "compact", "loose",
            "shortg", "longg", "shorte", "longe",
            "shorteng", "longeng", "rat", "hex", "bank", "+", "default"
        };
        const keel::String s = args[0].toString();
        if (!s.is_one_of_ignore_ascii_case(keel::ArrayRef<keel::StringRef>(kKnown)))
            throw numkit::Error(
                keel::format("format: unrecognised format spec '{}'", s).c_str());
    }
    outs[0] = Value();
}

void builtin_profile(keel::ArrayRef<Value>, keel::usize nargout, keel::MutArrayRef<Value> outs,
                     CallContext &ctx)
{
    if (nargout >= 1) {
        auto *mr = ctx.engine->allocator();
        Value s = Value::structure(mr);
        s.field("FunctionTable") = Value::structArray(0, 1, mr);
        s.field("ProfilerStatus") = Value::fromString("off", mr);
        outs[0] = keel::move(s);
    } else {
        outs[0] = Value();
    }
}

} // namespace

void registerEnvAndProcessRuntime(Engine &engine)
{
    engine.registerFunction("setenv",               &rt_setenv);
    engine.registerFunction("getenv",               &rt_getenv);
    engine.registerFunction("loadmodule",           &rt_loadmodule);
    engine.registerFunction("loadedmodules",        &rt_loadedmodules);

    engine.registerFunction("system",               &sys::bindMulti<"system", 1u, 2u, 2u, &systemCmd>);
    engine.registerFunction("runNative",            &sys::bindMulti<"runNative", 1u, 1u, 2u, &runNative>);

    engine.registerFunction("iskeyword",            &builtin_iskeyword);
    engine.registerFunction("isvarname",            &builtin_isvarname);
    engine.registerFunction("nargchk",              &builtin_nargchk);
    engine.registerFunction("narginchk",            &builtin_narginchk);
    engine.registerFunction("nargoutchk",           &builtin_nargoutchk);
    engine.registerFunction("memoize",              &builtin_memoize);
    engine.registerFunction("savepath",             &builtin_savepath);

    engine.registerFunction("clc",                  &builtin_clc);
    engine.registerFunction("home",                 &builtin_clc);
    engine.registerFunction("which",                &builtin_which);
    engine.registerFunction("addpath",              &builtin_addpath);
    engine.registerFunction("rmpath",               &builtin_rmpath);
    engine.registerFunction("path",                 &builtin_path);
    engine.registerFunction("rehash",               &builtin_rehash);
    engine.registerFunction("version",              &builtin_version);
    engine.registerFunction("delete",               &builtin_delete);
    engine.registerFunction("formatteddisplaytext", &builtin_formatteddisplaytext);
    engine.registerFunction("format",               &builtin_format);
    engine.registerFunction("edit",                 &builtin_noop);
    engine.registerFunction("diary",                &builtin_noop);
    engine.registerFunction("echo",                 &builtin_noop);
    engine.registerFunction("profile",              &builtin_profile);
    engine.registerFunction("dbstop",               &builtin_noop);
    engine.registerFunction("dbclear",              &builtin_noop);
    engine.registerFunction("dbstatus",             &builtin_noop);
    engine.registerFunction("dbcont",               &builtin_noop);
    engine.registerFunction("dbquit",               &builtin_noop);
    engine.registerFunction("keyboard",             &builtin_noop);
}

} // namespace numkit::lang
