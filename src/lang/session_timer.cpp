// src/lang/session_timer.cpp
//
// Engine-coupled session timing & pause builtins (`pause`, `tic`, `toc`).

#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/time.h>
#include <numkit/core/engine.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "lang/lang_internal.hpp"

namespace numkit::lang {

namespace {

void builtin_pause(keel::ArrayRef<Value> args, keel::usize nargout,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0u, 1u, "pause");
    auto &eng = coreEngine(ctx);
    const bool wasEnabled = eng.pauseEnabled();
    if (!args.empty() && args[0].isText()) {
        const char *prev = wasEnabled ? "on" : "off";
        keel::String mode = args[0].toString();
        mode.to_ascii_lower_in_place();
        if (mode == "off") {
            eng.setPauseEnabled(false);
        } else if (mode == "on") {
            eng.setPauseEnabled(true);
        }
        if (nargout > 0u || mode == "query") {
            outs[0] = Value::fromString(prev, ctx.engine->allocator());
        } else {
            outs[0] = Value();
        }
        return;
    }
    const keel::f64 s = args.empty() ? 0.0 : args[0].toScalar();
    eng.checkCancelledNow();
    if (wasEnabled && s > 0.0) {
        if (keel::is_inf(s)) {
            for (;;) {
                eng.checkCancelledNow();
                keel::sleep_ms(10u);
            }
        }
        const keel::u64 startNs = keel::monotonic_ns();
        const keel::f64 clampedSec = keel::min(s, 3.1536e9); // 100 years max safe u64
        const keel::u64 targetNs = startNs + keel::as<keel::u64>(clampedSec * 1e9);
        for (;;) {
            eng.checkCancelledNow();
            const keel::u64 nowNs = keel::monotonic_ns();
            if (nowNs >= targetNs) {
                break;
            }
            const keel::u64 remNs = targetNs - nowNs;
            const keel::u64 stepNs = keel::min<keel::u64>(remNs, 10000000ULL); // 10 ms slice
            keel::sleep_ns(stepNs);
        }
    }
    outs[0] = Value();
}

void builtin_tic(keel::ArrayRef<Value> args, keel::usize nargout,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0u, 0u, "tic");
    const keel::u64 nowNs = keel::monotonic_ns();
    coreEngine(ctx).setTicTimer(nowNs);
    if (nargout > 0u) {
        const keel::f64 id = keel::as<keel::f64>(nowNs / 1000ULL);
        outs[0] = Value::scalar(id, ctx.engine->allocator());
    } else {
        outs[0] = Value();
    }
}

void builtin_toc(keel::ArrayRef<Value> args, keel::usize nargout,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0u, 1u, "toc");
    const keel::u64 nowNs = keel::monotonic_ns();
    keel::u64 startNs = 0ULL;
    if (!args.empty() && args[0].isScalar()) {
        const keel::f64 v = args[0].toScalar();
        startNs = (v > 0.0) ? keel::as<keel::u64>(v) * 1000ULL : 0ULL;
    } else if (coreEngine(ctx).ticWasCalled()) {
        startNs = coreEngine(ctx).ticTimer();
    } else {
        throw numkit::Error("toc: You must call 'tic' before calling 'toc'.");
    }
    const keel::f64 elapsed = (nowNs >= startNs) ? keel::as<keel::f64>(nowNs - startNs) * 1e-9 : 0.0;
    if (nargout > 0u) {
        outs[0] = Value::scalar(elapsed, ctx.engine->allocator());
    } else {
        coreEngine(ctx).outputText(keel::format("Elapsed time is {} seconds.\n", elapsed));
        outs[0] = Value();
    }
}

} // namespace

void registerSessionTimerBuiltins(Engine &engine)
{
    engine.registerFunction("pause", &builtin_pause);
    engine.registerFunction("tic",   &builtin_tic);
    engine.registerFunction("toc",   &builtin_toc);
}

} // namespace numkit::lang
