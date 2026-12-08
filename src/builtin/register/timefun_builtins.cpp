// src/builtin/register/builtin_timefun.cpp
// Scalar and legacy date/time registrations + BuiltinClass dispatch.

#include "timefun_internal.hpp"

namespace numkit::builtin::detail {

namespace {

using namespace timefun;

void builtin_clock(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 0, "clock");
    outs[0] = numkit::builtin::clock(ctx.engine->allocator());
}

void builtin_date(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
              CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 0, "date");
    outs[0] = Value::fromString(numkit::builtin::date(), ctx.engine->allocator());
}

void builtin_pause(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
               CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 1, "pause");
    auto &eng = coreEngine(ctx);
    const bool wasEnabled = eng.pauseEnabled();
    if (!args.empty() && args[0].isText()) {
        const char *prev = wasEnabled ? "on" : "off";
        keel::String mode = args[0].toString();
        mode.to_ascii_lower_in_place();
        if (mode == "off") eng.setPauseEnabled(false);
        else if (mode == "on") eng.setPauseEnabled(true);
        if (nargout > 0 || mode == "query") {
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
                keel::sleep_ms(10);
            }
        }
        const keel::u64 startNs = keel::monotonic_ns();
        const keel::f64 clampedSec = keel::min(s, 3.1536e9); // 100 years max safe u64
        const keel::u64 targetNs = startNs + keel::as<keel::u64>(clampedSec * 1e9);
        for (;;) {
            eng.checkCancelledNow();
            const keel::u64 nowNs = keel::monotonic_ns();
            if (nowNs >= targetNs)
                break;
            const keel::u64 remNs = targetNs - nowNs;
            const keel::u64 stepNs = keel::min<keel::u64>(remNs, 10000000ULL); // 10 ms slice
            keel::sleep_ns(stepNs);
        }
    }
    outs[0] = Value();
}

void builtin_tic(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
             CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 0, "tic");
    const keel::u64 nowNs = keel::monotonic_ns();
    coreEngine(ctx).setTicTimer(nowNs);
    if (nargout > 0) {
        const keel::f64 id = keel::as<keel::f64>(nowNs / 1000ULL);
        outs[0] = Value::scalar(id, ctx.engine->allocator());
    } else {
        outs[0] = Value();
    }
}

void builtin_toc(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
             CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 1, "toc");
    const keel::u64 nowNs = keel::monotonic_ns();
    keel::u64 startNs = 0;
    if (!args.empty() && args[0].isScalar()) {
        const keel::f64 v = args[0].toScalar();
        startNs = (v > 0.0) ? keel::as<keel::u64>(v) * 1000ULL : 0ULL;
    } else if (coreEngine(ctx).ticWasCalled()) {
        startNs = coreEngine(ctx).ticTimer();
    } else {
        throw numkit::Error("toc: You must call 'tic' before calling 'toc'.");
    }
    const keel::f64 elapsed = (nowNs >= startNs) ? keel::as<keel::f64>(nowNs - startNs) * 1e-9 : 0.0;
    if (nargout > 0) {
        outs[0] = Value::scalar(elapsed, ctx.engine->allocator());
    } else {
        coreEngine(ctx).outputText(keel::format("Elapsed time is %g seconds.\n", elapsed));
        outs[0] = Value();
    }
}

void builtin_cputime(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 0, "cputime");
    outs[0] = Value::scalar(numkit::builtin::cputime(), ctx.engine->allocator());
}

void builtin_now(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
             CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 0, "now");
    outs[0] = Value::scalar(numkit::builtin::now(), ctx.engine->allocator());
}

void builtin_etime(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &ctx) {
    argcheck::checkNargin(args.size(), 2, 2, "etime");
    outs[0] = numkit::builtin::etime(args[0], args[1], ctx.engine->allocator());
}

void builtin_weeknum(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 3, "weeknum");
    outs[0] = numkit::builtin::weeknum(args, ctx.engine->allocator());
}

void builtin_addtodate(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                   CallContext &ctx) {
    argcheck::checkNargin(args.size(), 3, 3, "addtodate");
    outs[0] = numkit::builtin::addtodate(args[0], args[1].toScalar(), args[2].toString(),
                                         ctx.engine->allocator());
}

void builtin_datenum(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 6, "datenum");
    outs[0] = numkit::builtin::datenum(args, ctx.engine->allocator());
}

void builtin_weekday(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 3, "weekday");
    auto *mr = ctx.engine->allocator();
    outs[0] = numkit::builtin::weekday(args[0], mr);
    if (nargout > 1) {
        bool wantLong = false;
        if (args.size() >= 2 && args[1].isText()) {
            keel::String fmt = args[1].toString();
            fmt.to_ascii_lower_in_place();
            if (fmt == "long")
                wantLong = true;
            else if (fmt != "short")
                throw numkit::Error("weekday: format must be 'short' or 'long'");
        }
        static const char *kShort[7] = {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
        static const char *kLong[7] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
        if (args[0].isEmpty()) {
            outs[1] = Value::matrix(0, 0, ValueType::CHAR, mr);
            return;
        }
        if (!args[0].isNumeric() && !args[0].isLogical() && !args[0].isChar())
            throw numkit::Error("weekday: input must be a numeric date number",
                                0, 0, "weekday", "", "numkit:weekday:invalidInput");
        keel::f64 dval = 0.0;
        if (args[0].numel() == 1) {
            dval = args[0].toScalar();
        } else {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            dval = args[0].viewDouble(scratch)[0];
        }
        if (!keel::is_finite(dval)) {
            outs[1] = Value::fromString("", mr);
            return;
        }
        keel::i64 f = keel::as<keel::i64>(keel::floor(dval)) - 2;
        keel::i64 r = f % 7;
        if (r < 0) r += 7;
        keel::i32 dayIdx = keel::as<keel::i32>(r) + 1;
        outs[1] = Value::fromString(wantLong ? kLong[dayIdx - 1] : kShort[dayIdx - 1], mr);
    }
}

void builtin_juliandate(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                    CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 6, "juliandate");
    outs[0] = numkit::builtin::juliandate(args, ctx.engine->allocator());
}

void builtin_eomday(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                CallContext &ctx) {
    argcheck::checkNargin(args.size(), 2, 2, "eomday");
    outs[0] = numkit::builtin::eomday(args[0], args[1], ctx.engine->allocator());
}

void builtin_calendar(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                  CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 2, "calendar");
    outs[0] = numkit::builtin::calendar(args, ctx.engine->allocator());
}

void builtin_datestr(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 3, "datestr");
    outs[0] = numkit::builtin::datestr(args, ctx.engine->allocator());
}

void builtin_datevec(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 3, "datevec");
    auto *mr = ctx.engine->allocator();
    Value dv = numkit::builtin::datevec(args, mr);
    if (nargout <= 1) {
        outs[0] = keel::move(dv);
    } else {
        const keel::usize N = dv.dims().rows();
        const keel::f64 *o = dv.doubleData();
        for (keel::usize c = 0; c < keel::min(nargout, keel::usize(6)); ++c) {
            if (N == 1) {
                outs[c] = Value::scalar(o[c * N], mr);
            } else {
                auto col = Value::matrix(N, 1, ValueType::DOUBLE, mr);
                keel::f64 *p = col.doubleDataMut();
                for (keel::usize i = 0; i < N; ++i)
                    p[i] = o[i + c * N];
                outs[c] = keel::move(col);
            }
        }
    }
}

void builtin_yyyymmdd(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                  CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 1, "yyyymmdd");
    outs[0] = numkit::builtin::yyyymmdd(args, ctx.engine->allocator());
}

void builtin_mjuliandate(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                     CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 6, "mjuliandate");
    outs[0] = numkit::builtin::mjuliandate(args, ctx.engine->allocator());
}

void builtin_seconds(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    outs[0] = constructDurationFromUnit(args, 1.0, "s", "seconds", ctx.engine->allocator());
}

void builtin_milliseconds(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                      CallContext &ctx) {
    outs[0] = constructDurationFromUnit(args, 0.001, "s", "milliseconds", ctx.engine->allocator());
}

void builtin_minutes(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    outs[0] = constructDurationFromUnit(args, 60.0, "m", "minutes", ctx.engine->allocator());
}

void builtin_hours(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &ctx) {
    outs[0] = constructDurationFromUnit(args, 3600.0, "h", "hours", ctx.engine->allocator());
}

void builtin_days(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
              CallContext &ctx) {
    outs[0] = constructDurationFromUnit(args, kSecondsPerDay, "d", "days", ctx.engine->allocator());
}

void builtin_years(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &ctx) {
    outs[0] = constructDurationFromUnit(args, kSecondsPerYear, "y", "years", ctx.engine->allocator());
}

void builtin_caldays(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    outs[0] = constructCalDurFromUnit(args, 0, 1, "caldays", ctx.engine->allocator());
}

void builtin_calweeks(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                  CallContext &ctx) {
    outs[0] = constructCalDurFromUnit(args, 0, 7, "calweeks", ctx.engine->allocator());
}

void builtin_calmonths(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                   CallContext &ctx) {
    outs[0] = constructCalDurFromUnit(args, 1, 0, "calmonths", ctx.engine->allocator());
}

void builtin_calquarters(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                     CallContext &ctx) {
    outs[0] = constructCalDurFromUnit(args, 3, 0, "calquarters", ctx.engine->allocator());
}

void builtin_calyears(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                  CallContext &ctx) {
    outs[0] = constructCalDurFromUnit(args, 12, 0, "calyears", ctx.engine->allocator());
}

void builtin_isdatetime(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                    CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 1, "isdatetime");
    outs[0] = Value::logicalScalar(
        args[0].isObject() && args[0].objectClassNameRef() == "datetime",
        ctx.engine->allocator());
}

void builtin_isduration(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                    CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 1, "isduration");
    outs[0] = Value::logicalScalar(
        args[0].isObject() && args[0].objectClassNameRef() == "duration",
        ctx.engine->allocator());
}

void builtin_iscalendarduration(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                            CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 1, "iscalendarduration");
    outs[0] = Value::logicalScalar(
        args[0].isObject() && args[0].objectClassNameRef() == "calendarDuration",
        ctx.engine->allocator());
}

void builtin_isnat(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 1, "isnat");
    auto *mr = ctx.engine->allocator();
    if (!args[0].isObject() || args[0].objectClassNameRef() != "datetime") {
        outs[0] = Value::logicalScalar(false, mr);
        return;
    }
    const keel::usize n = args[0].objectCount();
    if (n == 1) {
        const auto *p = dtElem(args[0], 0);
        outs[0] = Value::logicalScalar(!p || !keel::is_finite(p->serialDay), mr);
        return;
    }
    Value out = args[0].dims().isEmpty()
                    ? Value::forDims(args[0].dims(), ValueType::LOGICAL, mr)
                    : Value::forDimsUninit(args[0].dims(), ValueType::LOGICAL, mr);
    keel::u8 *dst = out.logicalDataMut();
    for (keel::usize i = 0; i < n; ++i) {
        const auto *p = dtElem(args[0], i);
        dst[i] = (!p || !keel::is_finite(p->serialDay)) ? 1 : 0;
    }
    outs[0] = keel::move(out);
}

void builtin_nat(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
             CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 4, "NaT");
    auto *mr = ctx.engine->allocator();
    keel::usize r = 1, c = 1;
    if (args.size() == 1 && args[0].isNumeric()) {
        if (args[0].isEmpty()) {
            r = 0;
            c = 0;
        } else if (args[0].numel() == 1) {
            r = c = argcheck::arrayDim(args[0], "NaT");
        } else {
            argcheck::arrayDimReal(args[0], "NaT");
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> dv = args[0].viewDouble(scratch);
            r = argcheck::arrayDim(dv[0], "NaT");
            c = argcheck::arrayDim(dv[1], "NaT");
        }
    } else if (args.size() >= 2 && args[0].isNumeric() && args[1].isNumeric()) {
        r = argcheck::arrayDim(args[0], "NaT");
        c = argcheck::arrayDim(args[1], "NaT");
    }
    keel::Array<keel::f64> nats(mr);
    nats.assign(r * c, keel::Limits<keel::f64>::quiet_nan());
    outs[0] = makeDatetimeArray(Dims(r, c), nats.as_ref(), "", "", mr);
}

struct TimefunRegEntry {
    const char *name;
    void (*fn)(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext &);
};

constexpr TimefunRegEntry kTimefunFns[] = {
    {"clock",              &builtin_clock},
    {"date",               &builtin_date},
    {"pause",              &builtin_pause},
    {"tic",                &builtin_tic},
    {"toc",                &builtin_toc},
    {"cputime",            &builtin_cputime},
    {"now",                &builtin_now},
    {"etime",              &builtin_etime},
    {"weeknum",            &builtin_weeknum},
    {"addtodate",          &builtin_addtodate},
    {"datenum",            &builtin_datenum},
    {"weekday",            &builtin_weekday},
    {"juliandate",         &builtin_juliandate},
    {"eomday",             &builtin_eomday},
    {"calendar",           &builtin_calendar},
    {"datestr",            &builtin_datestr},
    {"datevec",            &builtin_datevec},
    {"yyyymmdd",           &builtin_yyyymmdd},
    {"mjuliandate",        &builtin_mjuliandate},
    {"seconds",            &builtin_seconds},
    {"milliseconds",       &builtin_milliseconds},
    {"minutes",            &builtin_minutes},
    {"hours",              &builtin_hours},
    {"days",               &builtin_days},
    {"years",              &builtin_years},
    {"caldays",            &builtin_caldays},
    {"calweeks",           &builtin_calweeks},
    {"calmonths",          &builtin_calmonths},
    {"calquarters",        &builtin_calquarters},
    {"calyears",           &builtin_calyears},
    {"isdatetime",         &builtin_isdatetime},
    {"isduration",         &builtin_isduration},
    {"iscalendarduration", &builtin_iscalendarduration},
    {"isnat",              &builtin_isnat},
    {"NaT",                &builtin_nat},
};

} // namespace

void register_timefun(Engine &engine)
{
    for (const auto &entry : kTimefunFns)
        engine.registerFunction(entry.name, entry.fn);

    timefun::register_duration_and_caldur_classes(engine);
    timefun::register_datetime_class(engine);
}

} // namespace numkit::builtin::detail
