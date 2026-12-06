#pragma once
#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/time.h>
#include <keel/utf8.h>
#include <numkit/builtin/timefun.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <cstdio>
#include <cstdlib>

namespace numkit::builtin {
static inline keel::f64 civilToSerial(keel::f64 yd, keel::f64 md, keel::f64 dd, keel::f64 hd, keel::f64 mind, keel::f64 sd) {
    keel::f64 dInt;
    const keel::f64 dFrac = keel::modf(dd, &dInt);
    keel::i64 y = keel::as<keel::i64>(keel::floor(yd));
    keel::i64 m = keel::as<keel::i64>(keel::floor(md));
    keel::i64 d = keel::as<keel::i64>(dInt);
    if (m <= 2) y -= 1;
    const keel::i64 era = (y < 0 ? y - 399 : y) / 400;
    const keel::i64 yoe = y - era * 400;
    const keel::i64 doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const keel::i64 doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const keel::i64 days = era * 146097 + doe - 719468;
    const keel::f64 frac = (hd * 3600.0 + mind * 60.0 + sd) / 86400.0 + dFrac;
    return keel::as<keel::f64>(days) + 719529.0 + frac;
}

static inline void civilFromDays(keel::i64 z, keel::i64 &Y, keel::i32 &M, keel::i32 &D) {
    z += 719468;
    const keel::i64 era = (z >= 0 ? z : z - 146096) / 146097;
    const keel::i64 doe = z - era * 146097;
    const keel::i64 yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const keel::i64 y = yoe + era * 400;
    const keel::i64 doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const keel::i64 mp = (5 * doy + 2) / 153;
    D = keel::as<keel::i32>(doy - (153 * mp + 2) / 5 + 1);
    M = keel::as<keel::i32>(mp < 10 ? mp + 3 : mp - 9);
    Y = y + (M <= 2 ? 1 : 0);
}

static inline void extractTime(keel::f64 frac, keel::i32 &H, keel::i32 &MI, keel::f64 &S) {
    const keel::f64 total_ms = keel::round(frac * 86400.0 * 1.0e3);
    keel::i64 ms = keel::as<keel::i64>(total_ms);
    H  = keel::as<keel::i32>(ms / 3600000LL); ms %= 3600000LL;
    MI = keel::as<keel::i32>(ms / 60000LL);   ms %= 60000LL;
    S  = keel::as<keel::f64>(ms) / 1.0e3;
}

static inline void serialToCivil(keel::f64 serial, keel::f64 &yd, keel::f64 &md, keel::f64 &dd, keel::f64 &hd, keel::f64 &mind, keel::f64 &sd) {
    if (serial == 0.0) {
        yd = 0; md = 0; dd = 0; hd = 0; mind = 0; sd = 0;
        return;
    }
    const keel::f64 floored = keel::floor(serial);
    const keel::i64 days = keel::as<keel::i64>(floored);
    const keel::f64 frac = serial - floored;
    const keel::i64 z = days - 719529;
    keel::i64 Y; keel::i32 M, D, H, MI; keel::f64 S;
    civilFromDays(z, Y, M, D);
    extractTime(frac, H, MI, S);
    if (S >= 60.0) { S -= 60.0; ++MI; }
    if (MI >= 60)  { MI -= 60;  ++H;  }
    if (H  >= 24)  { H  -= 24; civilFromDays(z + 1, Y, M, D); }
    yd = keel::as<keel::f64>(Y);
    md = keel::as<keel::f64>(M);
    dd = keel::as<keel::f64>(D);
    hd = keel::as<keel::f64>(H);
    mind = keel::as<keel::f64>(MI);
    sd = S;
}

static constexpr keel::f64 kJDFromSerial  = 1721058.5;
static constexpr keel::f64 kMJDFromSerial = -678942.0;


} // namespace numkit::builtin
