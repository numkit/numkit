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

namespace numkit::builtin {

// ── Proleptic Gregorian civil calendar <-> serial day helpers ───────────────
// In the reference engine's serial date system:
//   0000-01-01 00:00:00 is serial day 1.0
//   1970-01-01 00:00:00 is serial day 719529.0
// Howard Hinnant's civil_from_days / days_from_civil uses 1970-01-01 = 0.
inline constexpr keel::f64 kEpochSerialDay = 719529.0;
inline constexpr keel::f64 kSecondsPerDay  = 86400.0;
inline constexpr keel::f64 kSecondsPerYear = 365.2425 * 86400.0;
inline constexpr keel::f64 kJDFromSerial   = 1721058.5;
inline constexpr keel::f64 kMJDFromSerial  = -678942.0;

inline keel::i64 daysFromCivil(keel::i64 y, keel::i64 m, keel::i64 d) noexcept
{
    // Normalize month overflow/underflow into year
    keel::i64 m0 = m - 1;
    keel::i64 yAdj = y + (m0 >= 0 ? m0 / 12 : (m0 - 11) / 12);
    keel::i64 mAdj = m0 - (yAdj - y) * 12 + 1;
    y = yAdj;
    m = mAdj;
    y -= (m <= 2) ? 1 : 0;
    const keel::i64 era = (y >= 0 ? y : y - 399) / 400;
    const keel::u32 yoe = keel::as<keel::u32>(y - era * 400);
    const keel::u32 doy = (153 * (keel::as<keel::u32>(m) + (m > 2 ? -3 : 9)) + 2) / 5;
    const keel::u32 doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + keel::as<keel::i64>(doe) - 719468 + (d - 1);
}

inline void civilFromDays(keel::i64 z, keel::i64 &y, keel::i64 &m, keel::i64 &d) noexcept
{
    z += 719468;
    const keel::i64 era = (z >= 0 ? z : z - 146096) / 146097;
    const keel::u32 doe = keel::as<keel::u32>(z - era * 146097);
    const keel::u32 yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = keel::as<keel::i64>(yoe) + era * 400;
    const keel::u32 doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const keel::u32 mp = (5 * doy + 2) / 153;
    d = keel::as<keel::i64>(doy - (153 * mp + 2) / 5 + 1);
    m = keel::as<keel::i64>(mp) + (mp < 10 ? 3 : -9);
    y += (m <= 2) ? 1 : 0;
}

inline void civilFromDays(keel::i64 z, keel::i64 &Y, keel::i32 &M, keel::i32 &D) noexcept
{
    keel::i64 m64 = 0;
    keel::i64 d64 = 0;
    civilFromDays(z, Y, m64, d64);
    M = keel::as<keel::i32>(m64);
    D = keel::as<keel::i32>(d64);
}

inline bool isLeapYear(keel::i64 y) noexcept
{
    return (y % 4 == 0) && (y % 100 != 0 || y % 400 == 0);
}

inline constexpr keel::i64 kDaysInMonth[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};

inline keel::i64 daysInMonth(keel::i64 y, keel::i64 m) noexcept
{
    keel::i64 m0 = ((m - 1) % 12 + 12) % 12;
    if (m0 == 1 && isLeapYear(y))
        return 29;
    return kDaysInMonth[m0];
}

inline keel::f64 composeSerialDay(keel::f64 Y, keel::f64 M, keel::f64 D,
                                  keel::f64 H = 0.0, keel::f64 MI = 0.0, keel::f64 S = 0.0) noexcept
{
    if (keel::is_nan(Y) || keel::is_nan(M) || keel::is_nan(D)
        || keel::is_nan(H) || keel::is_nan(MI) || keel::is_nan(S))
        return keel::kNaN;
    keel::i64 yi = keel::as<keel::i64>(keel::floor(Y));
    keel::i64 mi = keel::as<keel::i64>(keel::floor(M));
    keel::i64 di = keel::as<keel::i64>(keel::floor(D));
    keel::f64 fracD = (D - keel::as<keel::f64>(di))
                   + (H * 3600.0 + MI * 60.0 + S) / kSecondsPerDay;
    keel::i64 daysSince1970 = daysFromCivil(yi, mi, di);
    return keel::as<keel::f64>(daysSince1970) + kEpochSerialDay + fracD;
}

struct CivilDateTime
{
    keel::i64 year = 0, month = 1, day = 1, hour = 0, minute = 0;
    keel::f64 second = 0.0;
    bool isNaT = false;
};

inline CivilDateTime decomposeSerialDay(keel::f64 serialDay) noexcept
{
    CivilDateTime out;
    if (!keel::is_finite(serialDay)) {
        out.isNaT = true;
        return out;
    }
    // Round to nearest millisecond to avoid FP drift in H:MI:S extraction
    keel::f64 shifted = serialDay - kEpochSerialDay;
    keel::i64 wholeDays = keel::as<keel::i64>(keel::floor(shifted));
    keel::f64 remSec = (shifted - keel::as<keel::f64>(wholeDays)) * kSecondsPerDay;
    keel::f64 roundedMs = keel::round(remSec * 1000.0);
    if (roundedMs >= 86400000.0) {
        wholeDays += 1;
        roundedMs -= 86400000.0;
    } else if (roundedMs < 0.0) {
        wholeDays -= 1;
        roundedMs += 86400000.0;
    }
    civilFromDays(wholeDays, out.year, out.month, out.day);
    keel::i64 totalWholeSec = keel::as<keel::i64>(roundedMs / 1000.0);
    keel::f64 msPart = roundedMs - keel::as<keel::f64>(totalWholeSec) * 1000.0;
    out.hour = totalWholeSec / 3600;
    out.minute = (totalWholeSec % 3600) / 60;
    out.second = keel::as<keel::f64>(totalWholeSec % 60) + msPart / 1000.0;
    return out;
}

inline keel::f64 civilToSerial(keel::f64 yd, keel::f64 md, keel::f64 dd,
                               keel::f64 hd, keel::f64 mind, keel::f64 sd) noexcept
{
    return composeSerialDay(yd, md, dd, hd, mind, sd);
}

inline void serialToCivil(keel::f64 serial, keel::f64 &yd, keel::f64 &md, keel::f64 &dd,
                          keel::f64 &hd, keel::f64 &mind, keel::f64 &sd) noexcept
{
    if (serial == 0.0) {
        yd = 0; md = 0; dd = 0; hd = 0; mind = 0; sd = 0;
        return;
    }
    CivilDateTime c = decomposeSerialDay(serial);
    if (c.isNaT) {
        yd = keel::kNaN; md = keel::kNaN; dd = keel::kNaN;
        hd = keel::kNaN; mind = keel::kNaN; sd = keel::kNaN;
        return;
    }
    yd = keel::as<keel::f64>(c.year);
    md = keel::as<keel::f64>(c.month);
    dd = keel::as<keel::f64>(c.day);
    hd = keel::as<keel::f64>(c.hour);
    mind = keel::as<keel::f64>(c.minute);
    sd = c.second;
}

} // namespace numkit::builtin
