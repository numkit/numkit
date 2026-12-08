#include "dates_detail.hpp"

namespace numkit::builtin {

Value etime(const Value &t2, const Value &t1, keel::Allocator *mr) {
    const keel::usize r2 = t2.dims().rows(), c2 = t2.dims().cols();
    const keel::usize r1 = t1.dims().rows(), c1 = t1.dims().cols();
    if (c2 != 6 || c1 != 6)
        throw numkit::Error("etime: date vectors must have 6 columns [Y M D H MI S]");
    if (r1 != r2 && r1 != 1 && r2 != 1)
        throw numkit::Error("etime: t2 and t1 must have the same number of rows (or one a single row)");
    const keel::usize N = keel::max(r1, r2);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto v2 = t2.viewDouble(scratch);
    const auto v1 = t1.viewDouble(scratch);
    auto comp = [](const keel::ArrayRef<keel::f64> &v, keel::usize nr, keel::usize row, keel::usize col) {
        return v[row + col * nr];
    };

    auto out = Value::matrix(N, 1, ValueType::DOUBLE, mr);
    keel::f64 *o = out.doubleDataMut();
    for (keel::usize k = 0; k < N; ++k) {
        const keel::usize k2 = (r2 == 1 ? 0 : k);
        const keel::usize k1 = (r1 == 1 ? 0 : k);
        const keel::f64 dDay =
            civilToSerial(comp(v2, r2, k2, 0), comp(v2, r2, k2, 1), comp(v2, r2, k2, 2), 0, 0, 0)
          - civilToSerial(comp(v1, r1, k1, 0), comp(v1, r1, k1, 1), comp(v1, r1, k1, 2), 0, 0, 0);
        const keel::f64 dH  = comp(v2, r2, k2, 3) - comp(v1, r1, k1, 3);
        const keel::f64 dMI = comp(v2, r2, k2, 4) - comp(v1, r1, k1, 4);
        const keel::f64 dS  = comp(v2, r2, k2, 5) - comp(v1, r1, k1, 5);
        o[k] = 86400.0 * dDay + 3600.0 * dH + 60.0 * dMI + dS;
    }
    return out;
}

Value weeknum(keel::ArrayRef<Value> args, keel::Allocator *mr) {
    if (args.empty())
        throw numkit::Error("weeknum: requires a date argument");

    keel::i32 weekStart = 1;
    if (args.size() >= 2 && !args[1].isEmpty())
        weekStart = keel::as<keel::i32>(args[1].toScalar());
    if (weekStart < 1 || weekStart > 7)
        throw numkit::Error("weeknum: WeekStart must be an integer in 1..7 (1=Sunday)");
    bool european = false;
    if (args.size() >= 3 && !args[2].isEmpty())
        european = args[2].toScalar() != 0.0;

    auto civilToSerialSimple = [](keel::i64 y, keel::i64 m, keel::i64 d) {
        if (m <= 2) y -= 1;
        const keel::i64 era = (y < 0 ? y - 399 : y) / 400;
        const keel::i64 yoe = y - era * 400;
        const keel::i64 doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
        const keel::i64 doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        return era * 146097 + doe - 719468 + 719529;
    };
    auto yearOf = [](keel::f64 serial) {
        keel::i64 z = keel::as<keel::i64>(keel::floor(serial)) - 719529 + 719468;
        const keel::i64 era = (z >= 0 ? z : z - 146096) / 146097;
        const keel::i64 doe = z - era * 146097;
        const keel::i64 yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        keel::i64 y = yoe + era * 400;
        const keel::i64 dy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        const keel::i64 mp = (5 * dy + 2) / 153;
        const keel::i64 m = mp < 10 ? mp + 3 : mp - 9;
        if (m <= 2) y += 1;
        return keel::as<keel::i32>(y);
    };
    auto isLeap = [](keel::i32 y) {
        return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    };
    auto wdJan1 = [](keel::i32 y) {
        static const keel::i32 t[] = {0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4};
        const keel::i32 yy = y - 1;
        const keel::i32 dow = ((yy + yy / 4 - yy / 100 + yy / 400 + t[0] + 1) % 7 + 7) % 7;
        return dow + 1;
    };
    auto weekOf = [&](keel::i32 y, keel::i32 doy) {
        const keel::i32 offset = (wdJan1(y) - weekStart + 7) % 7;
        if (!european)
            return (doy - 1 + offset) / 7 + 1;
        const keel::i32 partial = (offset == 0) ? 0 : (7 - offset);
        const keel::i32 firstWS = (offset == 0) ? 1 : (8 - offset);
        if (partial >= 4)
            return (doy - 1 + offset) / 7 + 1;
        if (doy >= firstWS)
            return (doy - firstWS) / 7 + 1;
        const keel::i32 yp = y - 1;
        const keel::i32 doyp = isLeap(yp) ? 366 : 365;
        const keel::i32 offp = (wdJan1(yp) - weekStart + 7) % 7;
        const keel::i32 partp = (offp == 0) ? 0 : (7 - offp);
        const keel::i32 fwp = (offp == 0) ? 1 : (8 - offp);
        if (partp >= 4)
            return (doyp - 1 + offp) / 7 + 1;
        return (doyp - fwp) / 7 + 1;
    };

    const Value &D = args[0];
    const keel::usize nr = D.dims().rows();
    const keel::usize nc = D.dims().cols();
    const keel::usize n = D.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dv = D.viewDouble(scratch);
    auto out = Value::matrix(nr, nc, ValueType::DOUBLE, mr);
    keel::f64 *o = out.doubleDataMut();
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 serial = dv[i];
        const keel::i32 y = yearOf(serial);
        const keel::i32 doy = keel::as<keel::i32>(keel::floor(serial) - civilToSerialSimple(y, 1, 1)) + 1;
        o[i] = keel::as<keel::f64>(weekOf(y, doy));
    }
    return out;
}

Value addtodate(const Value &d, keel::f64 quantity, keel::StringRef unit, keel::Allocator *mr) {
    if (d.numel() != 1)
        throw numkit::Error("addtodate: date number must be a real numeric scalar");
    const keel::f64 serial = d.toScalar();
    const keel::f64 q = quantity;

    keel::f64 result;
    if (unit.equals_ignore_ascii_case("day"))
        result = serial + q;
    else if (unit.equals_ignore_ascii_case("hour"))
        result = serial + q / 24.0;
    else if (unit.equals_ignore_ascii_case("minute"))
        result = serial + q / 1440.0;
    else if (unit.equals_ignore_ascii_case("second"))
        result = serial + q / 86400.0;
    else if (unit.equals_ignore_ascii_case("millisecond"))
        result = serial + q / 86400000.0;
    else if (unit.equals_ignore_ascii_case("month") || unit.equals_ignore_ascii_case("year")) {
        const keel::f64 dayF = keel::floor(serial);
        const keel::f64 frac = serial - dayF;
        const keel::i64 days = keel::as<keel::i64>(dayF) - 719529;
        keel::i64 z = days + 719468;
        const keel::i64 era = (z >= 0 ? z : z - 146096) / 146097;
        const keel::i64 doe = z - era * 146097;
        const keel::i64 yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        keel::i64 Y = yoe + era * 400;
        const keel::i64 doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        const keel::i64 mp = (5 * doy + 2) / 153;
        const keel::i64 D = doy - (153 * mp + 2) / 5 + 1;
        keel::i64 M = mp < 10 ? mp + 3 : mp - 9;
        Y += (M <= 2);

        keel::i64 nY = Y, nM = M;
        if (unit.equals_ignore_ascii_case("month")) {
            keel::i64 tm = (M - 1) + keel::as<keel::i64>(keel::round_i64(q));
            keel::i64 qd = tm / 12, rd = tm % 12;
            if (rd < 0) { qd -= 1; rd += 12; }
            nY = Y + qd;
            nM = rd + 1;
        } else {
            nY = Y + keel::as<keel::i64>(keel::round_i64(q));
        }
        auto leap = [](keel::i64 y) {
            return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
        };
        static const keel::i32 dim[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
        keel::i64 maxD = dim[nM - 1];
        if (nM == 2 && leap(nY)) maxD = 29;
        keel::i64 nD = D < maxD ? D : maxD;
        keel::i64 y2 = nY;
        if (nM <= 2) y2 -= 1;
        const keel::i64 era2 = (y2 < 0 ? y2 - 399 : y2) / 400;
        const keel::i64 yoe2 = y2 - era2 * 400;
        const keel::i64 doy2 = (153 * (nM + (nM > 2 ? -3 : 9)) + 2) / 5 + nD - 1;
        const keel::i64 doe2 = yoe2 * 365 + yoe2 / 4 - yoe2 / 100 + doy2;
        const keel::i64 newDays = era2 * 146097 + doe2 - 719468 + 719529;
        result = keel::as<keel::f64>(newDays) + frac;
    } else {
        throw numkit::Error("addtodate: units must be one of 'year','month','day','hour','minute','second','millisecond'");
    }
    return Value::scalar(result, mr);
}

Value datenum(keel::ArrayRef<Value> args, keel::Allocator *mr) {
    if (args.empty())
        throw numkit::Error("datenum requires at least one argument");

    if (args[0].isCell() || (args[0].isString() && args[0].numel() > 1)) {
        const keel::usize n = args[0].numel();
        auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
        keel::f64 *o = out.doubleDataMut();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<Value> subArgs(args.size(), scratch.allocator());
        for (keel::usize k = 0; k < args.size(); ++k) subArgs[k] = args[k];
        for (keel::usize i = 0; i < n; ++i) {
            subArgs[0] = args[0].isCell() ? args[0].cellAt(i)
                                          : Value::fromString(args[0].stringElem(i), mr);
            o[i] = datenum(keel::ArrayRef<Value>(subArgs.data(), subArgs.size()), mr).toScalar();
        }
        return out;
    }

    if (args[0].isText()) {
        const keel::String sOwned = args[0].toString();
        const keel::StringRef s = sOwned.as_ref();
        static const char *MON3[] = {
            "jan","feb","mar","apr","may","jun",
            "jul","aug","sep","oct","nov","dec"};
        auto tryFmt = [&](keel::StringRef fmt, keel::f64 &Y, keel::f64 &Mo, keel::f64 &D, keel::f64 &H, keel::f64 &MI, keel::f64 &S) -> bool {
            Y = 0; Mo = 1; D = 1; H = 0; MI = 0; S = 0;
            keel::usize si = 0, fi = 0;
            auto readNum = [&](keel::i32 maxD) -> keel::i64 {
                keel::i64 v = 0; keel::i32 n = 0;
                while (si < s.size() && n < maxD && keel::is_ascii_digit(s[si])) {
                    v = v * 10 + (s[si] - '0'); ++si; ++n;
                }
                return n > 0 ? v : -1;
            };
            auto fAt = [&](keel::StringRef tok) {
                return fmt.substr(fi).starts_with(tok);
            };
            while (fi < fmt.size()) {
                if (fAt("yyyy")) {
                    keel::i64 v = readNum(4); if (v < 0) return false; Y = keel::as<keel::f64>(v); fi += 4;
                } else if (fAt("yy")) {
                    keel::i64 v = readNum(2); if (v < 0) return false;
                    const keel::CalendarTime nowCal = keel::local_time();
                    keel::i64 curCent = (keel::as<keel::i64>(nowCal.year) / 100) * 100;
                    Y = keel::as<keel::f64>(curCent + v); fi += 2;
                } else if (fAt("mmmm") || fAt("mmm")) {
                    keel::usize mlen = fAt("mmmm") ? 4 : 3;
                    if (si + 3 > s.size()) return false;
                    const keel::StringRef m3 = s.substr(si, 3);
                    keel::i32 mIdx = -1;
                    for (keel::i32 i = 0; i < 12; ++i) { if (m3.equals_ignore_ascii_case(MON3[i])) { mIdx = i + 1; break; } }
                    if (mIdx < 0) return false;
                    Mo = keel::as<keel::f64>(mIdx); si += 3;
                    if (mlen == 4) { while (si < s.size() && keel::is_ascii_alpha(s[si])) ++si; }
                    fi += mlen;
                } else if (fAt("mm")) {
                    keel::i64 v = readNum(2); if (v < 0) return false; Mo = keel::as<keel::f64>(v); fi += 2;
                } else if (fAt("dd")) {
                    keel::i64 v = readNum(2); if (v < 0) return false; D = keel::as<keel::f64>(v); fi += 2;
                } else if (fAt("HH")) {
                    keel::i64 v = readNum(2); if (v < 0) return false; H = keel::as<keel::f64>(v); fi += 2;
                } else if (fAt("MM")) {
                    keel::i64 v = readNum(2); if (v < 0) return false; MI = keel::as<keel::f64>(v); fi += 2;
                } else if (fAt("SS")) {
                    keel::i64 v = readNum(2); if (v < 0) return false; S = keel::as<keel::f64>(v); fi += 2;
                    if (si < s.size() && (s[si] == '.' || s[si] == ',')) {
                        ++si; keel::f64 scale = 0.1;
                        while (si < s.size() && keel::is_ascii_digit(s[si])) {
                            S += (s[si] - '0') * scale; scale *= 0.1; ++si;
                        }
                    }
                } else {
                    if (si >= s.size() || s[si] != fmt[fi]) return false;
                    ++si; ++fi;
                }
            }
            while (si < s.size() && keel::is_ascii_space(s[si])) ++si;
            return si == s.size();
        };

        keel::f64 Y = 0.0, Mo = 0.0, D = 0.0, H = 0.0, MI = 0.0, S = 0.0;
        if (args.size() >= 2 && args[1].isText()) {
            const keel::String fmtOwned = args[1].toString();
            const keel::StringRef fmt = fmtOwned.as_ref();
            if (tryFmt(fmt, Y, Mo, D, H, MI, S))
                return Value::scalar(civilToSerial(Y, Mo, D, H, MI, S), mr);
            throw numkit::Error(keel::format("datenum: date string does not match format '{}'", fmt).c_str());
        }
        static const char *kAutoFmts[] = {
            "yyyy-mm-dd HH:MM:SS", "yyyy-mm-ddTHH:MM:SS", "yyyy-mm-dd",
            "dd-mmm-yyyy HH:MM:SS", "dd-mmm-yyyy", "yyyy/mm/dd HH:MM:SS", "yyyy/mm/dd",
            "mm/dd/yyyy HH:MM:SS", "mm/dd/yyyy", "HH:MM:SS", "dd-mmmm-yyyy", nullptr
        };
        for (keel::i32 i = 0; kAutoFmts[i]; ++i) {
            if (tryFmt(kAutoFmts[i], Y, Mo, D, H, MI, S))
                return Value::scalar(civilToSerial(Y, Mo, D, H, MI, S), mr);
        }
        throw numkit::Error(keel::format("datenum: could not auto-detect format of date string '{}'", s).c_str());
    }

    if (args.size() == 1) {
        const Value &A = args[0];
        const keel::usize rows = A.dims().rows(), cols = A.dims().cols();
        if (cols == 6 || cols == 3) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto av = A.viewDouble(scratch);
            auto out = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
            keel::f64 *o = out.doubleDataMut();
            for (keel::usize r = 0; r < rows; ++r) {
                keel::f64 Y  = av[r];
                keel::f64 Mo = av[r + rows];
                keel::f64 D  = av[r + 2 * rows];
                keel::f64 H = 0.0, MI = 0.0, S = 0.0;
                if (cols == 6) {
                    H  = av[r + 3 * rows];
                    MI = av[r + 4 * rows];
                    S  = av[r + 5 * rows];
                }
                o[r] = civilToSerial(Y, Mo, D, H, MI, S);
            }
            return out;
        }
        return A;
    }

    if (args.size() != 3 && args.size() != 6)
        throw numkit::Error("datenum: expected 1, 3, or 6 arguments");

    keel::usize N = 1;
    for (const auto &a : args) {
        if (a.numel() > 1) {
            if (N > 1 && a.numel() != N)
                throw numkit::Error("datenum: input vector lengths must match");
            N = a.numel();
        }
    }
    if (N == 1) {
        const keel::f64 h = args.size() == 6 ? args[3].toScalar() : 0.0;
        const keel::f64 mi = args.size() == 6 ? args[4].toScalar() : 0.0;
        const keel::f64 s = args.size() == 6 ? args[5].toScalar() : 0.0;
        return Value::scalar(civilToSerial(args[0].toScalar(), args[1].toScalar(), args[2].toScalar(), h, mi, s), mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> av[6];
    keel::f64 scal[6]{};
    for (keel::usize k = 0; k < args.size(); ++k) {
        if (args[k].numel() == 1) scal[k] = args[k].toScalar();
        else av[k] = args[k].viewDouble(scratch);
    }
    auto pick = [&](keel::usize k, keel::usize i) {
        return args[k].numel() == 1 ? scal[k] : av[k][i];
    };
    auto out = Value::matrix(N, 1, ValueType::DOUBLE, mr);
    keel::f64 *o = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) {
        const keel::f64 y = pick(0, i);
        const keel::f64 m = pick(1, i);
        const keel::f64 d = pick(2, i);
        keel::f64 h = 0.0, mi = 0.0, s = 0.0;
        if (args.size() == 6) {
            h  = pick(3, i);
            mi = pick(4, i);
            s  = pick(5, i);
        }
        o[i] = civilToSerial(y, m, d, h, mi, s);
    }
    return out;
}

Value weekday(const Value &d, keel::Allocator *mr) {
    auto dayIndex = [](keel::f64 val) -> keel::i32 {
        keel::i64 f = keel::as<keel::i64>(keel::floor(val)) - 2;
        keel::i64 r = f % 7;
        if (r < 0) r += 7;
        return keel::as<keel::i32>(r) + 1;
    };
    const keel::usize N = d.numel();
    if (N == 1) {
        return Value::scalar(keel::as<keel::f64>(dayIndex(d.toScalar())), mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dv = d.viewDouble(scratch);
    auto out = Value::matrix(d.dims().rows(), d.dims().cols(), ValueType::DOUBLE, mr);
    keel::f64 *o = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i)
        o[i] = keel::as<keel::f64>(dayIndex(dv[i]));
    return out;
}

Value juliandate(keel::ArrayRef<Value> args, keel::Allocator *mr) {
    if (args.empty())
        throw numkit::Error("juliandate requires at least one argument");
    if (args.size() == 1) {
        const Value &A = args[0];
        if (A.dims().cols() == 6 || A.dims().cols() == 3) {
            Value s = datenum(args, mr);
            keel::f64 *p = s.doubleDataMut();
            for (keel::usize i = 0; i < s.numel(); ++i) p[i] += kJDFromSerial;
            return s;
        }
        const keel::usize R = A.dims().rows(), C = A.dims().cols();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto av = A.viewDouble(scratch);
        auto out = Value::matrix(R, C, ValueType::DOUBLE, mr);
        keel::f64 *o = out.doubleDataMut();
        for (keel::usize i = 0; i < R * C; ++i) o[i] = av[i] + kJDFromSerial;
        return R == 1 && C == 1 ? Value::scalar(o[0], mr) : out;
    }
    Value s = datenum(args, mr);
    keel::f64 *p = s.doubleDataMut();
    for (keel::usize i = 0; i < s.numel(); ++i) p[i] += kJDFromSerial;
    return s;
}

Value mjuliandate(keel::ArrayRef<Value> args, keel::Allocator *mr) {
    if (args.empty())
        throw numkit::Error("mjuliandate requires at least one argument");
    if (args.size() == 1) {
        const Value &A = args[0];
        if (A.dims().cols() == 6 || A.dims().cols() == 3) {
            Value s = datenum(args, mr);
            keel::f64 *p = s.doubleDataMut();
            for (keel::usize i = 0; i < s.numel(); ++i) p[i] += kMJDFromSerial;
            return s;
        }
        const keel::usize R = A.dims().rows(), C = A.dims().cols();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto av = A.viewDouble(scratch);
        auto out = Value::matrix(R, C, ValueType::DOUBLE, mr);
        keel::f64 *o = out.doubleDataMut();
        for (keel::usize i = 0; i < R * C; ++i) o[i] = av[i] + kMJDFromSerial;
        return R == 1 && C == 1 ? Value::scalar(o[0], mr) : out;
    }
    Value s = datenum(args, mr);
    keel::f64 *p = s.doubleDataMut();
    for (keel::usize i = 0; i < s.numel(); ++i) p[i] += kMJDFromSerial;
    return s;
}

Value eomday(const Value &y, const Value &m, keel::Allocator *mr) {
    auto isLeap = [](keel::i64 yr) {
        return (yr % 4 == 0 && yr % 100 != 0) || yr % 400 == 0;
    };
    static const keel::i32 dim[] = {0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    auto eomOne = [&](keel::f64 yr, keel::f64 mo) -> keel::f64 {
        keel::i64 yi = keel::as<keel::i64>(yr);
        keel::i64 mi = keel::as<keel::i64>(mo);
        if (mi < 1 || mi > 12)
            throw numkit::Error("eomday: month must be in 1..12");
        return (mi == 2 && isLeap(yi)) ? 29.0 : keel::as<keel::f64>(dim[mi]);
    };
    const keel::usize ny = y.numel(), nm = m.numel();
    if (ny == 1 && nm == 1)
        return Value::scalar(eomOne(y.toScalar(), m.toScalar()), mr);
    if (ny != nm && ny != 1 && nm != 1)
        throw numkit::Error("eomday: input dimensions must agree");
    const keel::usize N = keel::max(ny, nm);
    const keel::usize rows = ny > 1 ? y.dims().rows() : m.dims().rows();
    const keel::usize cols = ny > 1 ? y.dims().cols() : m.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto yv = ny == 1 ? keel::ArrayRef<keel::f64>{} : y.viewDouble(scratch);
    const auto mv = nm == 1 ? keel::ArrayRef<keel::f64>{} : m.viewDouble(scratch);
    const keel::f64 yScal = ny == 1 ? y.toScalar() : 0.0;
    const keel::f64 mScal = nm == 1 ? m.toScalar() : 0.0;
    auto out = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    keel::f64 *o = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) {
        keel::f64 yi = ny == 1 ? yScal : yv[i];
        keel::f64 mi = nm == 1 ? mScal : mv[i];
        o[i] = eomOne(yi, mi);
    }
    return out;
}

Value calendar(keel::ArrayRef<Value> args, keel::Allocator *mr) {
    keel::f64 yr = 0, mo = 0;
    if (args.empty()) {
        const keel::CalendarTime nowCal = keel::local_time();
        yr = keel::as<keel::f64>(nowCal.year);
        mo = keel::as<keel::f64>(nowCal.month);
    } else if (args.size() == 1) {
        keel::f64 d, h, mi, s;
        serialToCivil(args[0].toScalar(), yr, mo, d, h, mi, s);
    } else {
        yr = args[0].toScalar();
        mo = args[1].toScalar();
    }
    keel::i64 yi = keel::as<keel::i64>(yr);
    keel::i64 mi = keel::as<keel::i64>(mo);
    if (mi < 1 || mi > 12)
        throw numkit::Error("calendar: month must be in 1..12");
    auto isLeap = [](keel::i64 y) {
        return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    };
    static const keel::i32 dim[] = {0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    keel::i32 daysInMonth = (mi == 2 && isLeap(yi)) ? 29 : dim[mi];
    keel::f64 s1 = civilToSerial(keel::as<keel::f64>(yi), keel::as<keel::f64>(mi), 1.0, 0, 0, 0);
    keel::i64 f = keel::as<keel::i64>(keel::floor(s1)) - 2;
    keel::i64 r = f % 7; if (r < 0) r += 7;
    keel::i32 startCol = keel::as<keel::i32>(r);

    auto out = Value::matrix(6, 7, ValueType::DOUBLE, mr);
    keel::f64 *o = out.doubleDataMut();
    keel::fill(o, o + 42, 0.0);
    keel::i32 day = 1;
    for (keel::i32 col = startCol; col < 7 && day <= daysInMonth; ++col) {
        o[0 + col * 6] = day++;
    }
    for (keel::i32 row = 1; row < 6 && day <= daysInMonth; ++row) {
        for (keel::i32 col = 0; col < 7 && day <= daysInMonth; ++col) {
            o[row + col * 6] = day++;
        }
    }
    return out;
}


} // namespace numkit::builtin
