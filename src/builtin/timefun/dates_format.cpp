#include "dates_detail.hpp"

#include <cstdio>

namespace numkit::builtin {

Value datestr(keel::ArrayRef<Value> args, keel::Allocator *mr) {
    if (args.empty()) {
        const keel::f64 nowSerial = now();
        Value s = Value::scalar(nowSerial, mr);
        return datestr(keel::ArrayRef<Value>(&s, 1), mr);
    }
    const Value &din = args[0];

    struct Comp { keel::i32 y, mo, d, h, mi, s; };
    auto serialToComp = [&](keel::f64 dval) -> Comp {
        const keel::f64 floored = keel::floor(dval);
        const keel::i64 z = keel::as<keel::i64>(floored) - 719529;
        const keel::f64 frac = dval - floored;
        keel::i64 Y; keel::i32 M, D;
        civilFromDays(z, Y, M, D);
        keel::i64 ms = keel::as<keel::i64>(keel::round(frac * 86400.0 * 1.0e3));
        keel::i32 H  = keel::as<keel::i32>(ms / 3600000LL); ms %= 3600000LL;
        keel::i32 MI = keel::as<keel::i32>(ms / 60000LL);   ms %= 60000LL;
        keel::f64 S = keel::as<keel::f64>(ms) / 1.0e3;
        if (S >= 60.0) { S -= 60.0; ++MI; }
        if (MI >= 60)  { MI -= 60;  ++H;  }
        if (H  >= 24)  { H  -= 24; civilFromDays(z + 1, Y, M, D); }
        return Comp{ keel::as<keel::i32>(Y), M, D, H, MI, keel::as<keel::i32>(keel::round(S)) };
    };

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *salloc = scratch.allocator();
    keel::Array<Comp> dates(salloc);
    if (din.isText()) {
        static const char *MON3p[] = {
            "jan","feb","mar","apr","may","jun",
            "jul","aug","sep","oct","nov","dec"};
        const keel::String sOwned = din.toString();
        const keel::StringRef s = sOwned.as_ref();
        auto tryFmt = [&](const char *fmt, Comp &c) -> bool {
            keel::i32 Y = 0, Mo = 1, D = 1, H = 0, MI = 0, S = 0;
            const keel::StringRef F(fmt);
            keel::usize si = 0, fi = 0;
            auto readNum = [&](keel::i32 maxD) -> keel::i64 {
                keel::i64 v = 0; keel::i32 n = 0;
                while (si < s.size() && n < maxD && keel::is_ascii_digit(s[si])) {
                    v = v * 10 + (s[si] - '0'); ++si; ++n;
                }
                return n > 0 ? v : -1;
            };
            auto fAt = [&](keel::StringRef tok) {
                return F.substr(fi).starts_with(tok);
            };
            while (fi < F.size()) {
                if (fAt("yyyy")) { keel::i64 v=readNum(4); if(v<0)return false; Y=(keel::i32)v; fi+=4; }
                else if (fAt("mmm")) {
                    if (si+3>s.size()) return false;
                    const keel::StringRef m=s.substr(si,3);
                    keel::i32 mi=-1; for(keel::i32 k=0;k<12;++k) if(m.equals_ignore_ascii_case(MON3p[k])){mi=k+1;break;}
                    if (mi<0) return false; Mo=mi; si+=3; fi+=3;
                }
                else if (fAt("mm")) { keel::i64 v=readNum(2); if(v<0)return false; Mo=(keel::i32)v; fi+=2; }
                else if (fAt("dd")) { keel::i64 v=readNum(2); if(v<0)return false; D=(keel::i32)v; fi+=2; }
                else if (fAt("HH")) { keel::i64 v=readNum(2); if(v<0)return false; H=(keel::i32)v; fi+=2; }
                else if (fAt("MM")) { keel::i64 v=readNum(2); if(v<0)return false; MI=(keel::i32)v; fi+=2; }
                else if (fAt("SS")) { keel::i64 v=readNum(2); if(v<0)return false; S=(keel::i32)v; fi+=2; }
                else { if (si<s.size() && s[si]==F[fi]) { ++si; ++fi; } else return false; }
            }
            if (si != s.size()) return false;
            c = Comp{Y, Mo, D, H, MI, S};
            return true;
        };
        static const char *cands[] = {
            "yyyy-mm-dd HH:MM:SS", "yyyy-mm-dd",
            "dd-mmm-yyyy HH:MM:SS", "dd-mmm-yyyy"};
        Comp c{}; bool ok = false;
        for (const char *f : cands) if (tryFmt(f, c)) { ok = true; break; }
        if (!ok)
            throw numkit::Error(
                "datestr: could not parse date string (supported: ISO yyyy-mm-dd and dd-mmm-yyyy forms)");
        dates.push_back(c);
    } else {
        const auto dv = din.viewDouble(scratch);
        const keel::usize Rr = din.dims().rows();
        const keel::usize Cc = din.dims().cols();
        if (Cc == 6 && !din.dims().is3D()) {
            dates.reserve(Rr);
            for (keel::usize r = 0; r < Rr; ++r)
                dates.push_back(Comp{
                    keel::as<keel::i32>(dv[0 * Rr + r]),
                    keel::as<keel::i32>(dv[1 * Rr + r]),
                    keel::as<keel::i32>(dv[2 * Rr + r]),
                    keel::as<keel::i32>(dv[3 * Rr + r]),
                    keel::as<keel::i32>(dv[4 * Rr + r]),
                    keel::as<keel::i32>(keel::round(dv[5 * Rr + r]))});
        } else {
            const keel::usize n = din.numel();
            dates.reserve(n);
            for (keel::usize k = 0; k < n; ++k)
                dates.push_back(serialToComp(dv[k]));
        }
    }
    if (dates.empty())
        throw numkit::Error("datestr: empty date input");
    bool anyTime = false;
    for (const auto &c : dates)
        if (c.h != 0 || c.mi != 0 || c.s != 0) { anyTime = true; break; }

    keel::String fmtOwned(salloc);
    keel::StringRef fmt;
    if (args.size() >= 2) {
        const Value &f = args[1];
        if (f.isText()) {
            fmtOwned = f.toString();
            fmt = fmtOwned.as_ref();
        } else {
            static const char *DATEFORM[] = {
                "dd-mmm-yyyy HH:MM:SS", // 0
                "dd-mmm-yyyy",          // 1
                "mm/dd/yy",             // 2
                "mmm",                  // 3
                "m",                    // 4
                "mm",                   // 5
                "mm/dd",                // 6
                "dd",                   // 7
                "ddd",                  // 8
                "d",                    // 9
                "yyyy",                 // 10
                "yy",                   // 11
                "mmmyy",                // 12
                "HH:MM:SS",             // 13
                "HH:MM:SS PM",          // 14
                "HH:MM",                // 15
                "HH:MM PM",             // 16
                "QQ-yy",                // 17
                "QQ",                   // 18
                "dd/mm",                // 19
                "dd/mm/yy",             // 20
                "mmm.dd,yyyy HH:MM:SS", // 21
                "mmm.dd,yyyy",          // 22
                "mm/dd/yyyy",           // 23
                "dd/mm/yyyy",           // 24
                "yy/mm/dd",             // 25
                "yyyy/mm/dd",           // 26
                "QQ-yyyy",              // 27
                "mmmyyyy",              // 28
                "yyyy-mm-dd",           // 29
                "yyyymmddTHHMMSS",      // 30
                "yyyy-mm-dd HH:MM:SS",  // 31
            };
            const keel::i32 code = keel::as<keel::i32>(keel::round(
                f.isScalar() ? f.toScalar() : f.viewDouble(scratch)[0]));
            if (code < 0 || code > 31)
                throw numkit::Error("datestr: unsupported numeric format code (expected 0-31)");
            fmt = DATEFORM[code];
        }
    } else {
        fmt = anyTime ? "dd-mmm-yyyy HH:MM:SS" : "dd-mmm-yyyy";
    }

    static const char *MON3[] = {
        "Jan","Feb","Mar","Apr","May","Jun",
        "Jul","Aug","Sep","Oct","Nov","Dec"};
    static const char *MONF[] = {
        "January","February","March","April","May",
        "June","July","August","September","October",
        "November","December"};
    static const char *DOW3[] = {
        "Sun","Mon","Tue","Wed","Thu","Fri","Sat"};
    static const char *DOWF[] = {
        "Sunday","Monday","Tuesday","Wednesday",
        "Thursday","Friday","Saturday"};
    static const keel::i32 dt[] = {0,3,2,5,0,3,5,1,4,6,2,4};
    bool hour12 = false;
    for (keel::usize k = 0; k + 1 < fmt.size(); ++k) {
        char a = keel::to_ascii_lower(fmt[k]);
        char b = keel::to_ascii_lower(fmt[k+1]);
        if ((a == 'a' || a == 'p') && b == 'm') { hour12 = true; break; }
    }

    auto renderOne = [&](const Comp &cc) -> keel::String {
        const keel::i32 yi = cc.y, moi = cc.mo, di = cc.d,
                  hi = cc.h, mii = cc.mi, si = cc.s;
        keel::i32 yw = yi - (moi < 3 ? 1 : 0);
        keel::i32 dow = ((yw + yw/4 - yw/100 + yw/400 + dt[(moi - 1 + 12) % 12] + di) % 7 + 7) % 7;
        const keel::i32 h12 = (hi % 12 == 0) ? 12 : (hi % 12);
        keel::String out(salloc);
        char buf[16];
        keel::usize i = 0;
        auto at = [&](const char *t, keel::usize L) {
            return fmt.substr(i).starts_with(keel::StringRef(t, L));
        };
        while (i < fmt.size()) {
            if (at("yyyy", 4)) { std::snprintf(buf,sizeof buf,"%04d",yi); out.append(buf); i+=4; }
            else if (at("yy", 2)) { std::snprintf(buf,sizeof buf,"%02d",((yi%100)+100)%100); out.append(buf); i+=2; }
            else if (at("mmmm", 4)) { out.append(MONF[(moi-1+12)%12]); i+=4; }
            else if (at("mmm", 3)) { out.append(MON3[(moi-1+12)%12]); i+=3; }
            else if (at("mm", 2)) { std::snprintf(buf,sizeof buf,"%02d",moi); out.append(buf); i+=2; }
            else if (at("m", 1)) { out.push_back(MON3[(moi-1+12)%12][0]); i+=1; }
            else if (at("QQ", 2)) { out.push_back('Q'); out.push_back(keel::as<char>('0' + ((moi - 1) / 3 + 1))); i+=2; }
            else if (at("dddd", 4)) { out.append(DOWF[dow]); i+=4; }
            else if (at("ddd", 3)) { out.append(DOW3[dow]); i+=3; }
            else if (at("dd", 2)) { std::snprintf(buf,sizeof buf,"%02d",di); out.append(buf); i+=2; }
            else if (at("d", 1)) { out.push_back(DOW3[dow][0]); i+=1; }
            else if (at("HH", 2)) {
                if (hour12) std::snprintf(buf,sizeof buf,"%2d",h12);
                else        std::snprintf(buf,sizeof buf,"%02d",hi);
                out.append(buf); i+=2;
            }
            else if (at("MM", 2)) { std::snprintf(buf,sizeof buf,"%02d",mii); out.append(buf); i+=2; }
            else if (at("SS", 2)) { std::snprintf(buf,sizeof buf,"%02d",si); out.append(buf); i+=2; }
            else if (hour12 && i + 1 < fmt.size()
                     && ((keel::to_ascii_lower(fmt[i])=='a'
                          || keel::to_ascii_lower(fmt[i])=='p')
                         && keel::to_ascii_lower(fmt[i+1])=='m')) {
                out.append((hi < 12) ? "AM" : "PM"); i += 2;
            }
            else { out.push_back(fmt[i]); ++i; }
        }
        return out;
    };

    if (dates.size() == 1) {
        return Value::fromString(renderOne(dates[0]), mr);
    }
    keel::Array<keel::String> rowstr(salloc);
    rowstr.reserve(dates.size());
    keel::usize maxW = 0;
    for (const auto &c : dates) {
        rowstr.push_back(renderOne(c));
        if (rowstr.back().size() > maxW)
            maxW = rowstr.back().size();
    }
    const keel::usize N = rowstr.size();
    Value Mc = Value::matrix(N, maxW, ValueType::CHAR, mr);
    char *dst = static_cast<char *>(Mc.rawDataMut());
    for (keel::usize r = 0; r < N; ++r)
        for (keel::usize c = 0; c < maxW; ++c)
            dst[c * N + r] = (c < rowstr[r].size()) ? rowstr[r][c] : ' ';
    return Mc;
}

Value datevec(keel::ArrayRef<Value> args, keel::Allocator *mr) {
    if (args.empty())
        throw numkit::Error("datevec requires at least one argument");
    if (args[0].isText()) {
        const keel::String sOwned = args[0].toString();
        const keel::StringRef s = sOwned.as_ref();
        static const char *MON3s[] = {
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
                } else if (fAt("mmmm") || fAt("mmm")) {
                    bool full = fAt("mmmm");
                    if (si + 3 > s.size()) return false;
                    const keel::StringRef mon = s.substr(si, 3);
                    keel::i32 mi = -1;
                    for (keel::i32 k = 0; k < 12; ++k) if (mon.equals_ignore_ascii_case(MON3s[k])) { mi = k + 1; break; }
                    if (mi < 0) return false;
                    Mo = keel::as<keel::f64>(mi); si += 3;
                    if (full) {
                        while (si < s.size() && keel::is_ascii_alpha(s[si])) ++si;
                        fi += 4;
                    } else { fi += 3; }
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
                } else {
                    if (si < s.size() && s[si] == fmt[fi]) { ++si; ++fi; }
                    else return false;
                }
            }
            return si == s.size();
        };
        keel::f64 Y = 0.0, Mo = 0.0, D = 0.0, H = 0.0, MI = 0.0, S = 0.0;
        bool ok = false;
        if (args.size() >= 2 && args[1].isText()) {
            ok = tryFmt(args[1].toString(), Y, Mo, D, H, MI, S);
        } else {
            static const char *cands[] = {
                "yyyy-mm-dd HH:MM:SS", "yyyy-mm-dd",
                "dd-mmm-yyyy HH:MM:SS", "dd-mmm-yyyy"};
            for (const char *c : cands)
                if (tryFmt(c, Y, Mo, D, H, MI, S)) { ok = true; break; }
        }
        if (!ok)
            throw numkit::Error(
                "datevec: could not parse date string (supported: explicit format string, or ISO yyyy-mm-dd and dd-mmm-yyyy forms)");
        const keel::f64 vals[6] = {Y, Mo, D, H, MI, S};
        auto out = Value::matrix(1, 6, ValueType::DOUBLE, mr);
        keel::f64 *o = out.doubleDataMut();
        for (keel::i32 k = 0; k < 6; ++k) o[k] = vals[k];
        return out;
    }

    const Value &Din = args[0];
    const keel::usize N = Din.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dv = Din.viewDouble(scratch);
    auto out = Value::matrix(N, 6, ValueType::DOUBLE, mr);
    keel::f64 *o = out.doubleDataMut();
    keel::f64 tmp[6];
    for (keel::usize i = 0; i < N; ++i) {
        serialToCivil(dv[i], tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5]);
        for (keel::i32 c = 0; c < 6; ++c)
            o[i + c * N] = tmp[c];
    }
    return out;
}

Value yyyymmdd(keel::ArrayRef<Value> args, keel::Allocator *mr) {
    if (args.empty())
        throw numkit::Error("yyyymmdd requires one argument");
    if (args[0].isText())
        throw numkit::Error("yyyymmdd: string parsing not supported");

    auto packOne = [&](keel::f64 dval) {
        if (dval == 0.0) return 0.0;
        const keel::i64 days = keel::as<keel::i64>(keel::floor(dval));
        const keel::i64 z = days - 719529;
        keel::i64 Y; keel::i32 M, D;
        civilFromDays(z, Y, M, D);
        return keel::as<keel::f64>(Y * 10000 + M * 100 + D);
    };

    const Value &Din = args[0];
    const keel::usize N = Din.numel();
    if (N == 1) {
        return Value::scalar(packOne(Din.toScalar()), mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dv = Din.viewDouble(scratch);
    auto out = Value::matrix(Din.dims().rows(), Din.dims().cols(), ValueType::DOUBLE, mr);
    keel::f64 *o = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i)
        o[i] = packOne(dv[i]);
    return out;
}

} // namespace numkit::builtin
