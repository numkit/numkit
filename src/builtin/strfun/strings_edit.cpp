// toolboxes/builtin/src/datatypes/strings/strings.cpp
//
// Non-regex string builtins: num2str / str2num / str2double / string /
// char / strcmp / strcmpi / upper / lower / strtrim / strsplit / strcat /
// strlength / strrep / contains / startsWith / endsWith. The regex
// builtins (regexp/regexpi/regexprep) live in regex.cpp.

#include <keel/core.h>
#include <keel/number.h>
#include <keel/algo.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/string.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/utf8.h>
#include <numkit/builtin/strfun.hpp>
#include <numkit/builtin/iofun.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>


#include "builtin/strfun/strings_internal.hpp"
#include <numkit/builtin/datatypes.hpp>

namespace numkit::builtin {

using namespace detail::strfun;

namespace {

keel::String readSide(const Value &side, const char *def)
{
    if (side.isEmpty()) return keel::String::from(def);
    if (!side.isText())
        throw numkit::Error("string-side argument must be a string");
    keel::String s = side.toString();
    s.to_ascii_lower_in_place();
    return s;
}

// Build a logical array shaped like the input char/string by running
// `predFn(c)` over each character.
template <typename PredFn>
Value applyCharPred(const Value &s, PredFn pred, keel::Allocator *mr)
{
    if (s.isChar()) {
        const keel::StringRef str = s.asStringRef();
        const keel::usize n = str.size();
        auto r = Value::forDimsUninit(s.dims(), ValueType::LOGICAL, mr);
        keel::u8 *rd = r.logicalDataMut();
        for (keel::usize i = 0; i < n && i < r.numel(); ++i)
            rd[i] = pred(str[i]) ? 1 : 0;
        return r;
    }
    if (s.isString()) {
        if (s.numel() == 1) {
            const keel::StringRef str = s.asStringRef();
            auto r = Value::matrixUninit(1, str.size(), ValueType::LOGICAL, mr);
            keel::u8 *rd = r.logicalDataMut();
            for (keel::usize i = 0; i < str.size(); ++i)
                rd[i] = pred(str[i]) ? 1 : 0;
            return r;
        }
        throw Error("char-predicate: string-array form not supported",
                     0, 0, "isstrprop", "", "numkit:isstrprop:stringArray");
    }
    throw Error("char-predicate: input must be char or string",
                 0, 0, "isstrprop", "", "numkit:isstrprop:type");
}

struct PosRange { keel::usize begin; keel::usize end; bool found; };

// Resolve `p` to a [begin, end) range in `s`. For a numeric position
// p, [p-1, p) is returned (so callers can treat it as a "single
// character" anchor). For a string pattern, [pos, pos+len).
PosRange resolvePos(keel::StringRef s, const Value &p)
{
    if (p.isText()) {
        const keel::StringRef pat = p.asStringRef();
        if (pat.empty()) return {0, 0, false};
        const keel::usize pos = s.find(pat);
        if (pos == keel::kInvalidIndex) return {0, 0, false};
        return {pos, pos + pat.size(), true};
    }
    const auto p1 = keel::as<keel::i64>(p.toScalar());
    if (p1 < 1 || keel::as<keel::usize>(p1) > s.size())
        return {0, 0, false};
    return {keel::as<keel::usize>(p1 - 1), keel::as<keel::usize>(p1), true};
}

Value strLikeOf(const Value &s, keel::StringRef out, keel::Allocator *mr)
{
    if (s.isString()) return Value::stringScalar(out, mr);
    return Value::fromString(out, mr);
}

struct BetweenMatch {
    keel::usize openBegin;   // index of first char of opening delimiter
    keel::usize openEnd;     // index just past opening delimiter (start of inner)
    keel::usize closeBegin;  // index of first char of closing delimiter (end of inner)
    keel::usize closeEnd;    // index just past closing delimiter
};

keel::Array<BetweenMatch>
findAllBetweenPairs(keel::StringRef ss, const Value &start, const Value &end,
                    keel::Allocator *alloc = keel::default_allocator())
{
    keel::Array<BetweenMatch> matches(alloc);
    const bool startIsPattern = start.isText();
    const bool endIsPattern   = end.isText();

    if (!startIsPattern || !endIsPattern) {
        const auto rs = resolvePos(ss, start);
        if (!rs.found) return matches;
        const keel::StringRef tail = ss.substr(rs.end, ss.size() - rs.end);
        const auto re = resolvePos(tail, end);
        if (!re.found) return matches;
        matches.push_back({rs.begin, rs.end, rs.end + re.begin, rs.end + re.end});
        return matches;
    }

    const keel::StringRef sp = start.asStringRef();
    const keel::StringRef ep = end.asStringRef();
    if (sp.empty() || ep.empty()) return matches;

    keel::usize cursor = 0;
    while (cursor < ss.size()) {
        const keel::usize relS = ss.substr(cursor, ss.size() - cursor).find(sp);
        if (relS == keel::kInvalidIndex) break;
        const keel::usize sPos = cursor + relS;
        const keel::usize innerBeg = sPos + sp.size();
        const keel::usize relE = ss.substr(innerBeg, ss.size() - innerBeg).find(ep);
        if (relE == keel::kInvalidIndex) break;
        const keel::usize ePos = innerBeg + relE;
        matches.push_back({sPos, innerBeg, ePos, ePos + ep.size()});
        cursor = ePos + ep.size();
    }
    return matches;
}

bool parseIgnoreCaseOption(keel::ArrayRef<Value> opts)
{
    for (keel::usize i = 0; i + 1 < opts.size(); ++i) {
        if (!opts[i].isText()) continue;
        keel::String k = opts[i].toString();
        k.to_ascii_lower_in_place();
        if (k == "ignorecase")
            return opts[i + 1].toBool();
    }
    return false;
}

bool parseBetweenBoundaries(keel::ArrayRef<Value> opts, keel::usize baseArity, const char *fn)
{
    if (opts.empty()) return false;
    if (opts.size() != 2u) {
        if (opts.size() > 2u)
            argcheck::checkNargin(baseArity + opts.size(), baseArity, baseArity + 2u, fn);
        argcheck::checkNargin(baseArity + opts.size(), baseArity, baseArity, fn);
    }
    argcheck::expectedChoice(opts[0], {"boundaries"},
                             keel::as<keel::i32>(baseArity + 1u), "Name", fn);
    const keel::usize b = argcheck::expectedChoice(
        opts[1], {"inclusive", "exclusive"},
        keel::as<keel::i32>(baseArity + 2u), "Boundaries", fn);
    return b == 0;
}

keel::usize defaultPadWidth(const Value &s)
{
    if (s.isCell()) {
        keel::usize mx = 0;
        const keel::usize nn = s.numel();
        for (keel::usize i = 0; i < nn; ++i)
            mx = keel::max(mx, s.cellAt(i).toString().size());
        return mx;
    }
    if (s.isString()) {
        keel::usize mx = 0;
        const keel::usize nn = s.numel();
        for (keel::usize i = 0; i < nn; ++i)
            mx = keel::max(mx, s.stringElem(i).size());
        return mx;
    }
    return s.toString().size();
}

} // namespace

// ════════════════════════════════════════════════════════════════════════

Value strjoin(const Value &c, keel::StringRef delim, keel::Allocator *mr)
{
    return strjoin(c, Value::fromString(delim, mr), mr);
}

// ── Pack 18 ──────────────────────────────────────────────────────────

Value append(keel::ArrayRef<Value> parts, keel::Allocator *mr)
{
    // Same shape as strcat but does NOT trim trailing whitespace from
    // char-array operands (the reference engine's "append" is the literal-concatenate
    // variant that script users reach for).
    keel::String out;
    for (const auto &p : parts) {
        out.append(p.asStringRef());
    }
    return Value::fromString(out, mr);
}


Value count(const Value &s, const Value &pat, keel::Allocator *mr)
{
    // pat may be a single pattern or a cell/string array of patterns; the reference engine
    // sums the non-overlapping occurrence counts across all listed patterns.
    // A cell str input is processed element-wise, returning a DOUBLE array the
    // same shape as the cell (counts per element).
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> pats(scratch.allocator());
    collectMatchPatterns(pat, pats);
    auto countOne = [&](keel::StringRef ss) -> keel::f64 {
        keel::usize n = 0;
        for (const auto &pp : pats) {
            if (pp.empty()) continue;
            keel::usize pos = 0;
            while (pos <= ss.size()) {
                const keel::usize rel = ss.substr(pos, ss.size() - pos).find(pp.as_ref());
                if (rel == keel::kInvalidIndex) break;
                ++n;
                pos += rel + pp.size();   // non-overlapping (matches reference engine)
            }
        }
        return keel::as<keel::f64>(n);
    };
    if (s.isCell()) {
        const keel::usize r = keel::as<keel::usize>(s.dims().rows());
        const keel::usize c = keel::as<keel::usize>(s.dims().cols());
        auto out = Value::matrix(r, c, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        const keel::usize nn = s.numel();
        for (keel::usize i = 0; i < nn; ++i) {
            od[i] = countOne(s.cellAt(i).asStringRef());
        }
        return out;
    }
    // A string ARRAY is processed element-wise -> DOUBLE array, same shape.
    if (s.isString() && !s.isScalar()) {
        const keel::usize r = keel::as<keel::usize>(s.dims().rows());
        const keel::usize c = keel::as<keel::usize>(s.dims().cols());
        auto out = Value::matrix(r, c, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        const keel::usize nn = s.numel();
        for (keel::usize i = 0; i < nn; ++i) od[i] = countOne(s.stringElemRef(i));
        return out;
    }
    return Value::scalar(countOne(s.asStringRef()), mr);
}

Value erase(const Value &s, const Value &pat, keel::Allocator *mr)
{
    // pat may be a single pattern or a cell/string array; the reference engine removes every
    // occurrence of each listed pattern, applied in order. A cell str input is
    // processed element-wise, returning a cell of char vectors (same shape).
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> pats(scratch.allocator());
    collectMatchPatterns(pat, pats);
    auto op = [&](keel::StringRef r0) -> keel::String {
        keel::String cur = keel::String::from(r0);
        for (const auto &pp : pats) {
            if (pp.empty()) continue;
            const keel::StringRef curRef = cur.as_ref();
            if (curRef.find(pp.as_ref()) == keel::kInvalidIndex) continue;
            keel::String next;
            next.reserve(cur.size());
            keel::usize pos = 0;
            while (pos <= curRef.size()) {
                const keel::usize rel = curRef.substr(pos, curRef.size() - pos).find(pp.as_ref());
                if (rel == keel::kInvalidIndex) {
                    next.append(curRef.substr(pos, curRef.size() - pos));
                    break;
                }
                next.append(curRef.substr(pos, rel));
                pos += rel + pp.size();
            }
            cur = keel::move(next);
        }
        return cur;
    };
    return mapStringPreserveClass(s, op, mr);
}

Value replace(const Value &s, const Value &oldPat, const Value &newPat, keel::Allocator *mr)
{
    // oldPat/newPat may each be a single pattern OR a cell / string array.
    // The reference engine scans the source once, left to right: at each position the FIRST
    // old pattern (in list order) that matches there is replaced with its
    // corresponding new text, then the scan advances past the matched source
    // (no re-scanning, no chain-replacement). A single NEW applies to every
    // OLD; otherwise NEW must pair 1:1 with OLD.
    const keel::StringRef ss = s.asStringRef();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> olds(scratch.allocator()), news(scratch.allocator());
    collectMatchPatterns(oldPat, olds);
    collectMatchPatterns(newPat, news);
    if (news.size() != 1 && news.size() != olds.size())
        throw Error("replace: NEW must be a scalar text or match the number of "
                    "OLD patterns",
                     0, 0, "replace", "", "numkit:replace:sizeMismatch");

    keel::String out;
    out.reserve(ss.size());
    keel::usize i = 0;
    while (i < ss.size()) {
        bool matched = false;
        for (keel::usize k = 0; k < olds.size(); ++k) {
            const keel::StringRef o = olds[k].as_ref();
            if (!o.empty() && i + o.size() <= ss.size()
                && ss.substr(i, o.size()) == o) {
                out.append(((news.size() == 1) ? news[0] : news[k]).as_ref());
                i += o.size();
                matched = true;
                break;
            }
        }
        if (!matched) {
            out.push_back(ss[i]);
            ++i;
        }
    }
    if (s.isString()) return Value::stringScalar(out, mr);
    return Value::fromString(out, mr);
}

Value reverse(const Value &s, keel::Allocator *mr)
{
    auto op = [](keel::StringRef r) -> keel::String {
        keel::String out = keel::String::from(r);
        keel::reverse(out.begin(), out.end());
        return out;
    };
    return mapStringPreserveClass(s, op, mr);
}

Value splitlines(const Value &s, keel::Allocator *mr)
{
    const keel::StringRef ss = s.asStringRef();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *salloc = scratch.allocator();
    keel::Array<keel::String> parts(salloc);
    keel::String cur(salloc);
    for (keel::usize i = 0; i < ss.size(); ++i) {
        const char c = ss[i];
        if (c == '\r') {
            parts.push_back(keel::move(cur));
            cur = keel::String(salloc);
            // Skip a following \n to handle CRLF as one separator.
            if (i + 1 < ss.size() && ss[i + 1] == '\n') ++i;
        } else if (c == '\n') {
            parts.push_back(keel::move(cur));
            cur = keel::String(salloc);
        } else {
            cur.push_back(c);
        }
    }
    // Always push the final segment, even if empty (matches reference engine:
    // splitlines("a\nb") returns 2 entries; splitlines("a\n") returns 2).
    parts.push_back(keel::move(cur));
    auto out = Value::cell(parts.size(), 1, mr);
    for (keel::usize i = 0; i < parts.size(); ++i)
        out.cellAt(i) = Value::fromString(parts[i], mr);
    return out;
}


// Pad ONE string to width n on the given side with char ch. Reference-engine 'both'
// splits the extra padding floor(pad/2) left, ceil(pad/2) right.
static keel::String padOne(keel::StringRef r, keel::usize n, keel::StringRef sd, char ch)
{
    if (r.size() >= n) return keel::String::from(r);
    const keel::usize padLen = n - r.size();
    keel::String out;
    out.reserve(n);
    if (sd == "left") {
        for (keel::usize i = 0; i < padLen; ++i) out.push_back(ch);
        out.append(r);
    } else if (sd == "both") {
        const keel::usize left = padLen / 2;
        for (keel::usize i = 0; i < left; ++i) out.push_back(ch);
        out.append(r);
        for (keel::usize i = 0; i < padLen - left; ++i) out.push_back(ch);
    } else {  // "right" (default)
        out.append(r);
        for (keel::usize i = 0; i < padLen; ++i) out.push_back(ch);
    }
    return out;
}

Value pad(const Value &s, keel::usize n, const Value &side, const Value &padChar, keel::Allocator *mr)
{
    const keel::String sd = readSide(side, "right");
    const keel::StringRef sdRef = sd.as_ref();
    if (sdRef != "left" && sdRef != "right" && sdRef != "both")
        throw Error("pad: side must be 'left', 'right', or 'both'",
                     0, 0, "pad", "", "numkit:pad:badSide");
    char ch = ' ';
    if (!padChar.isEmpty() && padChar.isText()) {
        const keel::StringRef p = padChar.asStringRef();
        if (!p.empty()) ch = p[0];
    }
    // string array -> string array same shape; char -> char; cell -> cell
    // of char vectors. Each element is padded to the SAME width n.
    auto op = [&](keel::StringRef r) { return padOne(r, n, sdRef, ch); };
    return mapStringPreserveClass(s, op, mr);
}

Value strip(const Value &s, const Value &side, const Value &ch, keel::Allocator *mr)
{
    const keel::String sd = readSide(side, "both");
    const keel::StringRef sdRef = sd.as_ref();
    keel::StringRef csRef(" \t\r\n\f\v");
    bool noStrip = false;  // explicit empty strip-set => no-op
    if (!ch.isEmpty() && ch.isText()) {
        csRef = ch.asStringRef();
        if (csRef.empty()) noStrip = true;
    }
    auto stripOne = [&](keel::StringRef r) -> keel::String {
        if (noStrip) return keel::String::from(r);
        keel::usize beg = 0;
        keel::usize end = r.size();
        if (sdRef == "left" || sdRef == "both") {
            while (beg < end && csRef.find(r[beg]) != keel::kInvalidIndex) ++beg;
        }
        if (sdRef == "right" || sdRef == "both") {
            while (end > beg && csRef.find(r[end - 1]) != keel::kInvalidIndex) --end;
        }
        return keel::String::from(r.substr(beg, end - beg));
    };
    return mapStringPreserveClass(s, stripOne, mr);
}

Value matches(const Value &s, const Value &pat, keel::Allocator *mr)
{
    // The pattern may be a single string or a cell / string array of
    // alternatives; an element matches if it equals ANY of them.
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> pats(scratch.allocator());
    collectMatchPatterns(pat, pats);
    auto matchOne = [&](keel::StringRef el) -> bool {
        for (const auto &pp : pats)
            if (el == pp.as_ref()) return true;
        return false;
    };
    // A string ARRAY / cell source -> same-shape LOGICAL array (element-wise).
    if (s.isCell() || (s.isString() && !s.isScalar())) {
        const keel::usize r = keel::as<keel::usize>(s.dims().rows());
        const keel::usize c = keel::as<keel::usize>(s.dims().cols());
        Value out = Value::matrix(r, c, ValueType::LOGICAL, mr);
        keel::u8 *od = out.logicalDataMut();
        const keel::usize nn = s.numel();
        for (keel::usize i = 0; i < nn; ++i) {
            if (s.isCell()) {
                od[i] = matchOne(s.cellAt(i).asStringRef()) ? 1 : 0;
            } else {
                od[i] = matchOne(s.stringElemRef(i)) ? 1 : 0;
            }
        }
        return out;
    }
    return Value::logicalScalar(matchOne(s.asStringRef()), mr);
}

// ── Pack 21 ──────────────────────────────────────────────────────────

Value convertCharsToStrings(const Value &x, keel::Allocator *mr)
{
    if (x.isString()) return x;
    if (x.isChar())   return Value::stringScalar(x.asStringRef(), mr);
    if (x.isCell()) {
        const auto &d = x.dims();
        auto c = d.is3D()
                    ? Value::cell3D(d.rows(), d.cols(), d.pages(), mr)
                    : Value::cell(d.rows(), d.cols(), mr);
        for (keel::usize i = 0; i < x.numel(); ++i) {
            const auto &e = x.cellAt(i);
            if (e.isChar())
                c.cellAt(i) = Value::stringScalar(e.asStringRef(), mr);
            else
                c.cellAt(i) = e;
        }
        return c;
    }
    // Numeric / other types: pass through unchanged.
    return x;
}

Value convertStringsToChars(const Value &x, keel::Allocator *mr)
{
    if (x.isChar()) return x;
    if (x.isString()) {
        if (x.numel() <= 1) {
            return Value::fromString(x.asStringRef(), mr);
        }
        // Multi-element string → cell of char rows.
        const auto &d = x.dims();
        auto c = d.is3D()
                    ? Value::cell3D(d.rows(), d.cols(), d.pages(), mr)
                    : Value::cell(d.rows(), d.cols(), mr);
        for (keel::usize i = 0; i < x.numel(); ++i)
            c.cellAt(i) = Value::fromString(x.stringElemRef(i), mr);
        return c;
    }
    if (x.isCell()) {
        const auto &d = x.dims();
        auto c = d.is3D()
                    ? Value::cell3D(d.rows(), d.cols(), d.pages(), mr)
                    : Value::cell(d.rows(), d.cols(), mr);
        for (keel::usize i = 0; i < x.numel(); ++i) {
            const auto &e = x.cellAt(i);
            if (e.isString())
                c.cellAt(i) = Value::fromString(e.asStringRef(), mr);
            else
                c.cellAt(i) = e;
        }
        return c;
    }
    return x;
}

Value isstringscalar(const Value &x, keel::Allocator *mr)
{
    return Value::logicalScalar(x.isString() && x.numel() == 1, mr);
}


Value isstrprop(const Value &s, const Value &category, keel::Allocator *mr)
{
    if (!category.isText())
        throw Error("isstrprop: category must be a string",
                     0, 0, "isstrprop", "", "numkit:isstrprop:cat");
    const keel::StringRef cat = category.asStringRef();
    if (cat.equals_ignore_ascii_case("alpha"))
        return applyCharPred(s, keel::is_ascii_alpha, mr);
    if (cat.equals_ignore_ascii_case("digit"))
        return applyCharPred(s, keel::is_ascii_digit, mr);
    if (cat.equals_ignore_ascii_case("alphanum"))
        return applyCharPred(s, keel::is_ascii_alnum, mr);
    if (cat.equals_ignore_ascii_case("lower"))
        return applyCharPred(s, keel::is_ascii_lower, mr);
    if (cat.equals_ignore_ascii_case("upper"))
        return applyCharPred(s, keel::is_ascii_upper, mr);
    if (cat.equals_ignore_ascii_case("punct"))
        return applyCharPred(s, keel::is_ascii_punct, mr);
    if (cat.equals_ignore_ascii_case("space") || cat.equals_ignore_ascii_case("wspace"))
        return applyCharPred(s, keel::is_ascii_space, mr);
    if (cat.equals_ignore_ascii_case("xdigit"))
        return applyCharPred(s, keel::is_ascii_hex_digit, mr);
    if (cat.equals_ignore_ascii_case("cntrl"))
        return applyCharPred(s, keel::is_ascii_cntrl, mr);
    if (cat.equals_ignore_ascii_case("graphic"))
        return applyCharPred(s, keel::is_ascii_graph, mr);
    if (cat.equals_ignore_ascii_case("print"))
        return applyCharPred(s, keel::is_ascii_print, mr);
    keel::String catLow = keel::String::from(cat);
    catLow.to_ascii_lower_in_place();
    throw Error(keel::format("isstrprop: unknown category '{}'", catLow.as_ref()),
                 0, 0, "isstrprop", "", "numkit:isstrprop:badCat");
}

Value isstrprop(const Value &s, keel::StringRef category, keel::Allocator *mr)
{
    return isstrprop(s, Value::fromString(category, mr), mr);
}

Value isletter(const Value &s, keel::Allocator *mr)
{
    return applyCharPred(s, keel::is_ascii_alpha, mr);
}

Value isspaceFn(const Value &s, keel::Allocator *mr)
{
    return applyCharPred(s, keel::is_ascii_space, mr);
}

// ── Pack 22 ──────────────────────────────────────────────────────────
//
// Position-or-pattern lookup: numeric scalar → 0-based index, string
// → find first occurrence and return its [begin, end) range.


Value extractAfter(const Value &s, const Value &p, keel::Allocator *mr)
{
    // A cell str is processed element-wise (cell of char vectors); the
    // position/substring anchor p is scalar and applies to every element.
    auto op = [&](keel::StringRef ss) -> keel::String {
        const auto r = resolvePos(ss, p);
        return r.found ? keel::String::from(ss.substr(r.end, ss.size() - r.end))
                       : keel::String();
    };
    return mapStringPreserveClass(s, op, mr);
}

Value extractBefore(const Value &s, const Value &p, keel::Allocator *mr)
{
    auto op = [&](keel::StringRef ss) -> keel::String {
        const auto r = resolvePos(ss, p);
        return r.found ? keel::String::from(ss.substr(0, r.begin))
                       : keel::String();
    };
    return mapStringPreserveClass(s, op, mr);
}


Value extractBetween(const Value &s, const Value &start, const Value &end, bool inclusive, keel::Allocator *mr)
{
    const keel::StringRef ss = s.asStringRef();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto matches = findAllBetweenPairs(ss, start, end, scratch.allocator());
    // The reference engine returns an M-by-1 cell of inner strings — even for a
    // single match. Empty result is a 0-by-1 cell. See BUGS.md #27.
    auto c = Value::cell(matches.size(), 1, mr);
    for (keel::usize i = 0; i < matches.size(); ++i) {
        const auto &m = matches[i];
        const keel::usize beg = inclusive ? m.openBegin : m.openEnd;
        const keel::usize endIdx = inclusive ? m.closeEnd : m.closeBegin;
        const keel::StringRef inner = ss.substr(beg, endIdx - beg);
        c.cellAt(i) = strLikeOf(s, inner, mr);
    }
    return c;
}

Value extractBetween(const Value &s, const Value &start, const Value &end, keel::Allocator *mr)
{
    return extractBetween(s, start, end, false, mr);
}

Value insertAfter(const Value &s, const Value &p, const Value &newText, keel::Allocator *mr)
{
    // A cell str is processed element-wise (cell of char vectors); the anchor
    // p and inserted text are scalar and apply to every element. An element
    // with no match is left unchanged.
    const keel::StringRef nt = newText.asStringRef();
    auto op = [&](keel::StringRef ss) -> keel::String {
        const auto r = resolvePos(ss, p);
        if (!r.found) return keel::String::from(ss);
        keel::String out;
        out.reserve(ss.size() + nt.size());
        out.append(ss.substr(0, r.end));
        out.append(nt);
        out.append(ss.substr(r.end, ss.size() - r.end));
        return out;
    };
    return mapStringPreserveClass(s, op, mr);
}

Value insertBefore(const Value &s, const Value &p, const Value &newText, keel::Allocator *mr)
{
    const keel::StringRef nt = newText.asStringRef();
    auto op = [&](keel::StringRef ss) -> keel::String {
        const auto r = resolvePos(ss, p);
        if (!r.found) return keel::String::from(ss);
        keel::String out;
        out.reserve(ss.size() + nt.size());
        out.append(ss.substr(0, r.begin));
        out.append(nt);
        out.append(ss.substr(r.begin, ss.size() - r.begin));
        return out;
    };
    return mapStringPreserveClass(s, op, mr);
}

Value eraseBetween(const Value &s, const Value &start, const Value &end, bool inclusive, keel::Allocator *mr)
{
    const keel::StringRef ss = s.asStringRef();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto matches = findAllBetweenPairs(ss, start, end, scratch.allocator());
    if (matches.empty()) return s;
    // Walk left-to-right copying segments outside the matched ranges.
    // See BUGS.md #27.
    keel::String out;
    out.reserve(ss.size());
    keel::usize cursor = 0;
    for (const auto &m : matches) {
        const keel::usize keepUntil = inclusive ? m.openBegin : m.openEnd;
        const keel::usize resumeAt  = inclusive ? m.closeEnd  : m.closeBegin;
        out.append(ss.substr(cursor, keepUntil - cursor));
        cursor = resumeAt;
    }
    out.append(ss.substr(cursor, ss.size() - cursor));
    return strLikeOf(s, out.as_ref(), mr);
}

Value eraseBetween(const Value &s, const Value &start, const Value &end, keel::Allocator *mr)
{
    return eraseBetween(s, start, end, false, mr);
}

Value replaceBetween(const Value &s, const Value &start, const Value &end, const Value &newText, bool inclusive, keel::Allocator *mr)
{
    const keel::StringRef ss = s.asStringRef();
    const keel::StringRef nt = newText.asStringRef();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto matches = findAllBetweenPairs(ss, start, end, scratch.allocator());
    if (matches.empty()) return s;
    keel::String out;
    out.reserve(ss.size());
    keel::usize cursor = 0;
    for (const auto &m : matches) {
        const keel::usize keepUntil = inclusive ? m.openBegin : m.openEnd;
        const keel::usize resumeAt  = inclusive ? m.closeEnd  : m.closeBegin;
        out.append(ss.substr(cursor, keepUntil - cursor));
        out.append(nt);
        cursor = resumeAt;
    }
    out.append(ss.substr(cursor, ss.size() - cursor));
    return strLikeOf(s, out.as_ref(), mr);
}

Value replaceBetween(const Value &s, const Value &start, const Value &end, const Value &newText, keel::Allocator *mr)
{
    return replaceBetween(s, start, end, newText, false, mr);
}

Value count(const Value &s, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return count(s, pat, mr);
}

Value matches(const Value &s, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return matches(s, pat, mr);
}

Value contains(const Value &s, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return contains(s, pat, parseIgnoreCaseOption(opts), mr);
}

Value startsWith(const Value &s, const Value &prefix, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return startsWith(s, prefix, parseIgnoreCaseOption(opts), mr);
}

Value endsWith(const Value &s, const Value &suffix, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return endsWith(s, suffix, parseIgnoreCaseOption(opts), mr);
}

Value extractBetween(const Value &s, const Value &start, const Value &end,
                     keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return extractBetween(s, start, end, parseBetweenBoundaries(opts, 3u, "extractBetween"), mr);
}

Value eraseBetween(const Value &s, const Value &start, const Value &end,
                   keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return eraseBetween(s, start, end, parseBetweenBoundaries(opts, 3u, "eraseBetween"), mr);
}

Value replaceBetween(const Value &s, const Value &start, const Value &end, const Value &newText,
                     keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return replaceBetween(s, start, end, newText, parseBetweenBoundaries(opts, 4u, "replaceBetween"), mr);
}

Value pad(const Value &s, const Value &opt1, const Value &opt2, const Value &opt3, keel::Allocator *mr)
{
    const bool haveN = !opt1.isEmpty() && !opt1.isText();
    keel::usize n;
    const Value *sidePtr;
    const Value *chPtr;
    if (haveN) {
        n = argcheck::arrayDim(opt1, "pad");
        sidePtr = &opt2;
        chPtr = &opt3;
    } else {
        n = defaultPadWidth(s);
        sidePtr = &opt1;
        chPtr = &opt2;
    }
    const Value &side = sidePtr->isEmpty() ? Value::Empty : *sidePtr;
    const Value &ch   = chPtr->isEmpty()   ? Value::Empty : *chPtr;
    return pad(s, n, side, ch, mr);
}

Value convertCharsToStrings(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return convertCharsToStrings(x, mr);
}

Value convertStringsToChars(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return convertStringsToChars(x, mr);
}

} // namespace numkit::builtin
