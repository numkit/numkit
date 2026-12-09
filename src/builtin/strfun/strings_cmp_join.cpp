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

#include <numkit/value/value_factory.hpp>

#include "builtin/strfun/strings_internal.hpp"
#include <numkit/builtin/datatypes.hpp>

namespace numkit::builtin {

using namespace detail::strfun;

namespace {

// Element-wise string comparison with reference-engine cell-array broadcasting:
//   char/string vs char/string -> scalar logical (whole-string compare)
//   cell vs char/string-scalar  -> logical array shaped like the cell
//   cell vs cell                -> element-wise; sizes must match, or one
//                                  is a scalar (1x1) cell that broadcasts
// `cmp(sa, sb)` is the per-pair predicate (captures n for strncmp).
template <class Pred>
Value strCmpElementwise(const Value &a, const Value &b, Pred cmp,
                        const char *fn, keel::Allocator *mr)
{
    auto isArr = [](const Value &v) {
        return v.isCell() || (v.isString() && !v.isScalar());
    };
    auto isText = [](const Value &v) {
        return v.isText();
    };
    auto elemIsText = [&](const Value &v, keel::usize idx) -> bool {
        return v.isCell() ? isText(v.cellAt(idx)) : v.isString();
    };
    const bool ac = isArr(a), bc = isArr(b);
    if (!ac && !bc) {
        if (!isText(a) || !isText(b))
            return Value::logicalScalar(false, mr);
        return Value::logicalScalar(cmp(a.asStringRef(), b.asStringRef()), mr);
    }

    const keel::usize na = ac ? a.numel() : 1;
    const keel::usize nb = bc ? b.numel() : 1;
    keel::usize n = 1, rr = 1, cc = 1;
    auto shapeOf = [](const Value &v, keel::usize &r, keel::usize &c) {
        r = keel::as<keel::usize>(v.dims().rows());
        c = keel::as<keel::usize>(v.dims().cols());
    };
    if (ac && bc) {
        if (na == nb)      { n = na; shapeOf(a, rr, cc); }
        else if (na == 1)  { n = nb; shapeOf(b, rr, cc); }
        else if (nb == 1)  { n = na; shapeOf(a, rr, cc); }
        else
            throw Error(keel::format("{}: cell array sizes must match", fn),
                        0, 0, fn, "", keel::format("numkit:{}:cellSize", fn));
    } else if (ac) { n = na; shapeOf(a, rr, cc); }
    else           { n = nb; shapeOf(b, rr, cc); }

    auto out = Value::matrixUninit(rr, cc, ValueType::LOGICAL, mr);
    auto *od = out.logicalDataMut();
    if ((!ac && !isText(a)) || (!bc && !isText(b))) {
        if (n > 0) keel::mem_zero(od, n);
        return out;
    }
    const keel::StringRef scalA = ac ? keel::StringRef{} : a.asStringRef();
    const keel::StringRef scalB = bc ? keel::StringRef{} : b.asStringRef();
    for (keel::usize i = 0; i < n; ++i) {
        const keel::usize ia = (na == 1 ? 0 : i);
        const keel::usize ib = (nb == 1 ? 0 : i);
        if ((ac && !elemIsText(a, ia)) || (bc && !elemIsText(b, ib))) {
            od[i] = 0;
            continue;
        }
        const keel::StringRef sa = !ac ? scalA
            : (a.isCell() ? a.cellAt(ia).asStringRef()
                          : a.stringElemRef(ia));
        const keel::StringRef sb = !bc ? scalB
            : (b.isCell() ? b.cellAt(ib).asStringRef()
                          : b.stringElemRef(ib));
        od[i] = cmp(sa, sb) ? 1 : 0;
    }
    return out;
}

// strncmp/strncmpi predicate: if BOTH strings are at least n chars, compare
// the first n; otherwise require full equality (reference engine: strncmp('ab','ab',5)
// is true, strncmp('ab','abc',5) is false).
bool strnEq(keel::StringRef sa, keel::StringRef sb, keel::usize n)
{
    if (sa.size() >= n && sb.size() >= n)
        return sa.substr(0, n) == sb.substr(0, n);
    return sa == sb;
}

// All 1-based indices of `pp` in `ss` (overlapping, like the reference engine) as a 1×k
// DOUBLE row vector; [] (0×0) if no match or `pp` is empty.
Value strfindOne(keel::StringRef ss, keel::StringRef pp, keel::Allocator *mr)
{
    if (pp.empty())
        return Value::Empty;  // strfind(s,'') -> []
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> hits(scratch.allocator());
    keel::usize pos = 0;
    while (pos <= ss.size()) {
        const keel::usize rel = ss.substr(pos).find(pp);
        if (rel == keel::kInvalidIndex) break;
        const keel::usize hit = pos + rel;
        hits.push_back(hit);       // 0-based; fromIndices0Based adds 1
        pos = hit + 1;             // overlapping matches like reference engine
    }
    if (hits.empty())
        return Value::Empty;
    return Value::fromIndices0Based(hits.as_ref(), true, mr);
}

} // namespace

// ════════════════════════════════════════════════════════════════════════
// ── Comparisons ─────────────────────────────────────────────────────────


Value strcmp(const Value &a, const Value &b, keel::Allocator *mr)
{
    return strCmpElementwise(a, b,
        [](keel::StringRef x, keel::StringRef y) { return x == y; },
        "strcmp", mr);
}

Value strcmpi(const Value &a, const Value &b, keel::Allocator *mr)
{
    return strCmpElementwise(a, b,
        [](keel::StringRef x, keel::StringRef y) {
            return x.equals_ignore_ascii_case(y);
        }, "strcmpi", mr);
}

Value strncmp(const Value &a, const Value &b, keel::usize n, keel::Allocator *mr)
{
    return strCmpElementwise(a, b,
        [n](keel::StringRef x, keel::StringRef y) { return strnEq(x, y, n); },
        "strncmp", mr);
}

Value strncmpi(const Value &a, const Value &b, keel::usize n, keel::Allocator *mr)
{
    return strCmpElementwise(a, b,
        [n](keel::StringRef x, keel::StringRef y) {
            if (x.size() >= n && y.size() >= n)
                return x.substr(0, n).equals_ignore_ascii_case(y.substr(0, n));
            return x.equals_ignore_ascii_case(y);
        }, "strncmpi", mr);
}

// ── Case transforms ─────────────────────────────────────────────────────

Value upper(const Value &s, keel::Allocator *mr)
{
    auto op = [](keel::StringRef r) -> keel::String {
        keel::String out = keel::String::from(r);
        out.to_ascii_upper_in_place();
        return out;
    };
    return mapStringPreserveClass(s, op, mr);
}

Value lower(const Value &s, keel::Allocator *mr)
{
    auto op = [](keel::StringRef r) -> keel::String {
        keel::String out = keel::String::from(r);
        out.to_ascii_lower_in_place();
        return out;
    };
    return mapStringPreserveClass(s, op, mr);
}

// ── Trim / split / concat ───────────────────────────────────────────────

Value strtrim(const Value &s, keel::Allocator *mr)
{
    auto op = [](keel::StringRef r) -> keel::String {
        auto isTrimWs = [](char c) {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        };
        keel::usize start = 0;
        while (start < r.size() && isTrimWs(r[start])) ++start;
        if (start == r.size()) return keel::String();
        keel::usize end = r.size() - 1;
        while (end > start && isTrimWs(r[end])) --end;
        return keel::String::from(r.substr(start, end - start + 1));
    };
    return mapStringPreserveClass(s, op, mr);
}

Value deblank(const Value &s, keel::Allocator *mr)
{
    auto op = [](keel::StringRef r) -> keel::String {
        auto isDeblankWs = [](char c) {
            return c == '\0' || c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
        };
        keel::usize len = r.size();
        while (len > 0 && isDeblankWs(r[len - 1])) --len;
        return keel::String::from(r.substr(0, len));
    };
    return mapStringPreserveClass(s, op, mr);
}

Value blanks(keel::usize n, keel::Allocator *mr)
{
    keel::String s;
    s.reserve(n);
    for (keel::usize i = 0; i < n; ++i) s.push_back(' ');
    return Value::fromString(s, mr);
}


Value strsplit(const Value &s, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> delims(scratch.allocator());
    appendDefaultWhitespace(delims);
    return strsplitImpl(s.asStringRef(), delims, /*collapse=*/true, mr);
}

Value strsplit(const Value &s, keel::StringRef delim, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> delims(scratch.allocator());
    delims.push_back(keel::String::from(delim));
    return strsplitImpl(s.asStringRef(), delims, /*collapse=*/true, mr);
}

Value strsplit(const Value &s, const Value &delim, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> delims(scratch.allocator());
    appendDelims(delim, delims);
    return strsplitImpl(s.asStringRef(), delims, /*collapse=*/true, mr);
}

Value strcat(keel::ArrayRef<Value> parts, keel::Allocator *mr)
{
    bool anyCell = false;
    bool anyNonScalarStr = false;
    keel::usize targetRows = 1, targetCols = 1;
    for (const auto &p : parts) {
        if (p.isCell()) {
            anyCell = true;
            if (p.numel() != 1) {
                targetRows = p.dims().rows();
                targetCols = p.dims().cols();
            }
        } else if (p.isString() && p.numel() != 1) {
            anyNonScalarStr = true;
            targetRows = p.dims().rows();
            targetCols = p.dims().cols();
        }
    }
    if (anyCell) {
        Value out = Value::cell(targetRows, targetCols, mr);
        const keel::usize n = targetRows * targetCols;
        for (keel::usize i = 0; i < n; ++i) {
            keel::String s;
            for (const auto &p : parts) {
                if (p.isCell()) {
                    if (p.numel() == 1) {
                        s.append(p.cellAt(0).asStringRef());
                    } else if (i < p.numel()) {
                        s.append(p.cellAt(i).asStringRef());
                    }
                } else if (p.isString() && p.numel() != 1) {
                    if (i < p.numel())
                        s.append(p.stringElemRef(i));
                } else {
                    s.append(p.asStringRef());
                }
            }
            out.cellAt(i) = Value::fromString(s, mr);
        }
        return out;
    }
    if (anyNonScalarStr) {
        Value out = Value::stringArray(targetRows, targetCols, mr);
        const keel::usize n = targetRows * targetCols;
        for (keel::usize i = 0; i < n; ++i) {
            keel::String s;
            for (const auto &p : parts) {
                if (p.isString() && p.numel() != 1) {
                    if (i < p.numel())
                        s.append(p.stringElemRef(i));
                } else {
                    s.append(p.asStringRef());
                }
            }
            out.stringElemSet(i, s);
        }
        return out;
    }
    keel::String result;
    for (const auto &p : parts) {
        result.append(p.asStringRef());
    }
    return Value::fromString(result, mr);
}

// ── Length ──────────────────────────────────────────────────────────────

Value strlength(const Value &s, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (s.isString()) {
        if (s.isScalar())
            return Value::scalar(keel::as<keel::f64>(s.asStringRef().size()), p);
        auto result = createLike(s, ValueType::DOUBLE, p);
        for (keel::usize i = 0; i < s.numel(); ++i)
            result.doubleDataMut()[i] = keel::as<keel::f64>(s.stringElemRef(i).size());
        return result;
    }
    if (s.isChar())
        return Value::scalar(keel::as<keel::f64>(s.numel()), p);
    throw Error("Input must be a string or char array", 0, 0, "strlength", "",
                 "numkit:strlength:unsupportedType");
}

// ── Search / replace ────────────────────────────────────────────────────


Value strfind(const Value &s, const Value &pat, keel::Allocator *mr)
{
    const keel::StringRef pp = pat.asStringRef();
    // A cell / non-scalar string array source -> same-shape CELL of index
    // vectors (reference engine); a scalar char / string -> a 1×k DOUBLE row vector.
    if (s.isCell() || (s.isString() && !s.isScalar())) {
        const keel::usize r = keel::as<keel::usize>(s.dims().rows());
        const keel::usize c = keel::as<keel::usize>(s.dims().cols());
        Value out = Value::cell(r, c, mr);
        const keel::usize n = s.numel();
        for (keel::usize i = 0; i < n; ++i) {
            if (s.isCell()) {
                out.cellAt(i) = strfindOne(s.cellAt(i).asStringRef(), pp, mr);
            } else {
                out.cellAt(i) = strfindOne(s.stringElemRef(i), pp, mr);
            }
        }
        return out;
    }
    return strfindOne(s.asStringRef(), pp, mr);
}

Value strjoin(const Value &c, const Value &delim, keel::Allocator *mr)
{
    if (!c.isCell())
        throw Error("strjoin: first argument must be a cell array",
                     0, 0, "strjoin", "", "numkit:strjoin:notCell");
    const keel::usize n = c.numel();
    keel::String out;
    if (delim.isCell()) {
        // Reference engine: a cell array of numel(C)-1 delimiters, interleaved
        // between consecutive elements: strjoin({'a','b','c'},{', ',' and '})
        // -> 'a, b and c'.
        const keel::usize nd = delim.numel();
        if (n > 0 && nd != n - 1)
            throw Error("strjoin: delimiter cell array must have one fewer "
                         "element than the first argument",
                         0, 0, "strjoin", "", "numkit:strjoin:badDelimCount");
        for (keel::usize i = 0; i < n; ++i) {
            if (i > 0) {
                out.append(delim.cellAt(i - 1).asStringRef());
            }
            out.append(c.cellAt(i).asStringRef());
        }
    } else {
        const keel::StringRef sep =
            delim.isEmpty() ? keel::StringRef(" ") : delim.asStringRef();
        for (keel::usize i = 0; i < n; ++i) {
            if (i > 0) out.append(sep);
            out.append(c.cellAt(i).asStringRef());
        }
    }
    return Value::fromString(out, mr);
}

Value strncmp(const Value &s1, const Value &s2, const Value &n, keel::Allocator *mr)
{
    return strncmp(s1, s2, argcheck::roundLength(n, 3, "n", "strncmp"), mr);
}

Value strncmpi(const Value &s1, const Value &s2, const Value &n, keel::Allocator *mr)
{
    return strncmpi(s1, s2, argcheck::roundLength(n, 3, "n", "strncmpi"), mr);
}

Value blanks(const Value &n, keel::Allocator *mr)
{
    return blanks(argcheck::arrayDim(n, "blanks"), mr);
}

Value strmatch(const Value &patVal, const Value &arr, const Value &mode, keel::Allocator *mr)
{
    keel::String pat = patVal.toString();
    bool exact = (mode.isText() && mode.toString() == "exact");
    keel::Array<keel::f64> hits(mr);
    if (arr.isCell() || arr.isString()) {
        for (keel::usize i = 0; i < arr.numel(); ++i) {
            keel::String s = arr.isCell() ? arr.cellAt(i).toString() : arr.stringElem(i);
            bool m = exact ? (s == pat) : s.as_ref().starts_with(pat);
            if (m) hits.push_back(keel::as<keel::f64>(i + 1));
        }
    } else if (arr.isChar()) {
        keel::usize R = arr.dims().rows(), C = arr.dims().cols();
        for (keel::usize r = 0; r < R; ++r) {
            keel::String s(mr);
            s.reserve(C);
            for (keel::usize c = 0; c < C; ++c)
                s.push_back(keel::as<char>(arr.charData()[c * R + r]));
            while (exact && !s.empty() && s.back() == ' ') s.pop_back();
            bool m = exact ? (s == pat) : s.as_ref().starts_with(pat);
            if (m) hits.push_back(keel::as<keel::f64>(r + 1));
        }
    }
    if (hits.empty())
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto out = Value::matrix(hits.size(), 1, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < hits.size(); ++i) out.doubleDataMut()[i] = hits[i];
    return out;
}

void strsplit(const Value &s, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> delims(scratch.allocator());
    bool collapse = true;
    keel::usize optStart = 0;
    if (!opts.empty()) {
        appendDelims(opts[0], delims);
        optStart = 1;
    } else {
        appendDefaultWhitespace(delims);
    }
    for (keel::usize k = optStart; k + 1 < opts.size(); k += 2) {
        keel::String name = opts[k].toString();
        name.to_ascii_lower_in_place();
        if (name == "collapsedelimiters")
            collapse = !opts[k + 1].isEmpty() && opts[k + 1].toScalar() != 0.0;
    }
    if (outs.size() >= 2) {
        keel::Array<keel::String> matched(scratch.allocator());
        outs[0] = strsplitImpl(s.toString(), delims, collapse, mr, &matched);
        auto mc = Value::cell(1, matched.size(), mr);
        for (keel::usize k = 0; k < matched.size(); ++k)
            mc.cellAt(k) = Value::fromString(matched[k], mr);
        outs[1] = mc;
    } else if (!outs.empty()) {
        outs[0] = strsplitImpl(s.toString(), delims, collapse, mr);
    }
}

Value findstr(const Value &s1, const Value &s2, keel::Allocator *mr)
{
    return (s1.numel() < s2.numel()) ? strfind(s2, s1, mr) : strfind(s1, s2, mr);
}

} // namespace numkit::builtin
