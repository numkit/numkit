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

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/helpers.hpp>

#include <keel/number.h>

#include <numkit/builtin/detail/strfun/strings_detail.hpp>
#include <numkit/builtin/datatypes.hpp>

namespace numkit::builtin {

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


} // namespace numkit::builtin
