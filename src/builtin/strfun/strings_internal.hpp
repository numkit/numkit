// Private shared helpers for strfun compute and register translation units.
#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/static_array.h>
#include <keel/string.h>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail::strfun {

// Length of the LONGEST delimiter (literal) in `delims` matching `s` at
// position `i`, or 0 if none match. Longest-match so a delimiter ", " wins
// over "," when both are listed.
inline keel::usize matchDelimAt(keel::StringRef s, keel::usize i,
                                keel::ArrayRef<keel::String> delims)
{
    keel::usize best = 0;
    const keel::StringRef tail = s.substr(i);
    for (const auto &d : delims)
        if (!d.empty() && d.size() > best && tail.starts_with(d.as_ref()))
            best = d.size();
    return best;
}

inline Value strsplitImpl(keel::StringRef s,
                          keel::ArrayRef<keel::String> delims, bool collapse,
                          keel::Allocator *mr,
                          keel::Array<keel::String> *matchesOut = nullptr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *salloc = scratch.allocator();
    keel::Array<keel::String> parts(salloc);
    keel::String current(salloc);
    const keel::usize n = s.size();
    keel::usize i = 0;
    while (i < n) {
        keel::usize mlen = matchDelimAt(s, i, delims);
        if (mlen > 0) {
            parts.push_back(keel::move(current));
            current = keel::String(salloc);
            const keel::usize matchStart = i;
            i += mlen;
            if (collapse) {
                keel::usize m2;
                while (i < n && (m2 = matchDelimAt(s, i, delims)) > 0)
                    i += m2;
            }
            if (matchesOut)
                matchesOut->push_back(
                    keel::String::from(s.substr(matchStart, i - matchStart)));
        } else {
            current.push_back(s[i++]);
        }
    }
    parts.push_back(keel::move(current));
    auto c = Value::cell(1, parts.size(), mr);
    for (keel::usize k = 0; k < parts.size(); ++k)
        c.cellAt(k) = Value::fromString(parts[k], mr);
    return c;
}

// Append the reference-engine default whitespace delimiter set to `delims`.
inline void appendDefaultWhitespace(keel::Array<keel::String> &delims)
{
    const char ws[] = {' ', '\t', '\n', '\r', '\f', '\v'};
    for (char w : ws)
        delims.push_back(keel::String(keel::StringRef(&w, 1)));
}

// Build the delimiter list from a string OR a cell array of strings.
inline void appendDelims(const Value &delim, keel::Array<keel::String> &delims)
{
    if (delim.isCell())
        for (keel::usize i = 0; i < delim.numel(); ++i)
            delims.push_back(delim.cellAt(i).toString());
    else
        delims.push_back(delim.toString());
}

// Collect the pattern strings from `pat`: a char/string scalar yields one
// pattern; a cell array of char vectors or a multi-element string array yields
// one per element (both store their elements as Values in cellDataVec()).
inline void collectMatchPatterns(const Value &pat, keel::Array<keel::String> &out)
{
    if (pat.isCell() || (pat.isString() && pat.numel() != 1)) {
        const auto &vec = pat.cellDataVec();
        for (const auto &e : vec) out.push_back(e.toString());
    } else {
        out.push_back(pat.toString());
    }
}

// Regularized continued-fraction expansion used by rat()/rats().
struct RatExpansion {
    keel::i64 p = 0;
    keel::i64 q = 0;
    keel::StaticArray<keel::i64, 64> coeffs;
    keel::i32 n_coeffs = 0;
};

inline RatExpansion ratExpansion(keel::f64 x, keel::f64 tol)
{
    RatExpansion r;
    if (!keel::is_finite(x)) return r;

    keel::f64 rem = x;
    keel::i64 prev_p = 0, curr_p = 1;
    keel::i64 prev_q = 1, curr_q = 0;

    for (keel::i32 i = 0; i < 64; ++i) {
        const keel::i64 a = keel::as<keel::i64>(keel::round(rem));
        const keel::i64 new_p = a * curr_p + prev_p;
        const keel::i64 new_q = a * curr_q + prev_q;
        r.coeffs[r.n_coeffs++] = a;
        prev_p = curr_p; curr_p = new_p;
        prev_q = curr_q; curr_q = new_q;

        if (curr_q != 0) {
            const keel::f64 approx = keel::as<keel::f64>(curr_p)
                                / keel::as<keel::f64>(curr_q);
            if (keel::abs(approx - x) <= tol) break;
        }
        const keel::f64 frac = rem - keel::as<keel::f64>(a);
        if (frac == 0.0) break;
        rem = 1.0 / frac;
        if (keel::abs(rem) > 1e15) break;
    }

    r.p = curr_p;
    r.q = curr_q;
    if (r.q < 0) { r.p = -r.p; r.q = -r.q; }
    return r;
}

inline keel::f64 defaultRatTol(keel::f64 x)
{
    return 1e-6 * keel::max(1.0, keel::abs(x));
}

template <class Op>
inline Value mapStringCell(const Value &s, Op op, keel::Allocator *mr)
{
    const keel::usize r = keel::as<keel::usize>(s.dims().rows());
    const keel::usize c = keel::as<keel::usize>(s.dims().cols());
    auto out = Value::cell(r, c, mr);
    const keel::usize n = s.numel();
    for (keel::usize i = 0; i < n; ++i) {
        out.cellAt(i) = Value::fromString(op(s.cellAt(i).asStringRef()), mr);
    }
    return out;
}

template <class Op>
inline Value mapStringPreserveClass(const Value &s, Op op, keel::Allocator *mr)
{
    if (s.isCell()) return mapStringCell(s, op, mr);
    if (s.isString()) {
        const keel::usize r = keel::as<keel::usize>(s.dims().rows());
        const keel::usize c = keel::as<keel::usize>(s.dims().cols());
        Value out = Value::stringArray(r, c, mr);
        const keel::usize n = s.numel();
        for (keel::usize i = 0; i < n; ++i)
            out.stringElemSet(i, op(s.stringElemRef(i)));
        return out;
    }
    return Value::fromString(op(s.asStringRef()), mr);
}

} // namespace numkit::builtin::detail::strfun
