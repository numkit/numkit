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
#include "lang/lang_internal.hpp"
#include <numkit/value/text_format.hpp>
#include <numkit/value/datatypes.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <keel/bits.h>

#include "lang/strings_internal.hpp"

namespace numkit::lang {

using namespace detail::strfun;
using ::numkit::formatOnce;

namespace {

keel::String toBaseString(keel::u64 v, keel::i32 base, keel::i32 minWidth,
                          keel::Allocator *alloc = keel::default_allocator())
{
    keel::String out(alloc);
    if (v == 0) {
        const keel::i32 w = keel::max(1, minWidth);
        out.reserve(w);
        for (keel::i32 i = 0; i < w; ++i) out.push_back('0');
        return out;
    }
    while (v > 0) {
        const keel::i32 d = keel::as<keel::i32>(v % keel::as<keel::u64>(base));
        out.push_back(d < 10 ? char('0' + d) : char('A' + d - 10));
        v /= keel::as<keel::u64>(base);
    }
    while (keel::as<keel::i32>(out.size()) < minWidth) out.push_back('0');
    keel::reverse(out.begin(), out.end());
    return out;
}

// Convert an N-element double vector to a 2-D char matrix where each
// row holds the base-`base` representation, padded to the maximum
// observed width (and at least minWidth).
Value vecToBaseMatrix(const Value &d, keel::i32 base, keel::i32 minWidth, keel::Allocator *mr)
{
    const keel::usize n = d.numel();
    if (n == 0) return Value::fromString("", mr);
    if (n == 1) {
        const keel::f64 v = d.toScalar();
        if (v < 0) throw Error("dec2*: value must be non-negative",
                                0, 0, "dec2", "", "numkit:dec2:negative");
        return Value::fromString(
            toBaseString(keel::as<keel::u64>(v), base, minWidth), mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *salloc = scratch.allocator();
    auto rows = keel::Array<keel::String>(salloc);
    rows.reserve(n);
    const auto dv = d.viewDouble(scratch);
    keel::i32 maxW = minWidth;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = dv[i];
        if (v < 0) throw Error("dec2*: value must be non-negative",
                                0, 0, "dec2", "", "numkit:dec2:negative");
        rows.push_back(toBaseString(keel::as<keel::u64>(v), base, 0, salloc));
        maxW = keel::max<keel::i32>(maxW, keel::as<keel::i32>(rows.back().size()));
    }
    auto m = Value::matrixUninit(n, maxW, ValueType::CHAR, mr);
    char *dst = static_cast<char *>(m.rawDataMut());
    for (keel::usize r = 0; r < n; ++r) {
        const keel::i32 pad = maxW - keel::as<keel::i32>(rows[r].size());
        for (keel::i32 c = 0; c < pad; ++c)
            dst[c * n + r] = '0';
        for (keel::i32 c = pad; c < maxW; ++c)
            dst[c * n + r] = rows[r][keel::as<keel::usize>(c - pad)];
    }
    return m;
}

// Interpret a hex string as the raw IEEE-754 bit pattern of a double.
// Whitespace is skipped; digits are right-padded with '0' to 16.
keel::f64 hexBitsToDouble(keel::StringRef raw)
{
    char h[16];
    keel::i32 hlen = 0;
    for (char c : raw) {
        if (keel::is_ascii_space(c)) continue;
        if (hlen < 16) h[hlen++] = c;
    }
    while (hlen < 16) h[hlen++] = '0';
    keel::u64 bits = 0;
    for (keel::i32 i = 0; i < 16; ++i) {
        const char c = h[i];
        keel::i32 d;
        if      (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
        else throw Error(keel::format("hex2num: invalid hex digit '{}'", c),
                          0, 0, "hex2num", "", "numkit:hex2num:badDigit");
        bits = (bits << 4) | keel::as<keel::u64>(d);
    }
    return keel::bit_cast<keel::f64>(bits);
}

// Parse a base-`base` (2..36) digit string: 0-9 then A-Z / a-z. Whitespace
// is skipped (the reference engine pads short rows of a char matrix with spaces).
keel::u64 parseBaseN(keel::StringRef s, keel::i32 base)
{
    keel::u64 v = 0;
    for (char c : s) {
        if (keel::is_ascii_space(c)) continue;
        keel::i32 d;
        if      (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'z') d = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'Z') d = 10 + (c - 'A');
        else throw Error(keel::format("base2dec: invalid digit '{}'", c),
                          0, 0, "base2dec", "", "numkit:base2dec:badDigit");
        if (d >= base)
            throw Error(keel::format("base2dec: digit '{}' out of range for base {}", c, base),
                          0, 0, "base2dec", "", "numkit:base2dec:badDigit");
        v = v * keel::as<keel::u64>(base) + keel::as<keel::u64>(d);
    }
    return v;
}

keel::String buildCFString(const RatExpansion &r)
{
    if (r.n_coeffs == 0) return keel::String::from("0");
    char buf[32];
    keel::String s = keel::String::from(keel::format_i64_to(r.coeffs[r.n_coeffs - 1], buf));
    for (keel::i32 i = r.n_coeffs - 2; i >= 0; --i) {
        const keel::StringRef coef = keel::format_i64_to(r.coeffs[i], buf);
        keel::String next;
        next.reserve(coef.size() + 6 + s.size() + 1);
        next.append(coef);
        next.append(" + 1/(");
        next.append(s.as_ref());
        next.push_back(')');
        s = keel::move(next);
    }
    return s;
}

enum class StrPred { Contains, StartsWith, EndsWith };

bool strMatchAny(keel::StringRef srcRef, keel::ArrayRef<keel::String> pats,
                 bool ignoreCase, StrPred pred)
{
    for (const auto &patItem : pats) {
        if (patItem.empty()) return true;
        const keel::StringRef pp = patItem.as_ref();
        bool hit = false;
        switch (pred) {
        case StrPred::Contains:
            hit = ignoreCase ? srcRef.contains_ignore_ascii_case(pp)
                             : srcRef.contains(pp);
            break;
        case StrPred::StartsWith:
            hit = ignoreCase ? srcRef.starts_with_ignore_ascii_case(pp)
                             : srcRef.starts_with(pp);
            break;
        case StrPred::EndsWith:
            hit = ignoreCase ? srcRef.ends_with_ignore_ascii_case(pp)
                             : srcRef.ends_with(pp);
            break;
        }
        if (hit) return true;
    }
    return false;
}

Value strPredicate(const Value &s, const Value &pat, bool ignoreCase,
                   StrPred pred, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> pats(scratch.allocator());
    collectMatchPatterns(pat, pats);

    if (s.isCell() || (s.isString() && s.numel() != 1)) {
        const keel::usize r = keel::as<keel::usize>(s.dims().rows());
        const keel::usize c = keel::as<keel::usize>(s.dims().cols());
        Value out = Value::matrixUninit(r, c, ValueType::LOGICAL, mr);
        keel::u8 *od = out.logicalDataMut();
        const keel::usize n = s.numel();
        for (keel::usize i = 0; i < n; ++i) {
            const keel::StringRef el = s.isCell()
                ? s.cellAt(i).asStringRef()
                : s.stringElemRef(i);
            od[i] = strMatchAny(el, pats, ignoreCase, pred) ? 1 : 0;
        }
        return out;
    }
    return Value::logicalScalar(
        strMatchAny(s.asStringRef(), pats, ignoreCase, pred), mr);
}

void findAllLiteral(keel::StringRef hay, keel::StringRef needle,
                    keel::Array<keel::StringRef> &out)
{
    if (needle.empty()) return;
    keel::usize pos = 0;
    while (pos <= hay.size()) {
        const keel::usize rel = hay.substr(pos, hay.size() - pos).find(needle);
        if (rel == keel::kInvalidIndex) break;
        out.push_back(needle);
        pos += rel + needle.size();
    }
}

void splitKeepEmpty(keel::StringRef s, keel::StringRef delim,
                    keel::Array<keel::StringRef> &out)
{
    if (delim.empty()) { out.push_back(s); return; }
    keel::usize pos = 0;
    while (true) {
        const keel::usize rel = s.substr(pos, s.size() - pos).find(delim);
        if (rel == keel::kInvalidIndex) {
            out.push_back(s.substr(pos, s.size() - pos));
            return;
        }
        out.push_back(s.substr(pos, rel));
        pos += rel + delim.size();
    }
}

} // namespace

// ════════════════════════════════════════════════════════════════════════
// ── Pack 23 ──────────────────────────────────────────────────────────


Value dec2bin(const Value &d, keel::i32 minWidth, keel::Allocator *mr)
{
    return vecToBaseMatrix(d, 2, minWidth, mr);
}

Value dec2hex(const Value &d, keel::i32 minWidth, keel::Allocator *mr)
{
    return vecToBaseMatrix(d, 16, minWidth, mr);
}

namespace {
Value base2decFixed(const Value &s, keel::i32 base, keel::Allocator *mr)
{
    const keel::usize rows = keel::as<keel::usize>(s.dims().rows());
    if (s.type() == ValueType::CHAR && rows > 1) {
        const keel::usize cols = s.numel() / rows;
        const char *src = static_cast<const char *>(s.rawData());
        Value out = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::String row(scratch.allocator());
        row.reserve(cols);
        for (keel::usize r = 0; r < rows; ++r) {
            row.clear();
            for (keel::usize c = 0; c < cols; ++c) row.push_back(src[c * rows + r]);
            od[r] = keel::as<keel::f64>(parseBaseN(row.as_ref(), base));
        }
        return out;
    }
    if (s.isCell() || (s.isString() && !s.isScalar())) {
        const keel::usize n = s.numel();
        Value out = Value::matrix(s.dims().rows(), s.dims().cols(),
                                  ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        for (keel::usize i = 0; i < n; ++i) {
            if (s.isCell()) {
                od[i] = keel::as<keel::f64>(parseBaseN(s.cellAt(i).asStringRef(), base));
            } else {
                od[i] = keel::as<keel::f64>(parseBaseN(s.stringElemRef(i), base));
            }
        }
        return out;
    }
    return Value::scalar(keel::as<keel::f64>(parseBaseN(s.asStringRef(), base)), mr);
}
} // namespace

Value bin2dec(const Value &s, keel::Allocator *mr)
{
    return base2decFixed(s, 2, mr);
}

Value hex2dec(const Value &s, keel::Allocator *mr)
{
    return base2decFixed(s, 16, mr);
}


Value hex2num(const Value &s, keel::Allocator *mr)
{
    // A char MATRIX (>1 row) parses each row as one number -> N×1 column.
    const keel::usize rows = keel::as<keel::usize>(s.dims().rows());
    if (s.type() == ValueType::CHAR && rows > 1) {
        const keel::usize cols = s.numel() / rows;
        const char *src = static_cast<const char *>(s.rawData());
        Value out = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::String row(scratch.allocator());
        row.reserve(cols);
        for (keel::usize r = 0; r < rows; ++r) {
            row.clear();
            for (keel::usize c = 0; c < cols; ++c) row.push_back(src[c * rows + r]);
            od[r] = hexBitsToDouble(row.as_ref());
        }
        return out;
    }
    // A cellstr / string array -> same-shape double array.
    if (s.isCell() || (s.isString() && !s.isScalar())) {
        const keel::usize n = s.numel();
        Value out = Value::matrix(s.dims().rows(), s.dims().cols(),
                                  ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        for (keel::usize i = 0; i < n; ++i) {
            if (s.isCell()) {
                od[i] = hexBitsToDouble(s.cellAt(i).asStringRef());
            } else {
                od[i] = hexBitsToDouble(s.stringElemRef(i));
            }
        }
        return out;
    }
    // Scalar char row / string scalar -> scalar double.
    return Value::scalar(hexBitsToDouble(s.asStringRef()), mr);
}

Value num2hex(const Value &x, keel::Allocator *mr)
{
    const ValueType t = x.type();
    const bool single = (t == ValueType::SINGLE);
    const bool dbl    = (t == ValueType::DOUBLE);
    if (!single && !dbl)
        throw Error("num2hex: inputs must be floating point (single or double)",
                     0, 0, "num2hex", "", "numkit:num2hex:notFloat");

    const keel::usize n = x.numel();
    const keel::i32 W = single ? 8 : 16;
    if (n == 0) return Value::matrix(0, keel::as<keel::usize>(W), ValueType::CHAR, mr);

    // numel × W CHAR matrix, one row per element (column-major order).
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    Value m = Value::matrix(n, keel::as<keel::usize>(W), ValueType::CHAR, mr);
    char *dst = static_cast<char *>(m.rawDataMut());
    char buf[24];
    static constexpr char kHexDigits[] = "0123456789abcdef";
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = xv[i];
        if (single) {
            const keel::f32 f = keel::as<keel::f32>(v);
            const keel::u32 bits = keel::bit_cast<keel::u32>(f);
            for (keel::i32 c = 0; c < 8; ++c)
                buf[c] = kHexDigits[(bits >> (28 - 4 * c)) & 0xFu];
        } else {
            const keel::u64 bits = keel::bit_cast<keel::u64>(v);
            for (keel::i32 c = 0; c < 16; ++c)
                buf[c] = kHexDigits[(bits >> (60 - 4 * c)) & 0xFu];
        }
        for (keel::i32 c = 0; c < W; ++c)
            dst[keel::as<keel::usize>(c) * n + i] = buf[c];
    }
    return m;
}


Value dec2base(const Value &d, keel::i32 base, keel::i32 minWidth, keel::Allocator *mr)
{
    if (base < 2 || base > 36)
        throw Error("dec2base: base must be in 2..36",
                     0, 0, "dec2base", "", "numkit:dec2base:badBase");
    return vecToBaseMatrix(d, base, minWidth, mr);
}

Value base2dec(const Value &s, keel::i32 base, keel::Allocator *mr)
{
    if (base < 2 || base > 36)
        throw Error("base2dec: base must be in 2..36",
                     0, 0, "base2dec", "", "numkit:base2dec:badBase");
    const keel::usize rows = keel::as<keel::usize>(s.dims().rows());
    // A char MATRIX (multiple rows) parses each row -> column vector.
    if (rows > 1 && s.type() == ValueType::CHAR) {
        const keel::usize cols = s.numel() / rows;
        const char *src = static_cast<const char *>(s.rawData());
        Value out = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::String row(scratch.allocator());
        row.reserve(cols);
        for (keel::usize r = 0; r < rows; ++r) {
            row.clear();
            for (keel::usize c = 0; c < cols; ++c) row.push_back(src[c * rows + r]);
            od[r] = keel::as<keel::f64>(parseBaseN(row.as_ref(), base));
        }
        return out;
    }
    return Value::scalar(keel::as<keel::f64>(parseBaseN(s.asStringRef(), base)), mr);
}


// Single-element CF expansion, used by both 1-output (string form) and
// 2-output (numeric N, D) callsites.
Value rat(const Value &x, keel::f64 tol, keel::Allocator *mr)
{
    const keel::f64 v = x.toScalar();
    if (!keel::is_finite(v))
        return Value::fromString(keel::is_nan(v) ? "NaN" : (v > 0 ? "Inf" : "-Inf"), mr);
    if (tol <= 0.0) tol = defaultRatTol(v);
    const auto exp = ratExpansion(v, tol);
    return Value::fromString(buildCFString(exp), mr);
}

// rats — fixed-width formatted ratio. The reference engine renders each element as
// `numerator/denominator` and pads to `len` characters per element.
// Default len = 13 per the reference-engine doc, BUT the rendered field is actually
// `len + 1` characters wide — the reference engine reserves one extra column for a
// leading sign on negative values (kept as space when positive). Field
// width = len + 1 here matches `strlength(rats(0.5))` = 14 in the reference engine.
// For a vector input the reference engine concatenates the per-element fields into one
// big string row.
Value rats(const Value &x, keel::i32 len, keel::Allocator *mr)
{
    if (len <= 0) len = 13;
    const keel::i32 field_width = len + 1;  // reference engine reserves 1 col for leading sign
    const keel::usize n = x.numel();

    // Layout per reference engine: numerator is right-justified in the first
    // half of the field (cols 1..field_width/2), '/' sits at the boundary
    // (col field_width/2 + 1), denominator is left-justified in the second
    // half. Empirically: rats(0.5) → '      1/2     ' (numer at col 7,
    // slash at col 8). For integer denominator (q == 1) the whole number
    // is right-justified in the full field.
    const keel::i32 num_width = field_width / 2;          // 7 for default len=13
    const keel::i32 den_width = field_width - num_width - 1;  // 6 for default
    auto appendOne = [&](keel::String &dst, keel::f64 v) {
        if (!keel::is_finite(v)) {
            const keel::StringRef s = keel::is_nan(v) ? "NaN" : (v > 0 ? "Inf" : "-Inf");
            const keel::i32 slack = keel::max(0, field_width - keel::as<keel::i32>(s.size()));
            for (keel::i32 k = 0; k < slack; ++k) dst.push_back(' ');
            dst.append(s);
            return;
        }
        const keel::f64 tol = defaultRatTol(v);
        const auto exp = ratExpansion(v, tol);
        char nbuf[32];
        const keel::StringRef ns = keel::format_i64_to(exp.p, nbuf);
        const keel::i32 nlen = keel::as<keel::i32>(ns.size());
        if (exp.q == 1) {
            const keel::i32 slack = keel::max(0, field_width - nlen);
            for (keel::i32 k = 0; k < slack; ++k) dst.push_back(' ');
            dst.append(ns);
            return;
        }
        char dbuf[32];
        const keel::StringRef ds = keel::format_i64_to(exp.q, dbuf);
        const keel::i32 dlen = keel::as<keel::i32>(ds.size());
        const keel::i32 n_pad = keel::max(0, num_width - nlen);
        const keel::i32 d_pad = keel::max(0, den_width - dlen);
        for (keel::i32 k = 0; k < n_pad; ++k) dst.push_back(' ');
        dst.append(ns);
        dst.push_back('/');
        dst.append(ds);
        for (keel::i32 k = 0; k < d_pad; ++k) dst.push_back(' ');
    };

    if (n <= 1) {
        const keel::f64 v = x.toScalar();
        keel::String out;
        out.reserve(field_width);
        appendOne(out, v);
        return Value::fromString(out, mr);
    }

    // Vector: concatenate per-element fields end-to-end (one row).
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    keel::String out;
    out.reserve(n * keel::as<keel::usize>(field_width));
    for (keel::usize i = 0; i < n; ++i)
        appendOne(out, xv[i]);
    return Value::fromString(out, mr);
}

// Single-string literal replacement: replace every non-overlapping occurrence
// of `op` in `r0` with `np`. Empty `op` is a no-op (matches reference engine).
static keel::String strrepOne(keel::StringRef r0, keel::StringRef op,
                              keel::StringRef np)
{
    if (op.empty()) return keel::String::from(r0);
    keel::String out;
    out.reserve(r0.size());
    keel::usize pos = 0;
    while (pos <= r0.size()) {
        const keel::usize rel = r0.substr(pos, r0.size() - pos).find(op);
        if (rel == keel::kInvalidIndex) {
            out.append(r0.substr(pos, r0.size() - pos));
            break;
        }
        out.append(r0.substr(pos, rel));
        out.append(np);
        pos += rel + op.size();
    }
    return out;
}

Value strrep(const Value &s, const Value &oldPat, const Value &newPat, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    const bool sc = s.isCell(), oc = oldPat.isCell(), nc = newPat.isCell();

    // Scalar path: no cell arguments — return a char (or string) scalar,
    // preserving the original behaviour exactly.
    if (!sc && !oc && !nc) {
        const keel::String r = strrepOne(s.asStringRef(), oldPat.asStringRef(), newPat.asStringRef());
        if (s.isString())
            return Value::stringScalar(r, p);
        return Value::fromString(r, p);
    }

    // Cell-aware path (reference engine: any cell-array argument => cell output). Cell
    // operands must share a common size, or be scalar (1x1) and broadcast;
    // non-cell char/string arguments broadcast to every element. The result
    // is a cell of char vectors shaped like the non-scalar cell operand.
    auto numelOf = [](const Value &v, bool isCellArg) -> keel::usize {
        return isCellArg ? v.numel() : keel::usize{1};
    };
    const keel::usize ns = numelOf(s, sc), no = numelOf(oldPat, oc), nn = numelOf(newPat, nc);
    keel::usize n = 1;
    const keel::usize sizes[3] = {ns, no, nn};
    for (keel::usize v : sizes) {
        if (v == 1) continue;
        if (n == 1) n = v;
        else if (v != n)
            throw Error("strrep: nonscalar arguments must match in size",
                        0, 0, "strrep", "", "numkit:strrep:cellSize");
    }
    keel::usize rr = 1, cc = 1;
    auto setShape = [&](const Value &v) {
        rr = keel::as<keel::usize>(v.dims().rows());
        cc = keel::as<keel::usize>(v.dims().cols());
    };
    // Shape comes from the non-scalar cell operand if any, else the (1x1)
    // cell operand that triggered the cell path.
    if (sc && ns == n && n != 1)       setShape(s);
    else if (oc && no == n && n != 1)  setShape(oldPat);
    else if (nc && nn == n && n != 1)  setShape(newPat);
    else if (sc)                       setShape(s);
    else if (oc)                       setShape(oldPat);
    else                               setShape(newPat);

    const keel::StringRef ss0 = sc ? keel::StringRef{} : s.asStringRef();
    const keel::StringRef os0 = oc ? keel::StringRef{} : oldPat.asStringRef();
    const keel::StringRef ns0 = nc ? keel::StringRef{} : newPat.asStringRef();

    auto out = Value::cell(rr, cc, p);
    for (keel::usize i = 0; i < n; ++i) {
        const keel::StringRef si = sc ? s.cellAt(ns == 1 ? 0 : i).asStringRef() : ss0;
        const keel::StringRef oi = oc ? oldPat.cellAt(no == 1 ? 0 : i).asStringRef() : os0;
        const keel::StringRef ni = nc ? newPat.cellAt(nn == 1 ? 0 : i).asStringRef() : ns0;
        out.cellAt(i) = Value::fromString(strrepOne(si, oi, ni), p);
    }
    return out;
}


Value contains(const Value &s, const Value &pat, bool ignoreCase, keel::Allocator *mr)
{
    return strPredicate(s, pat, ignoreCase, StrPred::Contains, mr);
}

Value startsWith(const Value &s, const Value &prefix, bool ignoreCase, keel::Allocator *mr)
{
    return strPredicate(s, prefix, ignoreCase, StrPred::StartsWith, mr);
}

Value endsWith(const Value &s, const Value &suffix, bool ignoreCase, keel::Allocator *mr)
{
    return strPredicate(s, suffix, ignoreCase, StrPred::EndsWith, mr);
}

// ── Pack 36: compose / strjust / extract / split / join ──────────────


Value compose(const Value &fmt, const Value &x, keel::Allocator *mr)
{
    if (!fmt.isText())
        throw Error("compose: format must be a char or string",
                     0, 0, "compose", "", "numkit:compose:badFmt");
    const keel::StringRef fmtRef = fmt.asStringRef();
    // Reference engine: the output class mirrors the FORMAT class — a string format
    // yields a string array, a char format yields a cell of char vectors.
    const bool wantString = fmt.isString();

    // M = number of value-consuming conversion specs in one pass of the
    // format. The reference engine applies the format repeatedly across each ROW of x,
    // consuming M values per output element, so an R×C input yields an
    // R×ceil(C/M) result. A short trailing chunk leaves the unfilled specs
    // as literal text (e.g. compose('%d-%d',[1 2 3]) -> "1-2","3-%d").
    const keel::usize M = keel::max<keel::usize>(1, countFormatSpecs(fmtRef));

    const auto &dims = x.dims();
    const keel::usize R = dims.rows();
    const keel::usize C = dims.cols();
    const keel::usize outCols = (C == 0) ? 0 : (C + M - 1) / M;

    auto buildResult = [&](keel::usize rows, keel::usize cols) -> Value {
        return wantString ? Value::stringArray(rows, cols, mr)
                          : Value::cell(rows, cols, mr);
    };
    auto setElem = [&](Value &v, keel::usize idx, keel::StringRef s) {
        if (wantString) v.stringElemSet(idx, s);
        else            v.cellAt(idx) = Value::fromString(s, mr);
    };

    if (R == 0 || C == 0)
        return buildResult(R, outCols);

    Value result = buildResult(R, outCols);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xdv =
        x.isNumeric() ? x.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    auto elemAt = [&](keel::usize idx) -> Value {
        if (x.isNumeric()) return Value::scalar(xdv[idx], mr);
        if (x.isLogical()) return Value::logicalScalar(x.logicalData()[idx] != 0, mr);
        if (x.isString())  return Value::stringScalar(x.stringElemRef(idx), mr);
        if (x.isCell())    return x.cellAt(idx);
        return Value::scalar(0.0, mr);
    };
    keel::Array<Value> chunk(scratch.allocator());
    chunk.reserve(M);
    for (keel::usize r = 0; r < R; ++r) {
        for (keel::usize j = 0; j < outCols; ++j) {
            chunk.clear();
            for (keel::usize k = 0; k < M; ++k) {
                const keel::usize col = j * M + k;
                if (col >= C) break;  // short trailing chunk
                // Column-major linear index of x(r, col).
                const keel::usize idx = col * R + r;
                chunk.push_back(elemAt(idx));
            }
            const keel::String s =
                formatOnce(fmtRef, {chunk.data(), chunk.size()}, 0,
                           /*literalWhenShort=*/true);
            setElem(result, j * R + r, s.as_ref());  // column-major out(r, j)
        }
    }
    return result;
}

Value strjust(const Value &M, keel::StringRef side, keel::Allocator *mr)
{
    if (!M.isChar())
        throw Error("strjust: input must be a char matrix",
                     0, 0, "strjust", "", "numkit:strjust:badInput");
    const auto &dims = M.dims();
    const keel::usize rows = dims.rows();
    const keel::usize cols = dims.cols();
    const keel::StringRef src = M.asStringRef();
    if (rows == 0 || cols == 0) return M;

    Value res = Value::matrix(rows, cols, ValueType::CHAR, mr);
    char *out = res.charDataMut();
    keel::mem_set(out, ' ', rows * cols);
    for (keel::usize r = 0; r < rows; ++r) {
        // Column-major: row r, col c -> src[c*rows + r].
        keel::usize firstNonSp = cols, lastNonSp = 0;
        bool hasNonSp = false;
        for (keel::usize c = 0; c < cols; ++c) {
            char ch = src[c * rows + r];
            if (ch != ' ') {
                if (!hasNonSp) { firstNonSp = c; hasNonSp = true; }
                lastNonSp = c;
            }
        }
        if (!hasNonSp) continue;  // whole row blank

        const keel::usize len = lastNonSp - firstNonSp + 1;
        keel::usize target;
        if      (side == "left")   target = 0;
        else if (side == "center") target = (cols - len) / 2;
        else if (side == "right")  target = cols - len;
        else throw Error("strjust: side must be 'left', 'right', or 'center'",
                          0, 0, "strjust", "", "numkit:strjust:badSide");

        for (keel::usize c = 0; c < len; ++c)
            out[(target + c) * rows + r] = src[(firstNonSp + c) * rows + r];
    }

    return res;
}

Value extract(const Value &s, const Value &pat, keel::Allocator *mr)
{
    const keel::StringRef sRef = s.asStringRef();
    const keel::StringRef pRef = pat.asStringRef();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::StringRef> hits(scratch.allocator());
    findAllLiteral(sRef, pRef, hits);

    if (hits.empty()) return Value::cell(0, 0, mr);
    Value c = Value::cell(hits.size(), 1, mr);
    for (keel::usize i = 0; i < hits.size(); ++i)
        c.cellAt(i) = Value::fromString(hits[i], mr);
    return c;
}

Value split(const Value &s, const Value &delim, keel::Allocator *mr)
{
    const keel::StringRef sRef = s.asStringRef();
    const keel::StringRef dRef = delim.asStringRef();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::StringRef> parts(scratch.allocator());
    splitKeepEmpty(sRef, dRef, parts);

    // Reference engine: a STRING input yields a string-array result; a char or cellstr
    // input yields a cell array of character vectors. The values and shape
    // (an N×1 column) are identical either way — only the container differs.
    if (s.isString()) {
        Value r = Value::stringArray(parts.size(), 1, mr);
        for (keel::usize i = 0; i < parts.size(); ++i)
            r.stringElemSet(i, parts[i]);
        return r;
    }

    Value c = Value::cell(parts.size(), 1, mr);
    for (keel::usize i = 0; i < parts.size(); ++i)
        c.cellAt(i) = Value::fromString(parts[i], mr);
    return c;
}

Value join(const Value &arr, const Value &delim, keel::Allocator *mr)
{
    const keel::StringRef d = delim.isEmpty() ? keel::StringRef(" ") : delim.asStringRef();

    auto appendElem = [&](keel::String &dst, keel::usize i) {
        if (arr.isString()) {
            dst.append(arr.stringElemRef(i));
        } else if (arr.isCell()) {
            dst.append(arr.cellAt(i).asStringRef());
        } else {
            dst.append(arr.asStringRef());  // scalar char/string fallback
        }
    };

    if (arr.isScalar()) {
        keel::String s;
        appendElem(s, 0);
        return Value::stringScalar(s, mr);
    }

    const auto &dims = arr.dims();
    const keel::usize rows = dims.rows();
    const keel::usize cols = dims.cols();

    if (rows == 1 || cols == 1) {
        // 1-D: glue all elements with `d`.
        keel::String out;
        const keel::usize n = arr.numel();
        for (keel::usize i = 0; i < n; ++i) {
            if (i > 0) out.append(d);
            appendElem(out, i);
        }
        return Value::stringScalar(out, mr);
    }

    // 2-D: join along columns -> N×1 string column.
    Value r = Value::stringArray(rows, 1, mr);
    for (keel::usize row = 0; row < rows; ++row) {
        keel::String out;
        for (keel::usize col = 0; col < cols; ++col) {
            if (col > 0) out.append(d);
            appendElem(out, col * rows + row);
        }
        r.stringElemSet(row, out);
    }
    return r;
}

// ── Pack 36: array constructors / character constants ───────────────
Value newlineFn(keel::Allocator *mr)
{
    return Value::fromString("\n", mr);
}

Value stringsND(keel::ArrayRef<keel::usize> dims, keel::Allocator *mr)
{
    const keel::usize ndim = dims.size();
    if (ndim == 0)
        return Value::stringScalar("", mr);

    const keel::usize r = dims[0];
    const keel::usize c = (ndim >= 2) ? dims[1] : r;  // strings(n) → n×n.
    keel::usize p = 0;
    if (ndim >= 3) {
        p = 1;
        for (keel::usize i = 2; i < ndim; ++i)
            p *= dims[i];  // collapse extras into pages (3D cap).
    }

    auto v = (p == 0) ? Value::stringArray(r, c, mr)
                      : Value::stringArray3D(r, c, p, mr);
    const keel::usize n = v.numel();
    for (keel::usize i = 0; i < n; ++i)
        v.stringElemSet(i, "");
    return v;
}

// strtok: first token + remainder. See language/strings/strings.hpp.
keel::Pair<Value, Value> strtok(const Value &str, keel::StringRef delim,
                               keel::Allocator *mr)
{
    const keel::StringRef s = str.asStringRef();
    auto isDelim = [&](char c) { return delim.find(c) != keel::kInvalidIndex; };

    // Skip leading delim chars.
    keel::usize start = 0;
    while (start < s.size() && isDelim(s[start])) ++start;
    // Find end of token.
    keel::usize end = start;
    while (end < s.size() && !isDelim(s[end])) ++end;

    Value tok = Value::fromString(s.substr(start, end - start), mr);
    Value rem = Value::fromString(
        end < s.size() ? s.substr(end, s.size() - end) : keel::StringRef("", 0),
        mr);
    return {keel::move(tok), keel::move(rem)};
}

Value convertContainedStringsToChars(const Value &v, keel::Allocator *mr)
{
    if (v.isString()) {
        if (v.numel() <= 1)
            return Value::fromString(v.asStringRef(), mr);
        auto c = Value::cell(v.numel(), 1, mr);
        for (keel::usize i = 0; i < v.numel(); ++i)
            c.cellAt(i) = Value::fromString(v.stringElemRef(i), mr);
        return c;
    }
    if (v.isCell()) {
        const auto &d = v.dims();
        auto c = d.is3D()
                    ? Value::cell3D(d.rows(), d.cols(), d.pages(), mr)
                    : Value::cell(d.rows(), d.cols(), mr);
        for (keel::usize i = 0; i < v.numel(); ++i)
            c.cellAt(i) = convertContainedStringsToChars(v.cellAt(i), mr);
        return c;
    }
    if (v.isStruct() && !v.isStructArray()) {
        auto s = Value::structure(mr);
        for (auto entry : v.structFields())
            s.field(entry.key) = convertContainedStringsToChars(entry.value, mr);
        return s;
    }
    return v;
}

Value dec2bin(const Value &d, const Value &minDigits, keel::Allocator *mr)
{
    keel::i32 n = (!minDigits.isEmpty())
        ? argcheck::expectedInteger(
            argcheck::expectedReal(minDigits, 2, "n", "dec2bin"), 2, "n", "dec2bin")
        : 0;
    return dec2bin(d, n, mr);
}

Value dec2hex(const Value &d, const Value &minDigits, keel::Allocator *mr)
{
    keel::i32 n = (!minDigits.isEmpty())
        ? argcheck::expectedInteger(
            argcheck::expectedReal(minDigits, 2, "n", "dec2hex"), 2, "n", "dec2hex")
        : 0;
    return dec2hex(d, n, mr);
}

Value dec2base(const Value &d, const Value &baseVal, const Value &minDigits, keel::Allocator *mr)
{
    const keel::f64 bv = argcheck::expectedReal(baseVal, 2, "base", "dec2base");
    argcheck::expectedInteger(bv, 2, "base", "dec2base");
    argcheck::expectedBetween(bv, 2, 36, 2, "base", "dec2base");
    const keel::i32 base = keel::as<keel::i32>(bv);
    const keel::i32 len = (!minDigits.isEmpty())
        ? argcheck::expectedInteger(
            argcheck::expectedReal(minDigits, 3, "len", "dec2base"), 3, "len", "dec2base")
        : 0;
    return dec2base(d, base, len, mr);
}

Value base2dec(const Value &s, const Value &baseVal, keel::Allocator *mr)
{
    const keel::f64 bv = argcheck::expectedReal(baseVal, 2, "base", "base2dec");
    argcheck::expectedInteger(bv, 2, "base", "base2dec");
    argcheck::expectedBetween(bv, 2, 36, 2, "base", "base2dec");
    return base2dec(s, keel::as<keel::i32>(bv), mr);
}

void rat(const Value &x, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 userTol = !tol.isEmpty() ? tol.toScalar() : -1.0;
    if (outs.size() <= 1u) {
        if (!outs.empty())
            outs[0] = rat(x, userTol > 0 ? userTol : 0.0, mr);
        return;
    }
    const auto &dims = x.dims();
    const keel::usize n = x.numel();
    Value N = dims.is3D()
        ? Value::matrix3d(dims.rows(), dims.cols(), dims.pages(), ValueType::DOUBLE, mr)
        : Value::matrix(dims.rows(), dims.cols(), ValueType::DOUBLE, mr);
    Value D = dims.is3D()
        ? Value::matrix3d(dims.rows(), dims.cols(), dims.pages(), ValueType::DOUBLE, mr)
        : Value::matrix(dims.rows(), dims.cols(), ValueType::DOUBLE, mr);
    keel::f64 *Nd = N.doubleDataMut();
    keel::f64 *Dd = D.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = xv[i];
        if (!keel::is_finite(v)) {
            if (keel::is_nan(v)) {
                Nd[i] = keel::Limits<keel::f64>::quiet_nan();
                Dd[i] = keel::Limits<keel::f64>::quiet_nan();
            } else {
                Nd[i] = v;
                Dd[i] = 1.0;
            }
            continue;
        }
        const keel::f64 t = (userTol > 0) ? userTol : defaultRatTol(v);
        const auto exp = ratExpansion(v, t);
        Nd[i] = keel::as<keel::f64>(exp.p);
        Dd[i] = keel::as<keel::f64>(exp.q);
    }
    outs[0] = keel::move(N);
    outs[1] = keel::move(D);
}

Value rats(const Value &x, const Value &lenVal, keel::Allocator *mr)
{
    keel::i32 len = (!lenVal.isEmpty())
        ? argcheck::expectedInteger(
            argcheck::expectedReal(lenVal, 2, "len", "rats"), 2, "len", "rats")
        : 13;
    return rats(x, len, mr);
}

void strtok(const Value &str, const Value &delimVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::String delim = (!delimVal.isUnset())
        ? delimVal.toString()
        : keel::String::from(" \t\r\n\f\v");
    auto [tok, rem] = numkit::lang::strtok(str, delim, mr);
    if (!outs.empty())
        outs[0] = keel::move(tok);
    if (outs.size() >= 2u)
        outs[1] = keel::move(rem);
}

Value strings(keel::ArrayRef<Value> dimsArgs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimsArgs, "strings", scratch.allocator());
    return stringsND(keel::ArrayRef<keel::usize>(d.data(), d.size()), mr);
}

Value compose(const Value &fmt, const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return compose(fmt, x, mr);
}

Value strjust(const Value &M, const Value &sideVal, keel::Allocator *mr)
{
    keel::String side = keel::String::from("right");
    if (!sideVal.isUnset()) {
        if (!sideVal.isText())
            throw Error("strjust: side must be a char or string",
                        0, 0, "strjust", "", "numkit:strjust:badSide");
        side = sideVal.toString();
    }
    return strjust(M, side, mr);
}

Value split(const Value &s, const Value &delim, const Value &dim, keel::Allocator *mr)
{
    (void)dim;
    if (delim.isUnset()) {
        Value sp = Value::fromString(" ", mr);
        return split(s, sp, mr);
    }
    return split(s, delim, mr);
}

Value join(const Value &arr, const Value &delim, const Value &dim, keel::Allocator *mr)
{
    (void)dim;
    return join(arr, delim.isUnset() ? Value::Empty : delim, mr);
}

} // namespace numkit::lang
