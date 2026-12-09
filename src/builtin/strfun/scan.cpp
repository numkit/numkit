// toolboxes/builtin/src/datatypes/strings/scan.cpp
//
// Scan-family builtins (fscanf / sscanf / textscan). Shares SizeSpec /
// parseReadSize with fileio.cpp via io_internal.hpp.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/builtin/strfun.hpp>
#include <numkit/builtin/scan_core.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include "io/io_internal.hpp"

#include <keel/static_array.h>
#include <cstdlib>

namespace numkit::builtin {
using detail::scanfEmit;   // shared core; definition below + runtime fscanf shim
using detail::ScanfOut;

// ════════════════════════════════════════════════════════════════════════
// scanf-cycle primitives (shared between fscanf and sscanf)
// ════════════════════════════════════════════════════════════════════════

namespace {


// Does the format contain any non-text conversion? Controls output
// type. Text-only → char array; anything else → double column.
bool formatHasNumeric(keel::StringRef fmt)
{
    for (keel::usize i = 0; i < fmt.size(); ++i) {
        if (fmt[i] != '%') continue;
        ++i;
        if (i < fmt.size() && fmt[i] == '*') ++i;
        while (i < fmt.size() && keel::is_ascii_digit(fmt[i])) ++i;
        if (i >= fmt.size()) break;
        char spec = fmt[i];
        if (spec == 'd' || spec == 'i' || spec == 'u' ||
            spec == 'f' || spec == 'e' || spec == 'g' ||
            spec == 'E' || spec == 'G' ||
            spec == 'x' || spec == 'X' || spec == 'o')
            return true;
    }
    return false;
}

ScanfOut scanfCycle(const keel::String &input, keel::StringRef fmt, keel::usize limit,
                     keel::Array<keel::f64> &out)
{
    keel::usize inPos = 0;
    keel::usize count = 0;

    while (count < limit && inPos < input.size()) {
        keel::usize beforeIn = inPos;
        keel::usize beforeCount = count;
        keel::usize fmtPos = 0;
        bool ok = true;

        while (fmtPos < fmt.size() && ok) {
            char fc = fmt[fmtPos];
            if (keel::is_ascii_space(fc)) {
                while (inPos < input.size() &&
                       keel::is_ascii_space(input[inPos]))
                    ++inPos;
                ++fmtPos;
                continue;
            }
            if (fc != '%') {
                if (inPos >= input.size() || input[inPos] != fc) { ok = false; break; }
                ++inPos;
                ++fmtPos;
                continue;
            }
            ++fmtPos;
            if (fmtPos >= fmt.size()) { ok = false; break; }

            bool suppress = false;
            if (fmt[fmtPos] == '*') { suppress = true; ++fmtPos; }
            keel::i32 width = -1;
            while (fmtPos < fmt.size() &&
                   keel::is_ascii_digit(fmt[fmtPos])) {
                if (width < 0) width = 0;
                width = width * 10 + (fmt[fmtPos] - '0');
                ++fmtPos;
            }
            if (fmtPos >= fmt.size()) { ok = false; break; }

            // %[set] is a char-class conversion — peek instead of
            // consuming so we can parse the full [abc^-] body.
            if (fmt[fmtPos] == '[') {
                ++fmtPos; // past '['
                bool negate = false;
                if (fmtPos < fmt.size() && fmt[fmtPos] == '^') {
                    negate = true;
                    ++fmtPos;
                }
                keel::StaticArray<bool, 256> member{};
                bool first = true;
                while (fmtPos < fmt.size() && (first || fmt[fmtPos] != ']')) {
                    first = false;
                    char c = fmt[fmtPos];
                    if (fmtPos + 2 < fmt.size() && fmt[fmtPos + 1] == '-'
                        && fmt[fmtPos + 2] != ']') {
                        keel::u32 lo = keel::as<keel::u8>(c);
                        keel::u32 hi = keel::as<keel::u8>(fmt[fmtPos + 2]);
                        if (lo > hi) keel::swap(lo, hi);
                        for (keel::u32 ch = lo; ch <= hi; ++ch)
                            member[ch] = true;
                        fmtPos += 3;
                    } else {
                        member[keel::as<keel::u8>(c)] = true;
                        ++fmtPos;
                    }
                }
                if (fmtPos >= fmt.size()) { ok = false; break; }
                ++fmtPos; // past closing ']'

                // %[set] does NOT skip leading whitespace (like %c).
                if (inPos >= input.size()) { ok = false; break; }
                keel::usize tokenStart = inPos;
                keel::usize maxEnd = (width < 0)
                                    ? input.size()
                                    : keel::min(inPos + keel::as<keel::usize>(width),
                                               input.size());
                while (inPos < maxEnd) {
                    bool m = member[keel::as<keel::u8>(input[inPos])];
                    if (negate ? m : !m) break;
                    ++inPos;
                }
                if (inPos == tokenStart) { ok = false; break; }
                if (!suppress) {
                    for (keel::usize p = tokenStart; p < inPos && count < limit; ++p) {
                        out.push_back(keel::as<keel::f64>(
                            keel::as<keel::u8>(input[p])));
                        ++count;
                    }
                }
                continue;
            }

            char spec = fmt[fmtPos++];

            // Numeric + %s skip leading whitespace. %c does NOT —
            // it matches literal characters including whitespace.
            if (spec != 'c') {
                while (inPos < input.size() &&
                       keel::is_ascii_space(input[inPos]))
                    ++inPos;
            }
            if (inPos >= input.size()) { ok = false; break; }

            if (spec == 's') {
                keel::usize tokenStart = inPos;
                keel::usize maxEnd = (width < 0)
                                    ? input.size()
                                    : keel::min(inPos + keel::as<keel::usize>(width),
                                               input.size());
                while (inPos < maxEnd &&
                       !keel::is_ascii_space(input[inPos]))
                    ++inPos;
                if (inPos == tokenStart) { ok = false; break; }
                if (!suppress) {
                    for (keel::usize p = tokenStart; p < inPos && count < limit; ++p) {
                        out.push_back(keel::as<keel::f64>(
                            keel::as<keel::u8>(input[p])));
                        ++count;
                    }
                }
                continue;
            }

            if (spec == 'c') {
                keel::usize n = (width < 0) ? 1u : keel::as<keel::usize>(width);
                if (inPos + n > input.size()) { ok = false; break; }
                if (!suppress) {
                    for (keel::usize p = 0; p < n && count < limit; ++p) {
                        out.push_back(keel::as<keel::f64>(
                            keel::as<keel::u8>(input[inPos + p])));
                        ++count;
                    }
                }
                inPos += n;
                continue;
            }

            const char *start = input.c_str() + inPos;
            char *endp = nullptr;
            keel::f64 v = 0.0;

            switch (spec) {
            case 'd': case 'i': {
                keel::i64 iv = std::strtoll(start, &endp, 10);
                if (endp == start) { ok = false; break; }
                v = keel::as<keel::f64>(iv);
                break;
            }
            case 'u': {
                keel::u64 uv = std::strtoull(start, &endp, 10);
                if (endp == start) { ok = false; break; }
                v = keel::as<keel::f64>(uv);
                break;
            }
            case 'f': case 'e': case 'g': case 'E': case 'G': {
                v = std::strtod(start, &endp);
                if (endp == start) { ok = false; break; }
                break;
            }
            case 'x': case 'X': {
                keel::u64 uv = std::strtoull(start, &endp, 16);
                if (endp == start) { ok = false; break; }
                v = keel::as<keel::f64>(uv);
                break;
            }
            case 'o': {
                keel::u64 uv = std::strtoull(start, &endp, 8);
                if (endp == start) { ok = false; break; }
                v = keel::as<keel::f64>(uv);
                break;
            }
            default:
                throw Error(keel::format("scanf: unsupported conversion '%{}'", spec));
            }
            if (!ok) break;

            inPos += keel::as<keel::usize>(endp - start);
            if (!suppress) {
                out.push_back(v);
                if (++count >= limit) break;
            }
        }

        // No progress this cycle → bail. Roll back any partially-
        // consumed input so ftell/fscanf can retry from a clean
        // boundary if the caller wants to.
        if (count == beforeCount) {
            inPos = beforeIn;
            break;
        }
    }
    return ScanfOut{count, inPos};
}

Value makeColumn(const keel::f64 *vals, keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    keel::copy_n(vals, n, M.doubleDataMut());
    return M;
}

Value makeCharRow(const keel::f64 *vals, keel::usize n, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String s(scratch.allocator());
    s.reserve(n);
    for (keel::usize i = 0; i < n; ++i)
        s.push_back(keel::as<char>(keel::as<keel::i32>(vals[i])));
    return Value::fromString(s, mr);
}

// Column-major char matrix from the flat `vals` buffer. Unfilled
// cells stay zero (the reference engine's documented fill for partial char reads).
Value makeCharMatrix(const keel::f64 *vals, keel::usize n,
                     numkit::SizeSpec sz, keel::Allocator *mr)
{
    keel::usize cols_out = (sz.cols == keel::Limits<keel::usize>::kMax)
                         ? (sz.rows == 0 ? 0 : (n + sz.rows - 1) / sz.rows)
                         : sz.cols;
    if (sz.rows == 0 || cols_out == 0)
        return Value::matrix(sz.rows, cols_out, ValueType::CHAR, mr);
    Value M = Value::matrix(sz.rows, cols_out, ValueType::CHAR, mr);
    char *data = M.charDataMut();
    for (keel::usize i = 0; i < n; ++i)
        data[i] = keel::as<char>(keel::as<keel::i32>(vals[i]));
    return M;
}

// Chooses the output shape per the reference-engine contract: char array when
// the format has only %s/%c conversions, column-of-doubles otherwise.
// Takes a pre-computed `hasNumericConv` flag so the caller doesn't
// need to re-walk the format string.
Value shapeScanfOutput(const keel::f64 *vals, keel::usize n,
                       bool hasNumericConv, keel::Allocator *mr)
{
    if (hasNumericConv)
        return makeColumn(vals, n, mr);
    return makeCharRow(vals, n, mr);
}

Value shapeFreadOutput(const keel::f64 *values, keel::usize n,
                       numkit::SizeSpec sz, keel::Allocator *mr = nullptr)
{
    if (!sz.matrix()) {
        if (n == 0)
            return Value::Empty;
        return Value::fromCol(keel::ArrayRef<keel::f64>(values, n), mr);
    }
    keel::usize cols_out = (sz.cols == keel::Limits<keel::usize>::kMax)
                          ? (sz.rows == 0 ? 0 : (n + sz.rows - 1) / sz.rows)
                          : sz.cols;
    if (sz.rows == 0 || cols_out == 0)
        return Value::matrixUninit(sz.rows, cols_out, ValueType::DOUBLE, mr);
    Value M = (n == sz.rows * cols_out)
              ? Value::matrixUninit(sz.rows, cols_out, ValueType::DOUBLE, mr)
              : Value::matrix(sz.rows, cols_out, ValueType::DOUBLE, mr);
    keel::copy_n(values, n, M.doubleDataMut());
    return M;
}

} // namespace (anonymous scan helpers)

// ── scanfEmit: shared fscanf/sscanf parse+shape core (exposed in C6c-2b) ──
// Pure (no Engine), so it stays in lang. The engine-coupled fscanf shim
// (relocated to the runtime layer) reads the file buffer then delegates here;
// the pure sscanf below calls it directly. It reaches the file-local anon
// helpers above — they are injected into numkit::lang, hence visible from
// numkit::builtin::detail by ordinary unqualified lookup.
namespace detail {

void scanfEmit(keel::StringRef input, keel::StringRef fmt,
               const numkit::SizeSpec &sz,
               keel::MutArrayRef<Value> outs, ScanfOut &r,
               keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> values(scratch.allocator());
    const keel::String inputStr(input, scratch.allocator());
    r = scanfCycle(inputStr, fmt, sz.limit, values);
    const bool hasNum = formatHasNumeric(fmt);
    // Matrix-shape dispatch: numeric format → double matrix,
    // pure-text format → char matrix. Flat size keeps the
    // per-format column-or-row shape from shapeScanfOutput.
    if (sz.matrix() && hasNum)
        outs[0] = shapeFreadOutput(values.data(), values.size(), sz, mr);
    else if (sz.matrix())
        outs[0] = makeCharMatrix(values.data(), values.size(), sz, mr);
    else
        outs[0] = shapeScanfOutput(values.data(), values.size(), hasNum, mr);
    if (outs.size() > 1)
        outs[1] = Value::scalar(keel::as<keel::f64>(r.count), mr);
}

} // namespace detail

// ════════════════════════════════════════════════════════════════════════
// fscanf / sscanf
//
// Formatted reading. The format string is applied CYCLICALLY to the
// input until either (a) the input runs out / a match fails or (b)
// `size` elements have been produced. The format is a scanf-style
// subset:
//
//   %d  %i  %u        decimal integer
//   %f  %e  %g        float / scientific / general
//   %x  %X            hex
//   %o                octal
//   %s                whitespace-delimited token (skips leading ws)
//   %c                exactly N characters (default 1, no ws skip)
//   %*…               suppress (read but don't emit)
//   width digits      max chars for %s/%c; ignored for numeric
//
// Output type follows the reference engine's rule: if the format contains ANY
// numeric conversion, the result is a column vector of doubles
// (where %s/%c characters become ASCII codes). If the format has
// only text conversions, the result is a char array with the
// characters concatenated in order.
// ════════════════════════════════════════════════════════════════════════


void sscanf(keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 1u, 3u, "sscanf");
    if (args.size() < 2 || !args[0].isChar() || !args[1].isChar())
        throw Error("sscanf: requires (str, format [, size])");

    numkit::SizeSpec sz{numkit::SizeSpec::Kind::Flat, keel::Limits<keel::usize>::kMax, 0, 0};
    if (args.size() >= 3)
        sz = numkit::parseReadSize(args[2], "sscanf");

    auto fmt = args[1].toString();
    ScanfOut r{0, 0};
    scanfEmit(args[0].toString(), fmt, sz, outs, r, mr);

    if (outs.size() > 2)
        outs[2] = Value::fromString("", mr); // errmsg — always empty for now
    if (outs.size() > 3)
        outs[3] = Value::scalar(keel::as<keel::f64>(r.bytesConsumed + 1), mr);
}


} // namespace numkit::builtin
