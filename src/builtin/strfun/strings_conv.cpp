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
#include <numkit/value/value_type.hpp>
#include <numkit/value/error.hpp>


#include <numkit/builtin/datatypes.hpp>

#include <cstdio>

namespace numkit::builtin {

namespace {

// Format a SCALAR complex value as "re±|im|i" (reference-engine num2str). A common
// precision is used for both parts, derived from max(|re|,|im|) with the same
// magnitude-aware rule as the real default: prec = max(floor(log10 M),0)+5.
// precOverride >= 1 forces that precision (the num2str(z,N) form). An element
// with exactly-zero imaginary part prints as a bare real (num2str(complex(5,0))
// = "5"). The DEFAULT-precision/N forms for complex ARRAYS use the reference engine's
// column-aligned layout and remain a deferred gap (see num2str).
keel::String num2strComplexScalar(keel::c64 z, keel::i32 precOverride,
                                  keel::Allocator *alloc = keel::default_allocator())
{
    const keel::f64 re = z.real(), im = z.imag();
    keel::i32 prec = precOverride;
    if (prec < 1) {
        const keel::f64 M = keel::max(keel::abs(re), keel::abs(im));
        prec = 5;
        if (M != 0.0) {
            const keel::i32 e = keel::as<keel::i32>(keel::floor(keel::log10(M)));
            prec = (e > 0 ? e : 0) + 5;
        }
    }
    if (prec > 99) prec = 99;
    char bufRe[64];
    const keel::f64 rv = (re == 0.0) ? 0.0 : re;   // normalise -0 -> 0
    std::snprintf(bufRe, sizeof(bufRe), "%.*g", prec, rv);
    if (im == 0.0) return keel::String::from(bufRe, alloc);

    char bufIm[64];
    keel::f64 iv = keel::abs(im);
    if (iv == 0.0) iv = 0.0;
    std::snprintf(bufIm, sizeof(bufIm), "%.*g", prec, iv);

    keel::String s(alloc);
    s.append(bufRe);
    s.push_back(im < 0.0 ? '-' : '+');
    s.append(bufIm);
    s.push_back('i');
    return s;
}

// Column-aligned layout for a COMPLEX, non-scalar array: each element
// formatted by num2strComplexScalar (imag==0 prints as plain real — the
// common complex-typed-storage-of-real-data case), columns padded to the
// max element width of the column, rows joined with '\n'.
// (bugs/opened/lang/num2str-complex-array.md)
keel::String num2strComplexArray(const Value &x, keel::i32 precOverride,
                                 keel::Allocator *alloc = keel::default_allocator())
{
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (rows * cols == 0) return keel::String(alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);
    const keel::c64 *d = cxv.data();

    bool anyImag = false, allInt = true;
    keel::f64 maxAbs = 0.0;
    for (keel::usize i = 0; i < rows * cols; ++i) {
        if (d[i].imag() != 0.0) anyImag = true;
        if (d[i].real() != keel::floor(d[i].real())) allInt = false;
        maxAbs = keel::max(maxAbs, keel::max(keel::abs(d[i].real()), keel::abs(d[i].imag())));
    }
    if (!anyImag) {
        auto *salloc = scratch.allocator();
        keel::Array<keel::String> cells(salloc);
        cells.reserve(rows * cols);
        keel::usize wmax = 0;
        for (keel::usize i = 0; i < rows * cols; ++i) {
            keel::String s = num2strComplexScalar(d[i], precOverride, salloc);
            wmax = keel::max(wmax, s.size());
            cells.push_back(keel::move(s));
        }
        const keel::usize W = allInt ? wmax + 2
                                     : (keel::as<keel::usize>(keel::max(0, keel::as<keel::i32>(keel::floor(keel::log10(maxAbs > 0 ? maxAbs : 1.0))))) + 5 + 7);
        keel::String out(salloc);
        for (keel::usize r = 0; r < rows; ++r) {
            if (r) out.push_back('\n');
            for (keel::usize c = 0; c < cols; ++c) {
                const keel::String &s = cells[r + c * rows];
                const keel::usize pad = W > s.size() ? W - s.size() : 0;
                if (allInt) {
                    out.append(s.as_ref());
                    for (keel::usize p = 0; p < pad; ++p) out.push_back(' ');
                } else {
                    for (keel::usize p = 0; p < pad; ++p) out.push_back(' ');
                    out.append(s.as_ref());
                }
            }
        }
        const keel::StringRef outRef = out.as_ref();
        keel::Array<keel::StringRef> lines(salloc);
        keel::usize pos = 0;
        while (pos <= outRef.size()) {
            const keel::StringRef rem = outRef.substr(pos, outRef.size() - pos);
            const keel::usize nl = rem.find('\n');
            if (nl == keel::kInvalidIndex) {
                lines.push_back(rem);
                break;
            }
            lines.push_back(rem.substr(0, nl));
            pos += nl + 1;
        }
        keel::usize commonLead = lines.empty() ? 0 : lines[0].size();
        keel::usize commonTrail = lines.empty() ? 0 : lines[0].size();
        for (const auto &L : lines) {
            keel::usize a = 0;
            while (a < L.size() && L[a] == ' ') ++a;
            commonLead = keel::min(commonLead, a);
            keel::usize b = 0;
            if (a < L.size()) {
                while (b < L.size() && L[L.size() - 1 - b] == ' ') ++b;
            }
            commonTrail = keel::min(commonTrail, b);
        }
        keel::String stripped(alloc);
        for (keel::usize i = 0; i < lines.size(); ++i) {
            if (i) stripped.push_back('\n');
            const keel::usize e = lines[i].size() > commonTrail ? lines[i].size() - commonTrail : 0;
            stripped.append(lines[i].substr(commonLead, e > commonLead ? e - commonLead : 0));
        }
        return stripped;
    }
    // regime 2: any nonzero imag — a+bi for every element
    keel::String out(alloc);
    for (keel::usize r = 0; r < rows; ++r) {
        if (r) out.push_back('\n');
        for (keel::usize c = 0; c < cols; ++c) {
            if (c) out.append("   ");
            const keel::c64 z = d[r + c * rows];
            char buf[64], buf2[64];
            std::snprintf(buf, sizeof buf, "%g", z.real());
            std::snprintf(buf2, sizeof buf2, "%g", keel::abs(z.imag()));
            out.append(buf);
            out.push_back((z.imag() < 0.0) ? '-' : '+');
            out.append(buf2);
            out.push_back('i');
        }
    }
    return out;
}

// The reference engine's default num2str column format for a REAL, non-scalar array.
keel::String num2strArrayFormat(const Value &x, keel::i32 N)
{
    const keel::usize n = x.numel();
    char fmt[32];
    if (N >= 1) {
        keel::i32 p = N; if (p > 99) p = 99;
        std::snprintf(fmt, sizeof(fmt), "%%%d.%dg", p + 7, p);
        return keel::String::from(fmt);
    }
    keel::f64 maxabs = 0.0;
    bool allInt = true;
    keel::i32 maxChars = 1;
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const auto dv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = dv[i];
        if (!keel::is_finite(v)) { allInt = false; continue; }
        const keel::f64 a = keel::abs(v);
        if (a > maxabs) maxabs = a;
        if (v != keel::floor(v)) allInt = false;
        char b[64];
        const keel::i32 len = std::snprintf(b, sizeof(b), "%.0f", a);
        if (len > maxChars) maxChars = len;
    }
    if (allInt) {
        std::snprintf(fmt, sizeof(fmt), "%%%d.0f", maxChars + 2);
        return keel::String::from(fmt);
    }
    keel::i32 p = 5;
    if (maxabs != 0.0) {
        const keel::i32 e = keel::as<keel::i32>(keel::floor(keel::log10(maxabs)));
        p = (e > 0 ? e : 0) + 5;
    }
    if (p > 99) p = 99;
    std::snprintf(fmt, sizeof(fmt), "%%%d.%dg", p + 7, p);
    return keel::String::from(fmt);
}

} // namespace

// ════════════════════════════════════════════════════════════════════════
// Public API
// ════════════════════════════════════════════════════════════════════════

// ── Conversion ──────────────────────────────────────────────────────────

// Reference-engine num2str signatures:
//   num2str(X)         → ~5 significant digits (default)
//   num2str(X, N)      → N significant digits, where N is integer
//   num2str(X, FMT)    → printf-style format
// See BUGS.md #26.


// A newline-joined layout string -> a char MATRIX with one row per line
// (right-padded to max width), matching the reference engine's num2str return shape.
static Value charMatrixFromLines(keel::StringRef s, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::StringRef> lines(scratch.allocator());
    keel::usize pos = 0;
    for (;;) {
        const keel::StringRef rem = s.substr(pos, s.size() - pos);
        const keel::usize nl = rem.find('\n');
        if (nl == keel::kInvalidIndex) {
            lines.push_back(rem);
            break;
        }
        lines.push_back(rem.substr(0, nl));
        pos += nl + 1;
    }
    if (lines.size() <= 1)
        return Value::fromString(s, mr);
    keel::usize maxW = 0;
    for (const auto &L : lines) maxW = keel::max(maxW, L.size());
    auto m = Value::matrix(lines.size(), maxW, ValueType::CHAR, mr);
    char *dst = static_cast<char *>(m.rawDataMut());
    for (keel::usize r = 0; r < lines.size(); ++r)
        for (keel::usize c = 0; c < maxW; ++c)
            dst[c * lines.size() + r] = (c < lines[r].size()) ? lines[r][c] : ' ';
    return m;
}

Value num2str(const Value &x, keel::Allocator *mr)
{
    if (x.isComplex()) {
        if (!x.isScalar()) {
            const keel::String layout = num2strComplexArray(x, -1);
            return charMatrixFromLines(layout.as_ref(), mr);
        }
        return Value::fromString(num2strComplexScalar(x.toComplex(), -1), mr);
    }
    if (x.isEmpty()) return Value::fromString("", mr);
    // Real, non-scalar: synthesise the reference engine's default column format and route
    // through the FMT overload (which handles per-row layout, common-blank-
    // column stripping, and NaN/Inf spelling).
    if (!x.isScalar()) {
        const keel::String afmt = num2strArrayFormat(x, -1);
        return num2str(x, afmt.as_ref(), mr);
    }
    const keel::f64 v = x.toScalar();
    // Reference-engine num2str default precision is MAGNITUDE-AWARE, not a fixed 5 sig
    // figs: it keeps ~4 digits after the integer part, so prec = digits-left-
    // of-decimal + 4 = max(floor(log10|v|),0) + 5. Hence num2str(1000000) =
    // "1000000" and num2str(1000000.5) = "1000000.5" (a fixed "%.5g" wrongly
    // gave "1e+06"). Non-finite values use the reference engine's capitalised spelling.
    if (keel::is_nan(v)) return Value::fromString("NaN", mr);
    if (keel::is_inf(v)) return Value::fromString(v < 0 ? "-Inf" : "Inf", mr);
    keel::i32 prec = 5;
    if (v != 0.0) {
        const keel::i32 e = keel::as<keel::i32>(keel::floor(keel::log10(keel::abs(v))));
        prec = (e > 0 ? e : 0) + 5;
    }
    char buf[512];
    return Value::fromString(keel::format_f64_general_to(v, prec, buf), mr);
}

Value num2str(const Value &x, keel::i32 N, keel::Allocator *mr)
{
    if (x.isComplex()) {
        if (!x.isScalar()) {
            keel::i32 n = N; if (n < 1) n = 1;
            const keel::String layout = num2strComplexArray(x, n);
            return charMatrixFromLines(layout.as_ref(), mr);
        }
        keel::i32 n = N; if (n < 1) n = 1;
        return Value::fromString(num2strComplexScalar(x.toComplex(), n), mr);
    }
    if (x.isEmpty()) return Value::fromString("", mr);
    // Real, non-scalar with explicit precision N: the reference engine uses a "%<N+7>.<N>g"
    // column field for every element (no integer-detection in the N form).
    if (!x.isScalar()) {
        const keel::String afmt = num2strArrayFormat(x, N);
        return num2str(x, afmt.as_ref(), mr);
    }
    const keel::f64 v = x.toScalar();
    keel::i32 n = N;
    if (n < 1)  n = 1;
    if (n > 99) n = 99;
    char buf[256];
    return Value::fromString(keel::format_f64_general_to(v, n, buf), mr);
}

Value num2str(const Value &x, keel::StringRef fmt,
              keel::Allocator *mr)
{
    // Route the value through the sprintf engine rather than a raw
    // snprintf(fmt, double): the engine handles integer conversions
    // (%d/%i/%u/%o/%x read an int from the va_list, so passing a double
    // straight to snprintf printed garbage — e.g. num2str(5,'%05d') gave
    // "00000" instead of "00005"), the non-integer->%e fallback, and the
    // Inf/NaN spelling. The reference engine then strips the leading AND trailing blank
    // COLUMNS common to all rows (keeping leading zeros and internal
    // spacing) and returns an N-row char matrix:
    //   num2str(pi,'%8.4f')                 -> "3.1416"
    //   num2str(5,'%05d')                   -> "00005"
    //   num2str([1.5 2.25 3.125],'%8.3f')   -> "1.500   2.250   3.125"  (1 row)
    //   num2str([1.5 2.25;3.1 4],'%8.3f')   -> 2x13 char matrix
    // The format is applied cyclically across each ROW (reference-engine sprintf
    // semantics), matching nk's sprintf which cycles a format over a
    // vector. NOTE: the DEFAULT-precision and integer-N forms for vector/
    // matrix inputs (num2str([1 2 3]) / num2str(v,4)) use the reference engine's
    // magnitude-dependent column-width algorithm and remain a deferred gap
    // (num2str still routes those to the scalar overloads, which throw
    // on non-scalars) — only the deterministic FMT form is handled here.

    // Scalar complex: apply the format to the real and imaginary parts
    // independently and join them re±|im|i (reference-engine num2str(3.14159-2.71828i,
    // '%.3f') -> "3.142-2.718i"). Complex ARRAYS remain a deferred gap.
    if (x.isComplex()) {
        if (!x.isScalar()) {
            // FMT form on a complex array: format both parts per element
            // and reuse the same column-aligned layout via the scalar N-form
            // approximation (apply fmt to both parts element-wise).
            const keel::usize rows = x.dims().rows();
            const keel::usize cols = x.dims().cols();
            if (rows * cols == 0) return Value::fromString("", mr);
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);
            const keel::c64 *d = cxv.data();
            auto *salloc = scratch.allocator();
            keel::Array<keel::String> cells(rows * cols, salloc);
            keel::Array<keel::usize> w(cols, keel::usize{0}, salloc);
            for (keel::usize r = 0; r < rows; ++r) {
                for (keel::usize c = 0; c < cols; ++c) {
                    const keel::c64 z = d[r + c * rows];
                    keel::String s = num2str(Value::scalar(z.real(), mr), fmt, mr).toString();
                    if (z.imag() != 0.0) {
                        s.push_back(z.imag() < 0.0 ? '-' : '+');
                        const keel::String si =
                            num2str(Value::scalar(keel::abs(z.imag()), mr), fmt, mr).toString();
                        s.append(si.as_ref());
                        s.push_back('i');
                    }
                    w[c] = keel::max(w[c], s.size());
                    cells[r * cols + c] = keel::move(s);
                }
            }
            keel::String out(salloc);
            for (keel::usize r = 0; r < rows; ++r) {
                if (r) out.push_back('\n');
                for (keel::usize c = 0; c < cols; ++c) {
                    if (c) out.push_back(' ');
                    const keel::String &cell = cells[r * cols + c];
                    for (keel::usize p = 0; p < w[c] - cell.size(); ++p)
                        out.push_back(' ');
                    out.append(cell.as_ref());
                }
            }
            return Value::fromString(out, mr);
        }
        const keel::c64 z = x.toComplex();
        keel::String s = num2str(Value::scalar(z.real(), mr), fmt, mr).toString();
        if (z.imag() == 0.0) return Value::fromString(s, mr);
        s.push_back(z.imag() < 0.0 ? '-' : '+');
        const keel::String si =
            num2str(Value::scalar(keel::abs(z.imag()), mr), fmt, mr).toString();
        s.append(si.as_ref());
        s.push_back('i');
        return Value::fromString(s, mr);
    }

    const keel::usize nrows = x.dims().rows();
    const keel::usize ncols = x.dims().cols();
    if (nrows * ncols == 0)
        return Value::fromString("", mr);

    Value fmtVal = Value::fromString(fmt, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *salloc = scratch.allocator();
    auto rawRows = keel::Array<keel::String>(salloc);
    rawRows.reserve(nrows);

    const auto xv = x.viewDouble(scratch);
    // Build one formatted string per row (format cycled across the row's
    // columns, in column order).
    for (keel::usize r = 0; r < nrows; ++r) {
        Value rowv = Value::matrix(1, ncols, ValueType::DOUBLE, mr);
        keel::f64 *rd = rowv.doubleDataMut();
        for (keel::usize c = 0; c < ncols; ++c)
            rd[c] = xv[c * nrows + r];
        keel::ArrayRef<Value> args(&rowv, 1);
        rawRows.push_back(sprintf(fmtVal, args, mr).toString());
    }

    auto leadingWS = [](keel::StringRef s) {
        keel::usize k = 0;
        while (k < s.size() && (s[k] == ' ' || s[k] == '\t')) ++k;
        return k;
    };
    auto trailingWS = [](keel::StringRef s) {
        keel::usize k = 0;
        while (k < s.size() && (s[s.size() - 1 - k] == ' ' || s[s.size() - 1 - k] == '\t'))
            ++k;
        return k;
    };

    // Strip the leading/trailing blank columns common to ALL rows (= the
    // minimum leading/trailing whitespace run over the rows). For a scalar
    // this reproduces the old find_first_not_of/find_last_not_of trim.
    keel::usize kLead = keel::kInvalidIndex, kTrail = keel::kInvalidIndex;
    for (const auto &s : rawRows) {
        kLead  = keel::min(kLead,  leadingWS(s.as_ref()));
        kTrail = keel::min(kTrail, trailingWS(s.as_ref()));
    }
    if (kLead == keel::kInvalidIndex) kLead = 0;
    if (kTrail == keel::kInvalidIndex) kTrail = 0;

    keel::Array<keel::StringRef> rows(salloc);
    rows.reserve(nrows);
    keel::usize maxW = 0;
    for (const auto &s : rawRows) {
        const keel::usize len = s.size();
        // A row that is entirely whitespace collapses to empty.
        keel::StringRef trimmed = (kLead + kTrail >= len)
            ? keel::StringRef("", 0)
            : s.as_ref().substr(kLead, len - kLead - kTrail);
        rows.push_back(trimmed);
        maxW = keel::max(maxW, trimmed.size());
    }

    if (nrows == 1)
        return Value::fromString(rows[0], mr);

    // Right-pad each row to maxW and emit an nrows x maxW char matrix
    // (column-major). Rows are equal length for fixed-width formats; the
    // pad only matters for variable-width formats.
    auto m = Value::matrix(nrows, maxW, ValueType::CHAR, mr);
    char *dst = static_cast<char *>(m.rawDataMut());
    for (keel::usize r = 0; r < nrows; ++r)
        for (keel::usize c = 0; c < maxW; ++c)
            dst[c * nrows + r] = (c < rows[r].size()) ? rows[r][c] : ' ';
    return m;
}

Value int2str(const Value &x, keel::Allocator *mr)
{
    // Reference-engine int2str: round half away from zero (std::round), render as a
    // plain integer with no decimals or scientific notation. Inf/-Inf/NaN
    // pass through. For complex input the reference engine operates on the REAL part (the
    // imaginary part is discarded): int2str(3.6+1.2i) = "4".

    // Vector / 2-D matrix: round every element FIRST (printf %.0f rounds
    // half-to-even, but int2str rounds half-away-from-zero), then format with
    // a fixed integer field W = digits(max|rounded|) + 2 and route through the
    // num2str FMT path (per-row layout + common-blank-column strip).
    if (!x.isEmpty() && !x.isScalar() && !x.dims().is3D()) {
        const keel::usize n = x.numel();
        const bool cplx = x.isComplex();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> xv =
            cplx ? keel::ArrayRef<keel::f64>{} : x.viewDouble(scratch);
        const keel::ArrayRef<keel::c64> cxv =
            cplx ? x.viewComplex(scratch) : keel::ArrayRef<keel::c64>{};
        Value rounded = Value::matrix(x.dims().rows(), x.dims().cols(),
                                      ValueType::DOUBLE, mr);
        keel::f64 *rd = rounded.doubleDataMut();
        keel::f64 maxabs = 0.0;
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 vi = cplx ? cxv[i].real() : xv[i];
            keel::f64 r = keel::is_finite(vi) ? keel::round(vi) : vi;
            if (r == 0.0) r = 0.0;   // normalise -0 -> 0
            rd[i] = r;
            if (keel::is_finite(r) && keel::abs(r) > maxabs) maxabs = keel::abs(r);
        }
        keel::i32 ndigits = 1;
        if (maxabs >= 1.0)
            ndigits = keel::as<keel::i32>(keel::floor(keel::log10(maxabs))) + 1;
        keel::String fmt = keel::format("%{}.0f", ndigits + 2);
        return num2str(rounded, fmt.as_ref(), mr);
    }
    if (x.isEmpty()) return Value::fromString("", mr);

    const keel::f64 v = x.isComplex() ? x.toComplex().real() : x.toScalar();
    if (keel::is_nan(v))
        return Value::fromString("NaN", mr);
    if (keel::is_inf(v))
        return Value::fromString(v < 0 ? "-Inf" : "Inf", mr);
    keel::f64 r = keel::round(v);
    if (r == 0.0) r = 0.0;          // normalise -0 -> 0
    char buf[64];
    return Value::fromString(keel::format_f64_fixed_to(r, 0, buf), mr);
}

Value validatestring(const Value &str, const Value &valid,
                     keel::Allocator *mr)
{
    const keel::StringRef sRef = str.asStringRef();

    // Candidates (original case) from a cell array, string array, or a lone
    // char vector.
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::StringRef> cands(scratch.allocator());
    if (valid.isCell() || valid.isString()) {
        const auto &vec = valid.cellDataVec();
        for (const auto &e : vec) cands.push_back(e.asStringRef());
    } else if (valid.isChar()) {
        cands.push_back(valid.asStringRef());
    } else {
        throw Error("validatestring: second argument must be a cell array of "
                    "char vectors or a string array",
                     0, 0, "validatestring", "", "numkit:validatestring:badList");
    }

    // 1) Exact (case-insensitive) match wins.
    for (const auto &c : cands)
        if (c.equals_ignore_ascii_case(sRef))
            return Value::fromString(c, mr);

    // 2) Case-insensitive leading-substring (prefix) matches.
    keel::Array<keel::StringRef> pre(scratch.allocator());
    for (const auto &c : cands) {
        if (c.size() >= sRef.size() &&
            c.substr(0, sRef.size()).equals_ignore_ascii_case(sRef))
            pre.push_back(c);
    }
    if (pre.empty())
        throw Error(keel::format("validatestring: '{}' did not match any valid string", sRef),
                     0, 0, "validatestring", "", "numkit:validatestring:unrecognized");
    if (pre.size() == 1)
        return Value::fromString(pre[0], mr);

    // 3) Multiple prefix matches: unambiguous only if the shortest is itself a
    //    leading substring of every other match (then return the shortest).
    keel::StringRef shortest = pre[0];
    for (const auto p : pre)
        if (p.size() < shortest.size()) shortest = p;
    bool prefixOfAll = true;
    for (const auto p : pre) {
        if (!(p.size() >= shortest.size() &&
              p.substr(0, shortest.size()).equals_ignore_ascii_case(shortest))) {
            prefixOfAll = false;
            break;
        }
    }
    if (prefixOfAll)
        return Value::fromString(shortest, mr);
    throw Error(keel::format("validatestring: '{}' matches multiple valid strings", sRef),
                 0, 0, "validatestring", "", "numkit:validatestring:ambiguous");
}

Value str2num(const Value &s, keel::Allocator *mr)
{
    const keel::String str = s.toString();
    keel::StringRef ref = str.as_ref();
    while (!ref.empty() && keel::is_ascii_space(ref.front())) ref = ref.substr(1);
    while (!ref.empty() && keel::is_ascii_space(ref.back())) ref = ref.substr(0, ref.size() - 1);
    auto parsed = keel::parse_f64(ref);
    if (!parsed.is_ok())
        return Value();
    return Value::scalar(parsed.value(), mr);
}

// Parse a numeric substring with keel::parse_f64; the ENTIRE string must be consumed
// (else NaN). Empty -> defVal. ('42abc' / '42 7' -> NaN; 'Inf'/'-Inf'/'NaN' parse.)
static keel::f64 strtodFull(keel::StringRef t, keel::f64 defVal)
{
    if (t.empty()) return defVal;
    auto parsed = keel::parse_f64(t);
    if (!parsed.is_ok()) return keel::Limits<keel::f64>::quiet_nan();
    return parsed.value();
}

// Parse ONE token the way reference-engine str2double does: strip ALL commas (thousands
// separators) and ALL whitespace (the reference engine tolerates spaces even inside complex
// literals, e.g. ' 2 + 3i '), then the ENTIRE remaining token must parse as a
// single real OR complex number — otherwise NaN. Complex: a trailing lowercase
// 'i' or 'j' marks the imaginary part ('2i', '1+2i', '1-2j', 'i', '-i',
// '3.5+1.5i', '1e-3+2i', 'Infi'); the real/imag split is the LAST '+'/'-' that
// is not an exponent sign. Capital 'I'/'J' are NOT imaginary (-> real parse).
struct Str2DoubleResult { keel::f64 re; keel::f64 im; bool isComplex; };

static Str2DoubleResult str2doubleParse(keel::StringRef str)
{
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    auto isWs = [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    };
    // Strip commas (thousands separators); trim SURROUNDING whitespace only.
    keel::String tBuf;
    tBuf.reserve(str.size());
    for (char c : str) if (c != ',') tBuf.push_back(c);
    keel::usize b = 0;
    while (b < tBuf.size() && isWs(tBuf[b])) ++b;
    if (b == tBuf.size()) return {nan, 0.0, false};   // empty / all-whitespace
    keel::usize e = tBuf.size() - 1;
    while (e > b && isWs(tBuf[e])) --e;
    const keel::StringRef t = tBuf.as_ref().substr(b, e - b + 1);

    const char last = t[t.size() - 1];
    if (last != 'i' && last != 'j')               // pure real
        return { strtodFull(t, nan), 0.0, false };   // internal whitespace -> NaN

    // COMPLEX: the reference engine tolerates whitespace around the +/- and the i/j
    // (e.g. ' 2 + 3i '), so strip ALL remaining whitespace before splitting.
    keel::String c2;
    c2.reserve(t.size());
    for (char ch : t) if (!isWs(ch)) c2.push_back(ch);
    const keel::StringRef body = c2.as_ref().substr(0, c2.size() - 1);   // drop the i/j
    // Split at the rightmost +/- at index >= 1 whose predecessor is not e/E
    // (so exponent signs like the '-' in '1e-3' are not treated as a split).
    keel::usize split = keel::kInvalidIndex;
    for (keel::usize k = body.size(); k-- > 1; ) {
        const char c = body[k];
        if ((c == '+' || c == '-') && body[k - 1] != 'e' && body[k - 1] != 'E') {
            split = k; break;
        }
    }
    auto parseImag = [&](keel::StringRef is) -> keel::f64 {
        keel::StringRef m = is;
        keel::f64 sign = 1.0;
        if (!m.empty() && (m[0] == '+' || m[0] == '-')) {
            if (m[0] == '-') sign = -1.0;
            m = m.substr(1, m.size() - 1);
        }
        if (m.empty()) return sign;               // bare i / +i / -i  -> ±1
        return sign * strtodFull(m, nan);
    };
    keel::f64 re, im;
    if (split == keel::kInvalidIndex) {
        re = 0.0;
        im = parseImag(body);
    } else {
        re = strtodFull(body.substr(0, split), nan);
        im = parseImag(body.substr(split, body.size() - split));
    }
    return { re, im, true };
}

Value str2double(const Value &s, keel::Allocator *mr)
{
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();

    // A cell array of char/string vectors OR a non-scalar string array maps
    // element-wise to a matrix of the SAME shape (reference-engine str2double). NaN where
    // an element fails to parse, is empty, or is not char/string. The output is
    // COMPLEX iff ANY element parses as a complex literal (real elements then
    // carry a zero imaginary part); otherwise it stays DOUBLE (zero regression).
    if (s.isCell() || (s.isString() && s.numel() != 1)) {
        const keel::usize r = keel::as<keel::usize>(s.dims().rows());
        const keel::usize c = keel::as<keel::usize>(s.dims().cols());
        const keel::usize n = s.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<Str2DoubleResult> res(n, scratch.allocator());
        bool anyComplex = false;
        for (keel::usize i = 0; i < n; ++i) {
            if (s.isCell()) {
                const Value &el = s.cellAt(i);
                res[i] = el.isText()
                             ? str2doubleParse(el.asStringRef())
                             : Str2DoubleResult{nan, 0.0, false};
            } else {
                res[i] = str2doubleParse(s.stringElemRef(i));
            }
            anyComplex = anyComplex || res[i].isComplex;
        }
        if (anyComplex) {
            Value out = Value::matrix(r, c, ValueType::COMPLEX, mr);
            keel::c64 *od = out.complexDataMut();
            for (keel::usize i = 0; i < n; ++i) od[i] = keel::c64(res[i].re, res[i].im);
            return out;
        }
        Value out = Value::matrix(r, c, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        for (keel::usize i = 0; i < n; ++i) od[i] = res[i].re;
        return out;
    }

    // Scalar char array / string scalar → scalar double (or complex scalar).
    const Str2DoubleResult res = str2doubleParse(s.asStringRef());
    if (res.isComplex) {
        Value out = Value::matrix(1, 1, ValueType::COMPLEX, mr);
        out.complexDataMut()[0] = keel::c64(res.re, res.im);
        return out;
    }
    return Value::scalar(res.re, mr);
}



Value mat2str(const Value &x, keel::i32 precision, keel::Allocator *mr)
{
    // CHAR: render a quoted char literal (reference engine). A char row ->
    // 'abc'; a multi-row char matrix -> ['ab';'cd']; empty char '' -> "''".
    // Internal single quotes are doubled ('a''b'). Checked before the empty
    // guard so '' produces "''" rather than "[]".
    if (x.isChar()) {
        if (x.dims().ndim() > 2)
            throw Error("mat2str: only 2-D inputs are supported",
                         0, 0, "mat2str", "", "numkit:mat2str:rank");
        const keel::usize R = x.dims().rows(), C = x.dims().cols();
        const char *cd = (x.numel() > 0) ? x.charData() : nullptr;
        auto appendQuotedRow = [&](keel::String &dst, keel::usize r) {
            dst.push_back('\'');
            for (keel::usize c = 0; c < C; ++c) {
                const char ch = cd[c * R + r];   // col-major
                if (ch == '\'') dst.push_back('\'');   // double internal quote
                dst.push_back(ch);
            }
            dst.push_back('\'');
        };
        if (R <= 1) {
            keel::String s;
            appendQuotedRow(s, 0);
            return Value::fromString(s, mr);
        }
        keel::String out;
        out.push_back('[');
        for (keel::usize r = 0; r < R; ++r) {
            if (r > 0) out.push_back(';');
            appendQuotedRow(out, r);
        }
        out.push_back(']');
        return Value::fromString(out, mr);
    }

    if (x.isEmpty())
        return Value::fromString("[]", mr);

    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("mat2str: only 2-D inputs are supported",
                     0, 0, "mat2str", "", "numkit:mat2str:rank");
    const keel::usize R = d.rows(), C = d.cols();

    // Logical: elements print as the words true / false (reference engine),
    // e.g. mat2str(true) -> "true", mat2str([true false]) -> "[true false]".
    if (x.isLogical()) {
        auto fmtL = [](bool v) -> const char * {
            return v ? "true" : "false";
        };
        if (x.isScalar())
            return Value::fromString(fmtL(x.toScalar() != 0.0), mr);
        const keel::u8 *ld = x.logicalData();
        keel::String out;
        out.push_back('[');
        for (keel::usize r = 0; r < R; ++r) {
            if (r > 0) out.push_back(';');
            for (keel::usize c = 0; c < C; ++c) {
                if (c > 0) out.push_back(' ');
                out.append(fmtL(ld[c * R + r] != 0));
            }
        }
        out.push_back(']');
        return Value::fromString(out, mr);
    }

    const keel::i32 prec = keel::clamp(precision, 1, 99);
    auto appendFmt = [prec](keel::String &dst, keel::f64 v) {
        if (v == 0.0) v = 0.0;   // normalize -0 → 0 (reference engine never prints "-0")
        char buf[64];
        dst.append(keel::format_f64_general_to(v, prec, buf));
    };

    // Complex: format each element INDEPENDENTLY (matches reference-engine mat2str) —
    // an element with exactly-zero imaginary part prints as a bare real, even
    // when other elements of the same array are complex. E.g.
    // mat2str(complex([5 3],[0 4])) -> "[5 3+4i]" (NOT "[5+0i 3+4i]"); an
    // all-zero-imag complex array therefore prints fully real ("[1 2]").
    if (x.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);
        const keel::c64 *cd = cxv.data();
        const keel::usize n = x.numel();
        auto appendFmtC = [&](keel::String &dst, const keel::c64 &z) {
            const keel::f64 im = z.imag();
            appendFmt(dst, z.real());
            if (im != 0.0) {
                dst.push_back(im < 0.0 ? '-' : '+');
                appendFmt(dst, im < 0.0 ? -im : im);
                dst.push_back('i');
            }
        };
        if (x.isScalar()) {
            keel::String s;
            appendFmtC(s, cd[0]);
            return Value::fromString(s, mr);
        }
        keel::String out;
        out.reserve(n * keel::as<keel::usize>(prec + 8) + R + 4);
        out.push_back('[');
        for (keel::usize r = 0; r < R; ++r) {
            if (r > 0) out.push_back(';');
            for (keel::usize c = 0; c < C; ++c) {
                if (c > 0) out.push_back(' ');
                appendFmtC(out, cd[c * R + r]);
            }
        }
        out.push_back(']');
        return Value::fromString(out, mr);
    }

    // Real numeric (double / single / int8..uint64). Read via toScalar/viewDouble so
    // integer and single arrays format the same way reference-engine mat2str does:
    // bare values with no class wrapper (mat2str(int8([1 2])) -> "[1 2]").
    if (x.isScalar()) {
        keel::String s;
        appendFmt(s, x.toScalar());
        return Value::fromString(s, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    keel::String out;
    out.reserve(R * C * keel::as<keel::usize>(prec + 4) + R + 4);
    out.push_back('[');
    for (keel::usize r = 0; r < R; ++r) {
        if (r > 0) out.push_back(';');
        for (keel::usize c = 0; c < C; ++c) {
            if (c > 0) out.push_back(' ');
            appendFmt(out, xv[c * R + r]);
        }
    }
    out.push_back(']');
    return Value::fromString(out, mr);
}

Value num2str(const Value &x, const Value &spec, keel::Allocator *mr)
{
    if (spec.isUnset())
        return num2str(x, mr);
    if (spec.isText())
        return num2str(x, spec.toString(), mr);
    return num2str(x, argcheck::expectedInteger(
        argcheck::expectedReal(spec, 1, "precision", "num2str"), 1, "precision", "num2str"), mr);
}

Value mat2str(const Value &x, const Value &opt1, const Value &opt2, keel::Allocator *mr)
{
    keel::i32 prec = 15;
    bool withClass = false;
    const Value *opts[2] = {&opt1, &opt2};
    for (const Value *ap : opts) {
        const Value &a = *ap;
        if (a.isUnset()) continue;
        if (a.isText()) {
            keel::String s = a.toString();
            s.to_ascii_lower_in_place();
            if (s == "class") withClass = true;
        } else if (!a.isEmpty()) {
            prec = argcheck::expectedInteger(
                argcheck::expectedReal(a, 2, "precision", "mat2str"), 2, "precision", "mat2str");
        }
    }
    Value r = mat2str(x, prec, mr);
    if (withClass) {
        keel::String wrapped = keel::format("{}({})", mtypeName(x.type()), r.toString());
        r = Value::fromString(wrapped, mr);
    }
    return r;
}

Value validatestring(const Value &str, const Value &validStrings,
                     keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "validatestring");
    return validatestring(str, validStrings, mr);
}

Value string(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::stringScalar("", mr);
    return toString(args[0], mr);
}

Value charArray(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return toChar(x, mr);
}

Value strvcat(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    for (const auto &a : args) {
        if (!a.isEmpty())
            return toChar(a, mr);
    }
    return Value::matrix(0, 0, ValueType::CHAR, mr);
}

} // namespace numkit::builtin
