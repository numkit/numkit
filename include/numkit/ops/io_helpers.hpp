// toolboxes/builtin/src/io_helpers.hpp
//
// Private helpers shared between fileio.cpp (fread/fwrite) and
// scan.cpp (fscanf/sscanf/textscan). Not a public header — lives
// in src/ and is only on the PRIVATE include path for toolboxes/builtin.

#pragma once

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/optional.h>
#include <keel/format.h>
#include <keel/utf8.h>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::ops {

// ── SizeSpec: fread / fscanf size-argument parsing ───────────────────
struct SizeSpec
{
    enum class Kind { Flat, Matrix };
    Kind kind;
    keel::usize limit;
    keel::usize rows;
    keel::usize cols;
    bool matrix() const { return kind == Kind::Matrix; }
};

inline SizeSpec parseReadSize(const Value &sz, const char *fn)
{
    if (sz.isScalar()) {
        keel::f64 s = sz.toScalar();
        if (keel::is_inf(s))
            return SizeSpec{SizeSpec::Kind::Flat, keel::Limits<keel::usize>::kMax, 0, 0};
        if (s < 0 || !keel::is_finite(s))
            throw Error(keel::format("{}: size must be Inf or a non-negative integer", fn));
        return SizeSpec{SizeSpec::Kind::Flat, keel::as<keel::usize>(s), 0, 0};
    }
    if (sz.numel() == 2) {
        keel::f64 r = sz(0);
        keel::f64 c = sz(1);
        if (r < 0 || !keel::is_finite(r) || keel::is_inf(r))
            throw Error(keel::format("{}: rows in [m n] must be finite non-negative", fn));
        keel::usize rows = keel::as<keel::usize>(r);
        keel::usize cols;
        keel::usize limit;
        if (keel::is_inf(c)) {
            cols = keel::Limits<keel::usize>::kMax;
            limit = keel::Limits<keel::usize>::kMax;
        } else {
            if (c < 0 || !keel::is_finite(c))
                throw Error(keel::format("{}: cols in [m n] must be finite non-negative or Inf", fn));
            cols = keel::as<keel::usize>(c);
            limit = rows * cols;
        }
        return SizeSpec{SizeSpec::Kind::Matrix, limit, rows, cols};
    }
    throw Error(keel::format("{}: size must be scalar, Inf, or a 2-element vector", fn));
}

inline Value shapeFreadOutput(const keel::f64 *values, keel::usize n,
                              SizeSpec sz, keel::Allocator *mr = nullptr)
{
    if (!sz.matrix()) {
        if (n == 0)
            return Value::matrix(0, 0, ValueType::DOUBLE, mr);
        Value M = Value::matrix(n, 1, ValueType::DOUBLE, mr);
        keel::copy_n(values, n, M.doubleDataMut());
        return M;
    }
    keel::usize cols_out = (sz.cols == keel::Limits<keel::usize>::kMax)
                          ? (sz.rows == 0 ? 0 : (n + sz.rows - 1) / sz.rows)
                          : sz.cols;
    if (sz.rows == 0 || cols_out == 0)
        return Value::matrix(sz.rows, cols_out, ValueType::DOUBLE, mr);
    Value M = Value::matrix(sz.rows, cols_out, ValueType::DOUBLE, mr);
    keel::copy_n(values, n, M.doubleDataMut());
    return M;
}

struct PrecisionInfo
{
    keel::i32 first;        // 0 = unsigned, 1 = signed, 2 = float
    keel::usize second;     // source element size in bytes (1, 2, 4, 8)
    ValueType srcType = ValueType::DOUBLE;
    ValueType outType = ValueType::DOUBLE;
    keel::usize blockCount = 1; // N in 'N*source' before skip
};

namespace detail {

struct SinglePrecisionToken
{
    keel::i32 kind;
    keel::usize bytes;
    ValueType type;
};

inline keel::Optional<SinglePrecisionToken> parsePrecisionToken(keel::StringRef raw)
{
    keel::StringRef s = raw.trim();
    keel::SmallString<64> p;
    for (char c : s) p.push_back(keel::to_ascii_lower(c));

    if (p == "char" || p == "char*1")
        return SinglePrecisionToken{0, 1, ValueType::CHAR};
    if (p == "uint8" || p == "uchar" || p == "unsigned char")
        return SinglePrecisionToken{0, 1, ValueType::UINT8};
    if (p == "int8" || p == "schar" || p == "signed char" || p == "integer*1")
        return SinglePrecisionToken{1, 1, ValueType::INT8};
    if (p == "uint16" || p == "ushort" || p == "unsigned short")
        return SinglePrecisionToken{0, 2, ValueType::UINT16};
    if (p == "int16" || p == "short" || p == "integer*2")
        return SinglePrecisionToken{1, 2, ValueType::INT16};
    if (p == "uint32" || p == "uint" || p == "unsigned int" || p == "ulong" || p == "unsigned long")
        return SinglePrecisionToken{0, 4, ValueType::UINT32};
    if (p == "int32" || p == "int" || p == "long" || p == "integer*4")
        return SinglePrecisionToken{1, 4, ValueType::INT32};
    if (p == "uint64")
        return SinglePrecisionToken{0, 8, ValueType::UINT64};
    if (p == "int64" || p == "integer*8")
        return SinglePrecisionToken{1, 8, ValueType::INT64};
    if (p == "single" || p == "float" || p == "float32" || p == "real*4")
        return SinglePrecisionToken{2, 4, ValueType::SINGLE};
    if (p == "double" || p == "float64" || p == "real*8")
        return SinglePrecisionToken{2, 8, ValueType::DOUBLE};
    return keel::kNullOpt;
}

} // namespace detail

// ── Precision + endian parsing (fread / fwrite) ──────────────────────
// Supports 'source', '*source', 'source=>dest', 'N*source', and 'N*source=>dest'.
inline keel::Optional<PrecisionInfo> parsePrecision(keel::StringRef raw)
{
    keel::StringRef s = raw.trim();
    if (s.empty())
        return keel::kNullOpt;

    keel::StringRef lhs = s;
    keel::StringRef rhs{};
    const keel::usize arrow = s.find("=>");
    if (arrow != keel::kInvalidIndex) {
        lhs = s.substr(0, arrow).trim();
        rhs = s.substr(arrow + 2).trim();
        if (rhs.empty())
            return keel::kNullOpt;
    }

    bool starShorthand = false;
    if (!lhs.empty() && lhs[0] == '*') {
        starShorthand = true;
        lhs = lhs.substr(1).trim();
    }

    keel::usize blockCount = 1;
    const keel::usize starPos = lhs.find('*');
    if (starPos != keel::kInvalidIndex && starPos > 0) {
        const keel::StringRef prefix = lhs.substr(0, starPos).trim();
        bool allDigits = !prefix.empty();
        for (char c : prefix) {
            if (c < '0' || c > '9') {
                allDigits = false;
                break;
            }
        }
        if (allDigits) {
            keel::usize n = 0;
            for (char c : prefix)
                n = n * 10 + keel::as<keel::usize>(c - '0');
            if (n == 0)
                return keel::kNullOpt;
            blockCount = n;
            lhs = lhs.substr(starPos + 1).trim();
            if (!lhs.empty() && lhs[0] == '*') {
                starShorthand = true;
                lhs = lhs.substr(1).trim();
            }
        }
    }

    const auto srcTok = detail::parsePrecisionToken(lhs);
    if (!srcTok)
        return keel::kNullOpt;

    ValueType outType = ValueType::DOUBLE;
    if (arrow != keel::kInvalidIndex) {
        const auto dstTok = detail::parsePrecisionToken(rhs);
        if (!dstTok)
            return keel::kNullOpt;
        outType = dstTok->type;
    } else if (starShorthand) {
        outType = srcTok->type;
    }

    return PrecisionInfo{srcTok->kind, srcTok->bytes, srcTok->type, outType, blockCount};
}

// Returns true for big-endian, false for little-endian. 'native' → LE
// because every target we support (x86_64, ARM64, WASM) is LE.
inline bool parseEndian(keel::StringRef raw, const char *fn)
{
    keel::SmallString<32> lo;
    for (char c : raw) lo.push_back(keel::to_ascii_lower(c));
    if (lo == "b" || lo == "ieee-be" || lo == "ieee-be.l64") return true;
    if (lo == "l" || lo == "ieee-le" || lo == "ieee-le.l64"
        || lo == "n" || lo == "native")
        return false;
    throw Error(keel::format("{}: unsupported machine format '{}'", fn, raw));
}

inline void byteSwap(char *p, keel::usize n)
{
    for (keel::usize i = 0, j = n - 1; i < j; ++i, --j) {
        char tmp = p[i];
        p[i] = p[j];
        p[j] = tmp;
    }
}

} // namespace numkit::ops
