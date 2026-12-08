// toolboxes/builtin/src/data_io/fileio.cpp
//
// Simple file-I/O builtins (fopen/fclose/fgetl/fgets/feof/ferror/
// ftell/fseek/frewind). fread/fwrite + scan family live elsewhere
// (6c.8.4b / 6c.8.5) because they need the shared precision / size
// helpers.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/io/file_io/fileio.hpp>

#include <numkit/sys/fs_context.hpp>
#include <numkit/value/error.hpp>

#include "io/io_internal.hpp"


namespace numkit::io {
using ::numkit::ops::parseReadSize;
using ::numkit::ops::SizeSpec;

// ════════════════════════════════════════════════════════════════════════
// Shared small helper
// ════════════════════════════════════════════════════════════════════════

namespace {

struct PrecisionInfo
{
    keel::i32 first;        // 0 = unsigned, 1 = signed, 2 = float
    keel::usize second;     // source element size in bytes (1, 2, 4, 8)
    ValueType srcType = ValueType::DOUBLE;
    ValueType outType = ValueType::DOUBLE;
    keel::usize blockCount = 1; // N in 'N*source' before skip
};

struct SinglePrecisionToken
{
    keel::i32 kind;
    keel::usize bytes;
    ValueType type;
};

keel::Optional<SinglePrecisionToken> parsePrecisionToken(keel::StringRef raw)
{
    keel::StringRef s = raw.trim();
    if (s.is_one_of_ignore_ascii_case({"char", "char*1"}))
        return SinglePrecisionToken{0, 1, ValueType::CHAR};
    if (s.is_one_of_ignore_ascii_case({"uint8", "uchar", "unsigned char"}))
        return SinglePrecisionToken{0, 1, ValueType::UINT8};
    if (s.is_one_of_ignore_ascii_case({"int8", "schar", "signed char", "integer*1"}))
        return SinglePrecisionToken{1, 1, ValueType::INT8};
    if (s.is_one_of_ignore_ascii_case({"uint16", "ushort", "unsigned short"}))
        return SinglePrecisionToken{0, 2, ValueType::UINT16};
    if (s.is_one_of_ignore_ascii_case({"int16", "short", "integer*2"}))
        return SinglePrecisionToken{1, 2, ValueType::INT16};
    if (s.is_one_of_ignore_ascii_case({"uint32", "uint", "unsigned int", "ulong", "unsigned long"}))
        return SinglePrecisionToken{0, 4, ValueType::UINT32};
    if (s.is_one_of_ignore_ascii_case({"int32", "int", "long", "integer*4"}))
        return SinglePrecisionToken{1, 4, ValueType::INT32};
    if (s.equals_ignore_ascii_case("uint64"))
        return SinglePrecisionToken{0, 8, ValueType::UINT64};
    if (s.is_one_of_ignore_ascii_case({"int64", "integer*8"}))
        return SinglePrecisionToken{1, 8, ValueType::INT64};
    if (s.is_one_of_ignore_ascii_case({"single", "float", "float32", "real*4"}))
        return SinglePrecisionToken{2, 4, ValueType::SINGLE};
    if (s.is_one_of_ignore_ascii_case({"double", "float64", "real*8"}))
        return SinglePrecisionToken{2, 8, ValueType::DOUBLE};
    return keel::kNullOpt;
}

// Supports 'source', '*source', 'source=>dest', 'N*source', and 'N*source=>dest'.
keel::Optional<PrecisionInfo> parsePrecision(keel::StringRef raw)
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
        if (!prefix.empty() && keel::is_ascii_digit(prefix[0])) {
            if (auto parsed = keel::parse_u64(prefix); parsed.is_ok()) {
                if (parsed.value() == 0)
                    return keel::kNullOpt;
                blockCount = keel::as<keel::usize>(parsed.value());
                lhs = lhs.substr(starPos + 1).trim();
                if (!lhs.empty() && lhs[0] == '*') {
                    starShorthand = true;
                    lhs = lhs.substr(1).trim();
                }
            }
        }
    }

    const auto srcTok = parsePrecisionToken(lhs);
    if (!srcTok)
        return keel::kNullOpt;

    ValueType outType = ValueType::DOUBLE;
    if (arrow != keel::kInvalidIndex) {
        const auto dstTok = parsePrecisionToken(rhs);
        if (!dstTok)
            return keel::kNullOpt;
        outType = dstTok->type;
    } else if (starShorthand) {
        outType = srcTok->type;
    }

    return PrecisionInfo{srcTok->kind, srcTok->bytes, srcTok->type, outType, blockCount};
}

// Returns true for big-endian, false for little-endian. 'native' -> LE
// because every target we support (x86_64, ARM64, WASM) is LE.
bool parseEndian(keel::StringRef raw, const char *fn)
{
    if (raw.is_one_of_ignore_ascii_case({"b", "ieee-be", "ieee-be.l64"}))
        return true;
    if (raw.is_one_of_ignore_ascii_case({"l", "ieee-le", "ieee-le.l64", "n", "native"}))
        return false;
    throw Error(keel::format("{}: unsupported machine format '{}'", fn, raw));
}

void byteSwap(char *p, keel::usize n) noexcept
{
    keel::reverse(p, p + n);
}

FsContext::OpenFile *requireReadFid(FsContext &fs, keel::ArrayRef<Value> args, const char *fn)
{
    if (args.empty() || !args[0].isScalar())
        throw Error(keel::format("{}: file identifier required", fn));
    keel::i32 fid = keel::as<keel::i32>(args[0].toScalar());
    auto *f = fs.findFile(fid);
    if (!f || !f->forRead)
        throw Error(keel::format("{}: invalid file identifier", fn));
    return f;
}

} // namespace

// ════════════════════════════════════════════════════════════════════════
// Public API
// ════════════════════════════════════════════════════════════════════════

void fopen(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (args.empty() || !args[0].isChar())
        throw Error("fopen: filename must be a char array");

    // `fopen('all')` — only as the sole argument — returns a row vector
    // of every user-opened fid. With a mode arg, 'all' becomes a literal
    // filename instead.
    if (args.size() == 1 && args[0].toString() == "all") {
        auto ids = fs.openFileIds();
        if (!outs.empty()) {
            if (ids.empty()) {
                outs[0] = Value::matrix(1, 0, ValueType::DOUBLE, mr);
            } else {
                auto row = Value::matrix(1, ids.size(), ValueType::DOUBLE, mr);
                keel::f64 *d = row.doubleDataMut();
                for (keel::usize i = 0; i < ids.size(); ++i)
                    d[i] = keel::as<keel::f64>(ids[i]);
                outs[0] = keel::move(row);
            }
        }
        return;
    }

    keel::String path = args[0].toString();
    keel::String mode = (args.size() >= 2 && args[1].isChar())
                            ? args[1].toString()
                            : keel::String::from("r");
    bool be = false;
    if (args.size() >= 3 && args[2].isText()) {
        be = parseEndian(args[2].toString().as_ref(), "fopen");
    }
    keel::i32 fid = fs.openFile(path.as_ref(), mode.as_ref());
    if (fid >= 0 && be) {
        if (auto *f = fs.findFile(fid))
            f->mode.append(";be");
    }
    if (!outs.empty())
        outs[0] = Value::scalar(keel::as<keel::f64>(fid), mr);
    // [fid, errmsg] = fopen(...) — errmsg is '' on success.
    if (outs.size() > 1)
        outs[1] = Value::fromString(fid < 0 ? fs.lastFopenError().as_ref() : keel::StringRef(""), mr);
}

void fclose(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (args.empty())
        throw Error("fclose: requires a file identifier or 'all'");

    if (args[0].isChar() && args[0].toString() == "all") {
        fs.closeAllFiles();
        if (!outs.empty())
            outs[0] = Value::scalar(0.0, mr);
        return;
    }

    if (!args[0].isScalar())
        throw Error("fclose: argument must be a numeric fid or 'all'");
    keel::i32 fid = keel::as<keel::i32>(args[0].toScalar());
    bool ok = fs.closeFile(fid);
    if (!outs.empty())
        outs[0] = Value::scalar(ok ? 0.0 : -1.0, mr);
}

void fgetl(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto *f = requireReadFid(fs, args, "fgetl");

    if (f->cursor >= f->buffer.size()) {
        f->lastError = keel::String::from("End of file reached.");
        if (!outs.empty())
            outs[0] = Value::scalar(-1.0, mr);
        return;
    }
    keel::usize start = f->cursor;
    keel::usize nl = f->buffer.find('\n', start);
    keel::usize end = (nl == keel::kInvalidIndex) ? f->buffer.size() : nl;
    // Strip trailing \r so CRLF files don't leak the carriage return —
    // the reference engine does the same.
    keel::usize trimEnd = end;
    if (trimEnd > start && f->buffer[trimEnd - 1] == '\r')
        --trimEnd;
    keel::StringRef line = f->buffer.substr(start, trimEnd - start);
    f->cursor = (nl == keel::kInvalidIndex) ? f->buffer.size() : nl + 1;
    if (!outs.empty())
        outs[0] = Value::fromString(line, mr);
}

void fgets(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto *f = requireReadFid(fs, args, "fgets");

    if (f->cursor >= f->buffer.size()) {
        f->lastError = keel::String::from("End of file reached.");
        if (!outs.empty())
            outs[0] = Value::scalar(-1.0, mr);
        return;
    }
    keel::usize start = f->cursor;
    keel::usize remaining = f->buffer.size() - start;
    keel::usize nchar = (args.size() >= 2 && args[1].isScalar())
                       ? keel::as<keel::usize>(args[1].toScalar())
                       : remaining;
    keel::usize nlPos = f->buffer.find('\n', start);
    keel::usize end;
    if (nlPos != keel::kInvalidIndex && nlPos < start + nchar)
        end = nlPos + 1; // include newline
    else
        end = keel::min(start + nchar, f->buffer.size());
    keel::StringRef line = f->buffer.substr(start, end - start);
    f->cursor = end;
    if (!outs.empty())
        outs[0] = Value::fromString(line, mr);
}

void feof(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (args.empty() || !args[0].isScalar())
        throw Error("feof: file identifier required");
    keel::i32 fid = keel::as<keel::i32>(args[0].toScalar());
    auto *f = fs.findFile(fid);
    if (!f)
        throw Error("feof: invalid file identifier");
    if (!outs.empty())
        outs[0] = Value::logicalScalar(f->cursor >= f->buffer.size(), mr);
}

void ferror(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (args.empty() || !args[0].isScalar())
        throw Error("ferror: file identifier required");
    keel::i32 fid = keel::as<keel::i32>(args[0].toScalar());
    auto *f = fs.findFile(fid);
    if (!f)
        throw Error("ferror: invalid file identifier");

    bool clear = args.size() >= 2 && args[1].isChar() && args[1].toString() == "clear";
    keel::String msg = f->lastError.clone(mr);
    if (clear)
        f->lastError.clear();

    if (!outs.empty())
        outs[0] = Value::fromString(msg.as_ref(), mr);
    if (outs.size() > 1)
        outs[1] = Value::scalar(msg.empty() ? 0.0 : -1.0, mr);
}

void ftell(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (args.empty() || !args[0].isScalar())
        throw Error("ftell: file identifier required");
    keel::i32 fid = keel::as<keel::i32>(args[0].toScalar());
    auto *f = fs.findFile(fid);
    if (!f) {
        if (!outs.empty())
            outs[0] = Value::scalar(-1.0, mr);
        return;
    }
    // Write-mode: report end-of-buffer (where next append lands).
    keel::usize pos = f->forWrite ? f->buffer.size() : f->cursor;
    if (!outs.empty())
        outs[0] = Value::scalar(keel::as<keel::f64>(pos), mr);
}

void fseek(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto fail = [&]() {
        if (!outs.empty())
            outs[0] = Value::scalar(-1.0, mr);
    };

    if (args.size() < 2 || !args[0].isScalar() || !args[1].isScalar())
        return fail();

    keel::i32 fid = keel::as<keel::i32>(args[0].toScalar());
    auto *f = fs.findFile(fid);
    if (!f || !f->forRead)
        return fail();

    keel::i64 offset = keel::as<keel::i64>(args[1].toScalar());

    // Origin: defaults to 'bof' when omitted. Accepts either a string
    // ('bof'/'cof'/'eof') or the int codes -1/0/1 used by some
    // reference-engine-equivalent APIs.
    enum { BOF, COF, EOFO } origin = BOF;
    if (args.size() >= 3) {
        if (args[2].isChar()) {
            keel::String o = args[2].toString();
            if (o == "bof") origin = BOF;
            else if (o == "cof") origin = COF;
            else if (o == "eof") origin = EOFO;
            else return fail();
        } else if (args[2].isScalar()) {
            keel::i32 o = keel::as<keel::i32>(args[2].toScalar());
            if (o == -1) origin = BOF;
            else if (o == 0) origin = COF;
            else if (o == 1) origin = EOFO;
            else return fail();
        } else {
            return fail();
        }
    }

    keel::i64 base = 0;
    if (origin == BOF) base = 0;
    else if (origin == COF) base = keel::as<keel::i64>(f->cursor);
    else base = keel::as<keel::i64>(f->buffer.size());

    keel::i64 target = base + offset;
    if (target < 0 || keel::as<keel::usize>(target) > f->buffer.size())
        return fail();

    f->cursor = keel::as<keel::usize>(target);
    if (!outs.empty())
        outs[0] = Value::scalar(0.0, mr);
}

void frewind(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value>, keel::Allocator *mr)
{
    (void)mr;
    if (args.empty() || !args[0].isScalar())
        throw Error("frewind: file identifier required");
    keel::i32 fid = keel::as<keel::i32>(args[0].toScalar());
    auto *f = fs.findFile(fid);
    if (!f || !f->forRead)
        throw Error("frewind: invalid file identifier");
    f->cursor = 0;
}

// ── Binary I/O ──────────────────────────────────────────────────────────

void fread(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (args.empty() || !args[0].isScalar())
        throw Error("fread: file identifier required");
    keel::i32 fid = keel::as<keel::i32>(args[0].toScalar());
    auto *f = fs.findFile(fid);
    if (!f || !f->forRead)
        throw Error("fread: invalid file identifier");

    numkit::ops::SizeSpec sz{numkit::ops::SizeSpec::Kind::Flat, keel::Limits<keel::usize>::kMax, 0, 0};
    if (args.size() >= 2)
        sz = numkit::ops::parseReadSize(args[1], "fread");

    keel::String precStr = keel::String::from("uint8");
    if (args.size() >= 3) {
        if (!args[2].isChar())
            throw Error("fread: precision must be a char array");
        precStr = args[2].toString();
    }
    auto precOpt = parsePrecision(precStr.as_ref());
    if (!precOpt)
        throw Error(keel::format("fread: unsupported precision '{}'", precStr));
    keel::i32 kind = precOpt->first;
    keel::usize bsize = precOpt->second;
    const ValueType srcType = precOpt->srcType;
    const ValueType outType = precOpt->outType;
    const keel::usize blockCount = keel::max<keel::usize>(1, precOpt->blockCount);

    keel::usize skip = 0;
    bool be = (f->mode.find(";be") != keel::kInvalidIndex);
    if (args.size() >= 4) {
        if (args[3].isText()) {
            be = parseEndian(args[3].toString().as_ref(), "fread");
        } else if (args[3].isScalar() || args[3].isEmpty()) {
            if (args[3].isScalar())
                skip = keel::as<keel::usize>(keel::max(0.0, args[3].toScalar()));
        } else {
            throw Error("fread: machine format must be a char array");
        }
    }
    if (args.size() >= 5) {
        if (!args[4].isText())
            throw Error("fread: machine format must be a char array");
        be = parseEndian(args[4].toString().as_ref(), "fread");
    }

    const keel::usize available = f->buffer.size() - f->cursor;
    const keel::usize blockDataBytes = blockCount * bsize;
    const keel::usize blockStride = blockDataBytes + skip;
    keel::usize maxElems = 0;
    if (available >= bsize) {
        if (skip == 0) {
            maxElems = available / bsize;
        } else {
            const keel::usize fullBlocks = available / blockStride;
            const keel::usize remBytes = available % blockStride;
            const keel::usize tailElems = keel::min(blockCount, remBytes / bsize);
            maxElems = fullBlocks * blockCount + tailElems;
        }
    }
    const keel::usize n = keel::min(sz.limit, maxElems);
    if (sz.limit != keel::Limits<keel::usize>::kMax && n < sz.limit)
        f->lastError = keel::String::from("End of file reached.");

    keel::usize outRows = 0;
    keel::usize outCols = 0;
    if (!sz.matrix()) {
        outRows = (n == 0) ? 0 : n;
        outCols = (n == 0) ? 0 : 1;
    } else {
        outRows = sz.rows;
        outCols = (sz.cols == keel::Limits<keel::usize>::kMax)
                      ? (sz.rows == 0 ? 0 : (n + sz.rows - 1) / sz.rows)
                      : sz.cols;
    }
    const keel::usize totalSlots = outRows * outCols;
    Value out = (n == totalSlots)
                    ? Value::matrixUninit(outRows, outCols, outType, mr)
                    : Value::matrix(outRows, outCols, outType, mr);

    if (n > 0) {
        const char *bufBase = f->buffer.data() + f->cursor;
        // Fast bulk copy when disk layout and target Value layout are identical.
        if (skip == 0 && (!be || bsize == 1) && outType == srcType) {
            keel::mem_copy(out.rawDataMut(), bufBase, n * bsize);
        } else {
            auto byteOffsetOf = [&](keel::usize i) noexcept -> keel::usize {
                if (skip == 0) return i * bsize;
                const keel::usize blk = i / blockCount;
                const keel::usize rem = i % blockCount;
                return blk * blockStride + rem * bsize;
            };
            auto readRawSample = [&](keel::usize i, keel::u64 &uOut, keel::i64 &sOut, keel::f64 &fOut) noexcept {
                char tmp[8];
                keel::mem_copy(tmp, bufBase + byteOffsetOf(i), bsize);
                if (be && bsize > 1) byteSwap(tmp, bsize);
                if (kind == 0) {
                    switch (bsize) {
                    case 1: { keel::u8  x; keel::mem_copy(&x, tmp, 1); uOut = x; fOut = keel::as<keel::f64>(x); break; }
                    case 2: { keel::u16 x; keel::mem_copy(&x, tmp, 2); uOut = x; fOut = keel::as<keel::f64>(x); break; }
                    case 4: { keel::u32 x; keel::mem_copy(&x, tmp, 4); uOut = x; fOut = keel::as<keel::f64>(x); break; }
                    case 8: { keel::u64 x; keel::mem_copy(&x, tmp, 8); uOut = x; fOut = keel::as<keel::f64>(x); break; }
                    }
                    sOut = keel::as<keel::i64>(uOut);
                } else if (kind == 1) {
                    switch (bsize) {
                    case 1: { keel::i8  x; keel::mem_copy(&x, tmp, 1); sOut = x; fOut = keel::as<keel::f64>(x); break; }
                    case 2: { keel::i16 x; keel::mem_copy(&x, tmp, 2); sOut = x; fOut = keel::as<keel::f64>(x); break; }
                    case 4: { keel::i32 x; keel::mem_copy(&x, tmp, 4); sOut = x; fOut = keel::as<keel::f64>(x); break; }
                    case 8: { keel::i64 x; keel::mem_copy(&x, tmp, 8); sOut = x; fOut = keel::as<keel::f64>(x); break; }
                    }
                    uOut = keel::as<keel::u64>(sOut);
                } else {
                    if (bsize == 4) { keel::f32 x; keel::mem_copy(&x, tmp, 4); fOut = x; }
                    else            {                     keel::mem_copy(&fOut, tmp, 8); }
                    sOut = keel::round_sat<keel::i64>(fOut);
                    uOut = keel::round_sat<keel::u64>(fOut);
                }
            };

            switch (outType) {
            case ValueType::DOUBLE: {
                keel::f64 *dst = out.doubleDataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = d;
                }
                break;
            }
            case ValueType::SINGLE: {
                keel::f32 *dst = out.singleDataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = keel::as<keel::f32>(d);
                }
                break;
            }
            case ValueType::CHAR: {
                char *dst = out.charDataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = keel::as<char>(keel::round_sat<keel::u8>(d));
                }
                break;
            }
            case ValueType::UINT8: {
                keel::u8 *dst = out.uint8DataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = keel::round_sat<keel::u8>(d);
                }
                break;
            }
            case ValueType::INT8: {
                keel::i8 *dst = out.int8DataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = keel::round_sat<keel::i8>(d);
                }
                break;
            }
            case ValueType::UINT16: {
                keel::u16 *dst = out.uint16DataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = keel::round_sat<keel::u16>(d);
                }
                break;
            }
            case ValueType::INT16: {
                keel::i16 *dst = out.int16DataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = keel::round_sat<keel::i16>(d);
                }
                break;
            }
            case ValueType::UINT32: {
                keel::u32 *dst = out.uint32DataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = keel::round_sat<keel::u32>(d);
                }
                break;
            }
            case ValueType::INT32: {
                keel::i32 *dst = out.int32DataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = keel::round_sat<keel::i32>(d);
                }
                break;
            }
            case ValueType::UINT64: {
                keel::u64 *dst = out.uint64DataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = (kind == 0) ? u : ((kind == 1) ? (s < 0 ? keel::u64{0} : keel::as<keel::u64>(s))
                                                            : keel::round_sat<keel::u64>(d));
                }
                break;
            }
            case ValueType::INT64: {
                keel::i64 *dst = out.int64DataMut();
                for (keel::usize i = 0; i < n; ++i) {
                    keel::u64 u = 0; keel::i64 s = 0; keel::f64 d = 0.0;
                    readRawSample(i, u, s, d);
                    dst[i] = (kind == 1) ? s : ((kind == 0) ? (u > keel::as<keel::u64>(keel::Limits<keel::i64>::kMax)
                                                                   ? keel::Limits<keel::i64>::kMax
                                                                   : keel::as<keel::i64>(u))
                                                            : keel::round_sat<keel::i64>(d));
                }
                break;
            }
            default:
                break;
            }
        }

        const keel::usize lastOff = (skip == 0)
                                        ? ((n - 1) * bsize)
                                        : (((n - 1) / blockCount) * blockStride + ((n - 1) % blockCount) * bsize);
        f->cursor = keel::min(f->buffer.size(), f->cursor + lastOff + bsize);
    }
    if (!outs.empty())
        outs[0] = keel::move(out);
    if (outs.size() > 1)
        outs[1] = Value::scalar(keel::as<keel::f64>(n), mr);
}

void fwrite(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (args.size() < 2 || !args[0].isScalar())
        throw Error("fwrite: requires (fid, array [, precision [, machineformat]])");
    keel::i32 fid = keel::as<keel::i32>(args[0].toScalar());
    auto *f = fs.findFile(fid);
    if (!f || !f->forWrite)
        throw Error("fwrite: invalid file identifier");

    keel::String precStr = keel::String::from("uint8");
    if (args.size() >= 3) {
        if (!args[2].isChar())
            throw Error("fwrite: precision must be a char array");
        precStr = args[2].toString();
    }
    auto precOpt = parsePrecision(precStr.as_ref());
    if (!precOpt)
        throw Error(keel::format("fwrite: unsupported precision '{}'", precStr));
    keel::i32 kind = precOpt->first;
    keel::usize bsize = precOpt->second;

    bool be = (f->mode.find(";be") != keel::kInvalidIndex);
    if (args.size() >= 4) {
        if (!args[3].isText())
            throw Error("fwrite: machine format must be a char array");
        be = parseEndian(args[3].toString().as_ref(), "fwrite");
    }

    const Value &A = args[1];
    if (A.isObject() || A.isStruct() || A.isCell() || A.isFuncHandle())
        throw Error("fwrite: cannot write value of unsupported class",
                    0, 0, "fwrite", "", "numkit:fwrite:unsupportedClass");
    keel::usize numel = A.numel();

    // Accept any numeric element type — `Value::viewDouble` handles
    // DOUBLE/SINGLE/LOGICAL/CHAR/INT*/UINT* uniformly. The on-disk
    // precision is governed by `precStr`, not by the input dtype, so
    // reference-engine-style `fwrite(fid, uint8([...]), 'uint8')` works.
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> vals = A.viewDouble(scratch);
    keel::Array<char> bytes(numel * bsize, '\0', scratch.allocator());
    char *dst = bytes.data();
    for (keel::usize i = 0; i < numel; ++i) {
        keel::f64 v = vals[i];
        if (kind == 0) {
            switch (bsize) {
            case 1: { keel::u8  x = keel::as<keel::u8>(v); keel::mem_copy(dst, &x, 1); break; }
            case 2: { keel::u16 x = keel::as<keel::u16>(v); keel::mem_copy(dst, &x, 2); break; }
            case 4: { keel::u32 x = keel::as<keel::u32>(v); keel::mem_copy(dst, &x, 4); break; }
            case 8: { keel::u64 x = keel::as<keel::u64>(v); keel::mem_copy(dst, &x, 8); break; }
            }
        } else if (kind == 1) {
            switch (bsize) {
            case 1: { keel::i8  x = keel::as<keel::i8>(v); keel::mem_copy(dst, &x, 1); break; }
            case 2: { keel::i16 x = keel::as<keel::i16>(v); keel::mem_copy(dst, &x, 2); break; }
            case 4: { keel::i32 x = keel::as<keel::i32>(v); keel::mem_copy(dst, &x, 4); break; }
            case 8: { keel::i64 x = keel::as<keel::i64>(v); keel::mem_copy(dst, &x, 8); break; }
            }
        } else {
            if (bsize == 4) { keel::f32 x = keel::as<keel::f32>(v); keel::mem_copy(dst, &x, 4); }
            else            {                                  keel::mem_copy(dst, &v, 8); }
        }
        if (be && bsize > 1)
            byteSwap(dst, bsize);
        dst += bsize;
    }

    // Same cursor-based write contract as fprintf — appendOnly snaps to
    // the end regardless of any prior seek.
    keel::usize writePos = f->appendOnly ? f->buffer.size() : f->cursor;
    if (writePos + bytes.size() > f->buffer.size())
        f->buffer.resize(writePos + bytes.size());
    if (!bytes.empty())
        keel::mem_copy(f->buffer.data() + writePos, bytes.data(), bytes.size());
    f->cursor = writePos + bytes.size();
    if (!outs.empty())
        outs[0] = Value::scalar(keel::as<keel::f64>(numel), mr);
}


} // namespace numkit::io
