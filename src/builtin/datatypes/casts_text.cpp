// modules/ops/src/builtin/datatypes/casts_text.cpp
//
// Value-level char(x) and string(x) conversions for cast() / datatypes.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/builtin/datatypes.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

Value toString(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    auto fmtNum = [](keel::f64 d) -> keel::String {
        if (keel::is_nan(d)) return keel::String::from("NaN");
        if (keel::is_inf(d)) return keel::String::from(d < 0 ? "-Inf" : "Inf");
        char buf[64];
        return keel::String::from(keel::format_f64_general_to(d, 6, buf));
    };
    if (x.isString())
        return x;
    if (x.isChar())
        return Value::stringScalar(x.asStringRef(), p);
    if (x.isNumeric()) {
        if (x.isScalar()) {
            return Value::stringScalar(fmtNum(x.toScalar()), p);
        }
        auto result = Value::stringArray(x.dims().rows(), x.dims().cols(), p);
        if (x.isComplex()) {
            keel::ArenaTemp scratch = keel::get_scratch(p);
            const keel::ArrayRef<keel::c64> cd = x.viewComplex(scratch);
            for (keel::usize i = 0; i < cd.size(); ++i) {
                if (cd[i].imag() != 0.0) {
                    throw Error("Cannot convert complex with nonzero imaginary part to string",
                                0, 0, "string", "", "numkit:string:complexImag");
                }
                result.stringElemSet(i, fmtNum(cd[i].real()));
            }
            return result;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        for (keel::usize i = 0; i < x.numel(); ++i) {
            result.stringElemSet(i, fmtNum(xv[i]));
        }
        return result;
    }
    if (x.isLogical())
        return Value::stringScalar(x.toBool() ? "true" : "false", p);
    if (x.isCell()) {
        // Cell-of-chars / cell-of-strings → string array of same shape.
        // See BUGS.md #4.
        const keel::usize n = x.numel();
        auto result = Value::stringArray(x.dims().rows(), x.dims().cols(), p);
        for (keel::usize i = 0; i < n; ++i) {
            const Value &el = x.cellAt(i);
            if (el.isText())
                result.stringElemSet(i, el.asStringRef());
            else if (el.isNumeric() && el.isScalar()) {
                char buf[64];
                result.stringElemSet(i, keel::format_f64_general_to(el.toScalar(), 6, buf));
            } else {
                throw Error(
                    "string: cell elements must be char, string, or numeric scalar",
                    0, 0, "string", "", "numkit:string:cellElementType");
            }
        }
        return result;
    }
    throw Error("Cannot convert input to string", 0, 0, "string", "",
                 "numkit:string:unsupportedType");
}

Value toChar(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isChar())
        return x;
    if (x.isCell()) {
        const keel::usize n = x.numel();
        if (n == 0)
            return Value::matrix(0, 0, ValueType::CHAR, p);
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::StringRef> rows(n, scratch.allocator());
        keel::usize maxCols = 0;
        for (keel::usize i = 0; i < n; ++i) {
            const Value &el = x.cellAt(i);
            if (!el.isText() && !el.isEmpty())
                throw Error("Cannot convert to char", 0, 0, "char", "", "numkit:char:unsupportedType");
            rows[i] = el.isEmpty() ? keel::StringRef{} : el.asStringRef();
            maxCols = keel::max(maxCols, rows[i].size());
        }
        if (n == 1)
            return Value::fromString(rows[0], p);
        Value out = Value::matrix(n, maxCols, ValueType::CHAR, p);
        char *dst = out.charDataMut();
        keel::mem_set(dst, ' ', n * maxCols);
        for (keel::usize r = 0; r < n; ++r)
            for (keel::usize c = 0; c < rows[r].size(); ++c)
                dst[c * n + r] = rows[r][c];
        return out;
    }
    if (x.isString()) {
        const keel::usize n = x.numel();
        if (n <= 1)
            return Value::fromString(x.asStringRef(), p);
        keel::usize maxCols = 0;
        for (keel::usize i = 0; i < n; ++i)
            maxCols = keel::max(maxCols, x.stringElemRef(i).size());
        Value out = Value::matrix(n, maxCols, ValueType::CHAR, p);
        char *dst = out.charDataMut();
        keel::mem_set(dst, ' ', n * maxCols);
        for (keel::usize r = 0; r < n; ++r) {
            const keel::StringRef s = x.stringElemRef(r);
            for (keel::usize c = 0; c < s.size(); ++c)
                dst[c * n + r] = s[c];
        }
        return out;
    }
    if (x.isComplex()) {
        throw Error("char: complex values cannot be converted to char",
                    0, 0, "char", "", "numkit:char:complexInput");
    }
    if (x.isNumeric()) {
        const Dims &d = x.dims();
        const keel::i32 nd = d.ndim();
        keel::usize dimBuf[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i)
            dimBuf[i] = d.dim(i);
        Value out = (nd <= 2)
                        ? Value::matrixUninit(d.rows(), d.cols(), ValueType::CHAR, p)
                        : Value::matrixNDUninit(dimBuf, nd, ValueType::CHAR, p);
        const keel::usize n = x.numel();
        if (n == 0)
            return out;
        char *dst = out.charDataMut();
        auto clampCodeUnit = [](keel::f64 v) noexcept -> char {
            if (!keel::is_finite(v) || v <= 0.0) return '\0';
            const keel::f64 t = keel::trunc(v);
            return keel::as<char>(t > 255.0 ? keel::u8{255} : keel::as<keel::u8>(t));
        };
        switch (x.type()) {
        case ValueType::UINT8:
            keel::mem_copy(dst, x.uint8Data(), n);
            break;
        case ValueType::DOUBLE: {
            const keel::f64 *src = x.doubleData();
            for (keel::usize i = 0; i < n; ++i) dst[i] = clampCodeUnit(src[i]);
            break;
        }
        case ValueType::SINGLE: {
            const keel::f32 *src = x.singleData();
            for (keel::usize i = 0; i < n; ++i) dst[i] = clampCodeUnit(keel::as<keel::f64>(src[i]));
            break;
        }
        case ValueType::INT8: {
            const keel::i8 *src = x.int8Data();
            for (keel::usize i = 0; i < n; ++i) dst[i] = (src[i] <= 0) ? '\0' : keel::as<char>(src[i]);
            break;
        }
        case ValueType::UINT16: {
            const keel::u16 *src = x.uint16Data();
            for (keel::usize i = 0; i < n; ++i) dst[i] = keel::as<char>(src[i] > 255u ? 255u : src[i]);
            break;
        }
        case ValueType::INT16: {
            const keel::i16 *src = x.int16Data();
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = (src[i] <= 0) ? '\0' : keel::as<char>(src[i] > 255 ? 255 : src[i]);
            break;
        }
        case ValueType::UINT32: {
            const keel::u32 *src = x.uint32Data();
            for (keel::usize i = 0; i < n; ++i) dst[i] = keel::as<char>(src[i] > 255u ? 255u : src[i]);
            break;
        }
        case ValueType::INT32: {
            const keel::i32 *src = x.int32Data();
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = (src[i] <= 0) ? '\0' : keel::as<char>(src[i] > 255 ? 255 : src[i]);
            break;
        }
        case ValueType::UINT64: {
            const keel::u64 *src = x.uint64Data();
            for (keel::usize i = 0; i < n; ++i) dst[i] = keel::as<char>(src[i] > 255u ? 255u : src[i]);
            break;
        }
        case ValueType::INT64: {
            const keel::i64 *src = x.int64Data();
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = (src[i] <= 0) ? '\0' : keel::as<char>(src[i] > 255 ? 255 : src[i]);
            break;
        }
        default: {
            keel::ArenaTemp scratch = keel::get_scratch(p);
            const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
            for (keel::usize i = 0; i < n; ++i) dst[i] = clampCodeUnit(xv[i]);
            break;
        }
        }
        return out;
    }
    throw Error("Cannot convert to char", 0, 0, "char", "", "numkit:char:unsupportedType");
}


} // namespace numkit::builtin
