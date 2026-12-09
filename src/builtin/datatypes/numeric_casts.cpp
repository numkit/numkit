#include <keel/arena.h>
#include <keel/array.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/vmath.h>
#include <numkit/builtin/datatypes.hpp>
#include <numkit/builtin/elfun.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

#include <numkit/sys/coercions.hpp>
#include <keel/algo.h>
#include <keel/atomic.h>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::builtin {

// ════════════════════════════════════════════════════════════════════════
// Implementation helpers
// ════════════════════════════════════════════════════════════════════════

namespace {

template <typename T>
Value numericConstructor(ValueType targetType, const Value &x, keel::Allocator *mr)
{
    if (x.isUnset()) {
        auto r = Value::matrix(1, 1, targetType, mr);
        *static_cast<T *>(r.rawDataMut()) = static_cast<T>(0);
        return r;
    }
    argcheck::require(x, mtypeName(targetType), "x", 1, argcheck::kNumericLogicalChar);
    if (x.isComplex()) {
        if (targetType == ValueType::SINGLE) {
            if (x.isSingleComplex())
                return x;
            const keel::usize n = x.numel();
            Value r = (n == 0) ? createLike(x, ValueType::COMPLEX, mr)
                               : createLikeUninit(x, ValueType::COMPLEX, mr);
            r.setSingleComplex(true);
            const keel::c64 *src = x.complexData();
            keel::c64 *dstC = r.complexDataMut();
            for (keel::usize i = 0; i < n; ++i) {
                dstC[i] = keel::c64(keel::as<keel::f64>(keel::as<keel::f32>(src[i].real())),
                                    keel::as<keel::f64>(keel::as<keel::f32>(src[i].imag())));
            }
            return r;
        }
        if (targetType == ValueType::DOUBLE) {
            if (!x.isSingleComplex())
                return x;
            const keel::usize n = x.numel();
            Value r = (n == 0) ? createLike(x, ValueType::COMPLEX, mr)
                               : createLikeUninit(x, ValueType::COMPLEX, mr);
            r.setSingleComplex(false);
            if (n > 0)
                keel::mem_copy(r.complexDataMut(), x.complexData(), n * sizeof(keel::c64));
            return r;
        }
    }
    if (x.type() == targetType)
        return x;
    const keel::usize n = x.numel();
    if (n == 0u)
        return createLike(x, targetType, mr);
    if constexpr (keel::IsIntegral<T>) {
        return Value::convertSaturateRound(x, targetType, mr);
    } else if constexpr (keel::IsSame<T, keel::f64>) {
        return sys::toDoubleArray(x, mr);
    } else {
        Value r = createLikeUninit(x, ValueType::SINGLE, mr);
        keel::f32 *dst = r.singleDataMut();
        switch (x.type()) {
        case ValueType::DOUBLE:  keel::vmath::convert<keel::f64, keel::f32>(x.doubleData(),  dst, n); return r;
        case ValueType::INT8:    keel::vmath::convert<keel::i8,  keel::f32>(x.int8Data(),    dst, n); return r;
        case ValueType::INT16:   keel::vmath::convert<keel::i16, keel::f32>(x.int16Data(),   dst, n); return r;
        case ValueType::INT32:   keel::vmath::convert<keel::i32, keel::f32>(x.int32Data(),   dst, n); return r;
        case ValueType::INT64:   keel::vmath::convert<keel::i64, keel::f32>(x.int64Data(),   dst, n); return r;
        case ValueType::UINT8:   keel::vmath::convert<keel::u8,  keel::f32>(x.uint8Data(),   dst, n); return r;
        case ValueType::UINT16:  keel::vmath::convert<keel::u16, keel::f32>(x.uint16Data(),  dst, n); return r;
        case ValueType::UINT32:  keel::vmath::convert<keel::u32, keel::f32>(x.uint32Data(),  dst, n); return r;
        case ValueType::UINT64:  keel::vmath::convert<keel::u64, keel::f32>(x.uint64Data(),  dst, n); return r;
        case ValueType::LOGICAL: keel::vmath::logical_to_float<keel::f32>(x.logicalData(),    dst, n); return r;
        default: {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
            keel::vmath::convert<keel::f64, keel::f32>(xv.data(), dst, n);
            return r;
        }
        }
    }
}

template <typename T>
Value swapBytesArray(const Value &x, keel::Allocator *mr)
{
    return Value::transformSameType<T>(x, mr,
        [](const T *src, T *dst, keel::usize n) {
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = keel::byteswap(src[i]);
        });
}

struct TypeInfo { ValueType vt; keel::usize elemSize; };

TypeInfo typeInfoFor(keel::StringRef classname) noexcept
{
    if (classname == "double")  return { ValueType::DOUBLE,  sizeof(keel::f64) };
    if (classname == "single")  return { ValueType::SINGLE,  sizeof(keel::f32) };
    if (classname == "int8")    return { ValueType::INT8,    sizeof(keel::i8)  };
    if (classname == "int16")   return { ValueType::INT16,   sizeof(keel::i16) };
    if (classname == "int32")   return { ValueType::INT32,   sizeof(keel::i32) };
    if (classname == "int64")   return { ValueType::INT64,   sizeof(keel::i64) };
    if (classname == "uint8")   return { ValueType::UINT8,   sizeof(keel::u8)  };
    if (classname == "uint16")  return { ValueType::UINT16,  sizeof(keel::u16) };
    if (classname == "uint32")  return { ValueType::UINT32,  sizeof(keel::u32) };
    if (classname == "uint64")  return { ValueType::UINT64,  sizeof(keel::u64) };
    if (classname == "logical") return { ValueType::LOGICAL, sizeof(keel::u8)  };
    if (classname == "char")    return { ValueType::CHAR,    sizeof(char)      };
    return { ValueType::DOUBLE, 0u };
}


inline keel::String readTypeName(const Value &t, const char *def)
{
    if (t.isEmpty()) return keel::String::from(def);
    if (!t.isText())
        throw numkit::Error("numeric-limit: type argument must be a string");
    keel::String s = t.toString();
    s.to_ascii_lower_in_place();
    return s;
}

template <typename T>
inline Value typedScalar(ValueType vt, T v, keel::Allocator *mr)
{
    auto r = Value::matrix(1, 1, vt, mr);
    *static_cast<T *>(r.rawDataMut()) = v;
    return r;
}

} // namespace

// Public API — numeric constructors
// ════════════════════════════════════════════════════════════════════════

Value toDouble(const Value &x, keel::Allocator *mr)
{
    return numericConstructor<keel::f64>(ValueType::DOUBLE, x, mr);
}

Value single(const Value &x, keel::Allocator *mr)
{
    return numericConstructor<keel::f32>(ValueType::SINGLE, x, mr);
}

Value int8(const Value &x, keel::Allocator *mr)   { return numericConstructor<keel::i8>(ValueType::INT8, x, mr); }
Value int16(const Value &x, keel::Allocator *mr)  { return numericConstructor<keel::i16>(ValueType::INT16, x, mr); }
Value int32(const Value &x, keel::Allocator *mr)  { return numericConstructor<keel::i32>(ValueType::INT32, x, mr); }
Value int64(const Value &x, keel::Allocator *mr)  { return numericConstructor<keel::i64>(ValueType::INT64, x, mr); }
Value uint8(const Value &x, keel::Allocator *mr)  { return numericConstructor<keel::u8>(ValueType::UINT8, x, mr); }
Value uint16(const Value &x, keel::Allocator *mr) { return numericConstructor<keel::u16>(ValueType::UINT16, x, mr); }
Value uint32(const Value &x, keel::Allocator *mr) { return numericConstructor<keel::u32>(ValueType::UINT32, x, mr); }
Value uint64(const Value &x, keel::Allocator *mr) { return numericConstructor<keel::u64>(ValueType::UINT64, x, mr); }

Value logical(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isLogical())
        return x;
    if (x.isScalar())
        return Value::logicalScalar(x.toScalar() != 0, p);
    const keel::usize n = x.numel();
    if (n == 0u)
        return createLike(x, ValueType::LOGICAL, p);
    Value r = createLikeUninit(x, ValueType::LOGICAL, p);
    if (x.type() == ValueType::DOUBLE) {
        keel::vmath::nonzero_to_u8<keel::f64>(x.doubleData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::SINGLE) {
        keel::vmath::nonzero_to_u8<keel::f32>(x.singleData(), r.logicalDataMut(), n);
    } else if (x.isComplex()) {
        const keel::c64 *cd = x.complexData();
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0u; i < n; ++i) {
            if (cd[i].imag() != 0.0)
                throw Error("Complex values cannot be converted to logicals",
                            0, 0, "logical", "", "numkit:logical:complex");
            dst[i] = cd[i].real() != 0.0 ? 1u : 0u;
        }
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(p);
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0u; i < n; ++i)
            dst[i] = xv[i] != 0.0 ? 1u : 0u;
    }
    return r;
}


// ── Pack 36: cast + swapbytes ────────────────────────────────────────
Value cast(const Value &x, keel::StringRef classname, keel::Allocator *mr)
{
    if (classname == "double")  return toDouble(x, mr);
    if (classname == "single")  return single(x, mr);
    if (classname == "int8")    return int8(x, mr);
    if (classname == "int16")   return int16(x, mr);
    if (classname == "int32")   return int32(x, mr);
    if (classname == "int64")   return int64(x, mr);
    if (classname == "uint8")   return uint8(x, mr);
    if (classname == "uint16")  return uint16(x, mr);
    if (classname == "uint32")  return uint32(x, mr);
    if (classname == "uint64")  return uint64(x, mr);
    if (classname == "logical") return logical(x, mr);
    if (classname == "char")    return toChar(x, mr);
    if (classname == "string")  return toString(x, mr);
    throw Error(keel::format("cast: unsupported class '{}'", classname),
                 0, 0, "cast", "", "numkit:cast:badClass");
}

Value cast(const Value &v, const Value &targetOrLike, const Value &proto, keel::Allocator *mr)
{
    if (!targetOrLike.isText())
        throw Error("cast: second arg must be a class name or 'like'",
                    0, 0, "cast", "", "numkit:cast:badClass");
    const keel::String target = targetOrLike.toString();
    if (target == "like") {
        if (proto.isUnset())
            argcheck::checkNargin(2u, 3u, "cast");
        const keel::StringRef cname = proto.isSingleComplex()
                                          ? keel::StringRef("single")
                                          : keel::StringRef(mtypeName(proto.type()));
        Value r = cast(v, cname, mr);
        if (proto.isComplex() && !r.isComplex())
            r = complex(r, mr);
        return r;
    }
    if (!proto.isUnset())
        argcheck::checkNargin(3u, 2u, 2u, "cast");
    return cast(v, target, mr);
}


// Map a reference engine classname string → (ValueType, element-size-in-bytes).

Value typecast(const Value &x, keel::StringRef classname, keel::Allocator *mr)
{
    TypeInfo info = typeInfoFor(classname);
    if (info.elemSize == 0)
        throw Error(keel::format("typecast: unsupported class '{}'", classname),
                     0, 0, "typecast", "", "numkit:typecast:badClass");

    const keel::usize srcElemSize = numkit::elementSize(x.type());
    if (srcElemSize == 0)
        throw Error("typecast: input type does not have a contiguous byte buffer",
                     0, 0, "typecast", "", "numkit:typecast:badInputType");

    const keel::usize totalBytes = x.numel() * srcElemSize;
    if (totalBytes % info.elemSize != 0)
        throw Error("typecast: input byte count must be a multiple of the "
                    "destination element size",
                     0, 0, "typecast", "", "numkit:typecast:badSize");
    const keel::usize newCount = totalBytes / info.elemSize;

    // Preserve vector orientation: column vectors stay Nx1, 0x0 stays 0x0,
    // scalars and row vectors return 1xN.
    const Dims &xd = x.dims();
    keel::usize outRows = 1;
    keel::usize outCols = newCount;
    if (xd.ndims() == 2 && xd.rows() == 0 && xd.cols() == 0) {
        outRows = 0;
        outCols = 0;
    } else if (xd.ndims() == 2 && xd.cols() == 1 && xd.rows() != 1) {
        outRows = newCount;
        outCols = 1;
    }
    Value out = Value::matrix(outRows, outCols, info.vt, mr);
    if (totalBytes > 0)
        keel::mem_copy(out.rawDataMut(), x.rawData(), totalBytes);
    return out;
}

Value typecast(const Value &x, const Value &datatype, keel::Allocator *mr)
{
    if (!datatype.isText())
        throw Error("typecast: classname must be a char or string",
                    0, 0, "typecast", "", "numkit:typecast:badClass");
    return typecast(x, datatype.toString(), mr);
}

Value swapbytes(const Value &x, keel::Allocator *mr)
{
    switch (x.type()) {
    case ValueType::INT8:    return int8(x, mr);     // copy through (1 byte = identity)
    case ValueType::UINT8:   return uint8(x, mr);
    case ValueType::LOGICAL: return logical(x, mr);
    case ValueType::INT16:   return swapBytesArray<keel::i16>(x, mr);
    case ValueType::UINT16:  return swapBytesArray<keel::u16>(x, mr);
    case ValueType::INT32:   return swapBytesArray<keel::i32>(x, mr);
    case ValueType::UINT32:  return swapBytesArray<keel::u32>(x, mr);
    case ValueType::INT64:   return swapBytesArray<keel::i64>(x, mr);
    case ValueType::UINT64:  return swapBytesArray<keel::u64>(x, mr);
    case ValueType::SINGLE:  return swapBytesArray<keel::f32>(x, mr);
    case ValueType::DOUBLE:  return swapBytesArray<keel::f64>(x, mr);
    default:
        throw Error("swapbytes: input must be a numeric or logical array",
                     0, 0, "swapbytes", "", "numkit:swapbytes:badType");
    }
}

// ════════════════════════════════════════════════════════════════════════
// Adapters
// ════════════════════════════════════════════════════════════════════════



// ── Numeric limits ───────────────────────────────────────────────────


Value flintmax(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "double");
    if (name == "single")
        return typedScalar<keel::f32>(ValueType::SINGLE, keel::as<keel::f32>(1u << 24), mr);
    if (name == "double")
        return Value::scalar(9007199254740992.0, mr);  // 2^53 exactly
    throw numkit::Error("flintmax: type must be 'double' or 'single'");
}

Value intmax(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "int32");
    if (name == "int8")   return typedScalar<keel::i8>(ValueType::INT8, keel::Limits<keel::i8>::kMax, mr);
    if (name == "int16")  return typedScalar<keel::i16>(ValueType::INT16, keel::Limits<keel::i16>::kMax, mr);
    if (name == "int32")  return typedScalar<keel::i32>(ValueType::INT32, keel::Limits<keel::i32>::kMax, mr);
    if (name == "int64")  return typedScalar<keel::i64>(ValueType::INT64, keel::Limits<keel::i64>::kMax, mr);
    if (name == "uint8")  return typedScalar<keel::u8>(ValueType::UINT8, keel::Limits<keel::u8>::kMax, mr);
    if (name == "uint16") return typedScalar<keel::u16>(ValueType::UINT16, keel::Limits<keel::u16>::kMax, mr);
    if (name == "uint32") return typedScalar<keel::u32>(ValueType::UINT32, keel::Limits<keel::u32>::kMax, mr);
    if (name == "uint64") return typedScalar<keel::u64>(ValueType::UINT64, keel::Limits<keel::u64>::kMax, mr);
    throw numkit::Error("intmax: unsupported integer class");
}

Value intmin(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "int32");
    if (name == "int8")   return typedScalar<keel::i8>(ValueType::INT8, keel::Limits<keel::i8>::kMin, mr);
    if (name == "int16")  return typedScalar<keel::i16>(ValueType::INT16, keel::Limits<keel::i16>::kMin, mr);
    if (name == "int32")  return typedScalar<keel::i32>(ValueType::INT32, keel::Limits<keel::i32>::kMin, mr);
    if (name == "int64")  return typedScalar<keel::i64>(ValueType::INT64, keel::Limits<keel::i64>::kMin, mr);
    if (name == "uint8")  return typedScalar<keel::u8>(ValueType::UINT8, keel::as<keel::u8>(0), mr);
    if (name == "uint16") return typedScalar<keel::u16>(ValueType::UINT16, keel::as<keel::u16>(0), mr);
    if (name == "uint32") return typedScalar<keel::u32>(ValueType::UINT32, keel::as<keel::u32>(0), mr);
    if (name == "uint64") return typedScalar<keel::u64>(ValueType::UINT64, keel::as<keel::u64>(0), mr);
    throw numkit::Error("intmin: unsupported integer class");
}

Value eps(keel::Allocator *mr)
{
    return Value::scalar(keel::Limits<keel::f64>::kEpsilon, mr);
}

Value eps(keel::StringRef className, keel::Allocator *mr)
{
    if (className == "double")
        return Value::scalar(keel::Limits<keel::f64>::kEpsilon, mr);
    if (className == "single")
        return typedScalar<keel::f32>(ValueType::SINGLE, keel::Limits<keel::f32>::kEpsilon, mr);
    throw Error("eps: class name must be 'double' or 'single'",
                0, 0, "eps", "", "numkit:eps:invalidClassName");
}

Value eps(const Value &x, keel::Allocator *mr)
{
    if (x.isText())
        return eps(keel::StringRef(x.toString()), mr);
    if (x.isComplex()) {
        if (x.isEmpty())
            return createLike(x, x.isSingleComplex() ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        const keel::usize n = x.numel();
        if (x.isSingleComplex()) {
            if (n == 1) {
                const auto c = x.toComplex();
                return typedScalar<keel::f32>(ValueType::SINGLE,
                    keel::ulp(keel::hypot(keel::as<keel::f32>(c.real()), keel::as<keel::f32>(c.imag()))), mr);
            }
            Value r = createLikeUninit(x, ValueType::SINGLE, mr);
            const keel::c64 *src = x.complexData();
            keel::f32 *dst = r.singleDataMut();
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = keel::ulp(keel::hypot(keel::as<keel::f32>(src[i].real()),
                                               keel::as<keel::f32>(src[i].imag())));
            return r;
        }
        if (x.isScalar())
            return Value::scalar(keel::ulp(keel::abs(x.toComplex())), mr);
        Value r = createLikeUninit(x, ValueType::DOUBLE, mr);
        const keel::c64 *src = x.complexData();
        keel::f64 *dst = r.doubleDataMut();
        for (keel::usize i = 0; i < n; ++i)
            dst[i] = keel::ulp(keel::abs(src[i]));
        return r;
    }
    if (x.type() == ValueType::DOUBLE) {
        if (x.isEmpty()) return createLike(x, ValueType::DOUBLE, mr);
        if (x.isScalar()) return Value::scalar(keel::ulp(x.toScalar()), mr);
        return unaryTyped<keel::f64>(x, ValueType::DOUBLE, [](keel::f64 v) { return keel::ulp(v); }, mr);
    }
    if (x.type() == ValueType::SINGLE) {
        if (x.isEmpty()) return createLike(x, ValueType::SINGLE, mr);
        if (x.isScalar())
            return typedScalar<keel::f32>(ValueType::SINGLE, keel::ulp(x.singleData()[0]), mr);
        return unaryTyped<keel::f32>(x, ValueType::SINGLE, [](keel::f32 v) { return keel::ulp(v); }, mr);
    }
    throw Error("eps: input must be 'double' or 'single', or a floating-point array",
                0, 0, "eps", "", "numkit:eps:invalidClassName");
}

Value realmax(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "double");
    if (name == "single")
        return typedScalar<keel::f32>(ValueType::SINGLE, keel::Limits<keel::f32>::kMax, mr);
    if (name == "double")
        return Value::scalar(keel::Limits<keel::f64>::kMax, mr);
    throw numkit::Error("realmax: type must be 'double' or 'single'");
}

Value realmin(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "double");
    if (name == "single")
        return typedScalar<keel::f32>(ValueType::SINGLE, keel::Limits<keel::f32>::kMin, mr);
    if (name == "double")
        return Value::scalar(keel::Limits<keel::f64>::kMin, mr);
    throw numkit::Error("realmin: type must be 'double' or 'single'");
}

Value flintmax(keel::StringRef className, keel::Allocator *mr)
{
    return flintmax(Value::fromString(className, mr), mr);
}

Value intmax(keel::StringRef className, keel::Allocator *mr)
{
    return intmax(Value::fromString(className, mr), mr);
}

Value intmin(keel::StringRef className, keel::Allocator *mr)
{
    return intmin(Value::fromString(className, mr), mr);
}

Value realmax(keel::StringRef className, keel::Allocator *mr)
{
    return realmax(Value::fromString(className, mr), mr);
}

Value realmin(keel::StringRef className, keel::Allocator *mr)
{
    return realmin(Value::fromString(className, mr), mr);
}

} // namespace numkit::builtin
