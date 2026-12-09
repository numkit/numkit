#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <numkit/builtin/ops.hpp>

#include <numkit/sys/coercions.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::builtin {

namespace {

inline keel::i64 toInt64(keel::f64 x) noexcept
{
    if (!keel::is_finite(x)) return 0;
    return keel::as<keel::i64>(keel::trunc(x));
}

template <typename T>
inline keel::u64 absToU64(T x) noexcept
{
    if constexpr (keel::IsUnsigned<T>) {
        return keel::as<keel::u64>(x);
    } else {
        const keel::i64 v = keel::as<keel::i64>(x);
        return (v < 0) ? (0ULL - keel::as<keel::u64>(v)) : keel::as<keel::u64>(v);
    }
}

inline keel::i32 clampIndexI32(keel::f64 v) noexcept
{
    if (!keel::is_finite(v)) return 0;
    const keel::f64 t = keel::trunc(v);
    if (t >= 65.0) return 65;
    if (t <= -65.0) return -65;
    return keel::as<keel::i32>(t);
}

ValueType pickIntMathType(const Value &a, const Value &b, const char *fn)
{
    const ValueType t0 = a.type(), t1 = b.type();
    const bool int0 = isIntegerType(t0), int1 = isIntegerType(t1);
    if (!int0 && !int1) return ValueType::DOUBLE;
    if (int0 && int1) {
        if (t0 != t1)
            throw Error(keel::format("{}: integer inputs must be the same class", fn),
                        0, 0, fn, "", keel::format("numkit:{}:mixedInt", fn));
        return t0;
    }
    if (int0) {
        if (t1 != ValueType::DOUBLE || !b.isScalar())
            throw Error(keel::format("{}: integer + non-scalar-double mix", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badMix", fn));
        return t0;
    }
    if (t0 != ValueType::DOUBLE || !a.isScalar())
        throw Error(keel::format("{}: integer + non-scalar-double mix", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badMix", fn));
    return t1;
}

template <typename Fn>
auto dispatchIntType(ValueType vt, Fn &&fn)
{
    switch (vt) {
    case ValueType::INT8:   return fn(keel::i8{});
    case ValueType::INT16:  return fn(keel::i16{});
    case ValueType::INT32:  return fn(keel::i32{});
    case ValueType::INT64:  return fn(keel::i64{});
    case ValueType::UINT8:  return fn(keel::u8{});
    case ValueType::UINT16: return fn(keel::u16{});
    case ValueType::UINT32: return fn(keel::u32{});
    case ValueType::UINT64: return fn(keel::u64{});
    default: throw Error("internal: expected integer ValueType");
    }
}

template <typename T>
Value makeTypedScalar(ValueType vt, T val, keel::Allocator *mr)
{
    if constexpr (keel::IsSame<T, keel::f64>) {
        return Value::scalar(val, mr);
    } else {
        auto r = Value::matrixUninit(1u, 1u, vt, mr);
        static_cast<T *>(r.rawDataMut())[0] = val;
        return r;
    }
}

template <typename T, typename Op>
Value applyValueAndIndex(const Value &a, const Value &idx, ValueType targetType,
                         const char *ctx, Op op, keel::Allocator *mr)
{
    if (a.isEmpty() || idx.isEmpty())
        return emptyResultForBinary(a, idx, targetType, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = keel::IsSame<T, keel::f64> ? a.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const keel::ArrayRef<keel::f64> idxv = idx.viewDouble(scratch);
    auto readA = [&](keel::usize i) -> T {
        if constexpr (keel::IsSame<T, keel::f64>)
            return av[i];
        else
            return static_cast<const T *>(a.rawData())[i];
    };
    auto readIdx = [&](keel::usize i) -> keel::i32 {
        return clampIndexI32(idxv[i]);
    };

    if (a.isScalar() && idx.isScalar())
        return makeTypedScalar<T>(targetType, op(readA(0), readIdx(0)), mr);

    if (a.isScalar()) {
        auto r = createLikeUninit(idx, targetType, mr);
        T *dst = static_cast<T *>(r.rawDataMut());
        const T sa = readA(0);
        for (keel::usize i = 0; i < idx.numel(); ++i)
            dst[i] = op(sa, readIdx(i));
        return r;
    }
    if (idx.isScalar()) {
        auto r = createLikeUninit(a, targetType, mr);
        T *dst = static_cast<T *>(r.rawDataMut());
        const keel::i32 si = readIdx(0);
        for (keel::usize i = 0; i < a.numel(); ++i)
            dst[i] = op(readA(i), si);
        return r;
    }

    Dims outD;
    validateBroadcastDimsOrThrow(a, idx, outD, ctx);
    auto r = createForDimsUninit(outD, targetType, mr);
    T *dst = static_cast<T *>(r.rawDataMut());
    forEachNDPair(a.dims(), idx.dims(), outD, [&](keel::usize outIdx, keel::usize aOff, keel::usize bOff) {
        dst[outIdx] = op(readA(aOff), readIdx(bOff));
    });
    return r;
}

template <typename IntOp, typename DblOp>
Value runBinaryIntOrDouble(const Value &a, const Value &b, const char *fn,
                           IntOp intOp, DblOp dblOp, keel::Allocator *mr)
{
    const ValueType rt = pickIntMathType(a, b, fn);
    if (rt == ValueType::DOUBLE)
        return elementwiseDouble(a, b, dblOp, mr);
    return dispatchIntType(rt, [&](auto tag) {
        using T = decltype(tag);
        return elementwiseTyped<T>(a, b, rt, [&](T x, T y) -> T { return intOp(x, y); }, mr);
    });
}

} // namespace

// ────────────────────────────────────────────────────────────────────
// bitwise
// ────────────────────────────────────────────────────────────────────

Value bitand_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return runBinaryIntOrDouble(
        a, b, "bitand",
        []<typename T>(T x, T y) -> T { return static_cast<T>(x & y); },
        [](keel::f64 xv, keel::f64 yv) { return keel::as<keel::f64>(toInt64(xv) & toInt64(yv)); },
        mr);
}

Value bitand_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr)
{
    (void)assumedType;
    return bitand_(a, b, mr);
}

Value bitor_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return runBinaryIntOrDouble(
        a, b, "bitor",
        []<typename T>(T x, T y) -> T { return static_cast<T>(x | y); },
        [](keel::f64 xv, keel::f64 yv) { return keel::as<keel::f64>(toInt64(xv) | toInt64(yv)); },
        mr);
}

Value bitor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr)
{
    (void)assumedType;
    return bitor_(a, b, mr);
}

Value bitxor_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return runBinaryIntOrDouble(
        a, b, "bitxor",
        []<typename T>(T x, T y) -> T { return static_cast<T>(x ^ y); },
        [](keel::f64 xv, keel::f64 yv) { return keel::as<keel::f64>(toInt64(xv) ^ toInt64(yv)); },
        mr);
}

Value bitxor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr)
{
    (void)assumedType;
    return bitxor_(a, b, mr);
}

Value bitshift(const Value &a, const Value &k, keel::Allocator *mr)
{
    const ValueType rt = isIntegerType(a.type()) ? a.type() : ValueType::DOUBLE;
    if (rt == ValueType::DOUBLE) {
        return applyValueAndIndex<keel::f64>(a, k, rt, "bitshift", [](keel::f64 xv, keel::i32 shift) {
            return keel::as<keel::f64>(keel::bit_shift<keel::i64>(toInt64(xv), shift));
        }, mr);
    }
    return dispatchIntType(rt, [&](auto tag) {
        using T = decltype(tag);
        return applyValueAndIndex<T>(a, k, rt, "bitshift", [](T x, keel::i32 shift) -> T {
            return keel::bit_shift<T>(x, shift);
        }, mr);
    });
}

Value bitshift(const Value &a, const Value &k, const Value &assumedType, keel::Allocator *mr)
{
    (void)assumedType;
    return bitshift(a, k, mr);
}

Value bitcmp(const Value &a, keel::i32 width, keel::Allocator *mr)
{
    if (width < 1 || width > 64)
        throw Error("bitcmp: width must be between 1 and 64",
                    0, 0, "bitcmp", "", "numkit:bitcmp:badWidth");
    const keel::u64 mask = keel::low_bits_mask<keel::u64>(keel::as<keel::u32>(width));
    if (isIntegerType(a.type())) {
        return dispatchIntType(a.type(), [&](auto tag) {
            using T = decltype(tag);
            return unaryTyped<T>(a, a.type(), [mask](T v) -> T {
                return static_cast<T>((~keel::as<keel::u64>(v)) & mask);
            }, mr);
        });
    }
    return unaryDouble(a, [mask](keel::f64 xv) {
        return keel::as<keel::f64>((~keel::as<keel::u64>(toInt64(xv))) & mask);
    }, mr);
}

Value bitcmp(const Value &a, const Value &assumedTypeOrWidth, keel::Allocator *mr)
{
    if (assumedTypeOrWidth.isEmpty()) {
        if (!isIntegerType(a.type()))
            throw Error("bitcmp: 1-arg form requires an integer input "
                        "(use bitcmp(A, 'uintN') for double inputs).",
                        0, 0, "bitcmp", "", "numkit:bitcmp:doubleNeedsClass");
        return dispatchIntType(a.type(), [&](auto tag) {
            using T = decltype(tag);
            return unaryTyped<T>(a, a.type(), [](T v) -> T { return static_cast<T>(~v); }, mr);
        });
    }
    if (assumedTypeOrWidth.isText()) {
        const auto t = assumedTypeOrWidth.toString();
        keel::i32 width = 0;
        if      (t == "uint8"  || t == "int8")  width = 8;
        else if (t == "uint16" || t == "int16") width = 16;
        else if (t == "uint32" || t == "int32") width = 32;
        else if (t == "uint64" || t == "int64") width = 64;
        else
            throw Error("bitcmp: unknown type name", 0, 0, "bitcmp", "", "numkit:bitcmp:badType");
        return bitcmp(a, width, mr);
    }
    const keel::f64 wv = argcheck::expectedReal(assumedTypeOrWidth, 2, "width", "bitcmp");
    argcheck::expectedInteger(wv, 2, "width", "bitcmp");
    argcheck::expectedBetween(wv, 1, 64, 2, "width", "bitcmp");
    return bitcmp(a, keel::as<keel::i32>(wv), mr);
}

Value bitset(const Value &a, const Value &n, const Value &val, keel::Allocator *mr)
{
    const keel::i32 v = val.isEmpty() ? 1 : keel::as<keel::i32>(val.toScalar());
    if (v != 0 && v != 1)
        throw Error("bitset: third argument must be 0 or 1",
                    0, 0, "bitset", "", "numkit:bitset:badVal");
    const ValueType rt = isIntegerType(a.type()) ? a.type() : ValueType::DOUBLE;
    if (rt == ValueType::DOUBLE) {
        return applyValueAndIndex<keel::f64>(a, n, rt, "bitset", [v](keel::f64 xv, keel::i32 bit) {
            if (bit < 1 || bit > 64) return xv;
            const keel::u64 mask = keel::u64{1} << (bit - 1);
            const keel::u64 ux = keel::as<keel::u64>(toInt64(xv));
            const keel::u64 r = (v == 1) ? (ux | mask) : (ux & ~mask);
            return keel::as<keel::f64>(keel::as<keel::i64>(r));
        }, mr);
    }
    return dispatchIntType(rt, [&](auto tag) {
        using T = decltype(tag);
        return applyValueAndIndex<T>(a, n, rt, "bitset", [v](T x, keel::i32 bit) -> T {
            if (bit < 1 || bit > keel::Limits<T>::kBits) return x;
            const keel::u64 mask = keel::u64{1} << (bit - 1);
            const keel::u64 ux = keel::as<keel::u64>(x);
            return static_cast<T>((v == 1) ? (ux | mask) : (ux & ~mask));
        }, mr);
    });
}

Value bitset(const Value &a, const Value &n, const Value &val, const Value &assumedType, keel::Allocator *mr)
{
    (void)assumedType;
    return bitset(a, n, val, mr);
}

Value bitget(const Value &a, const Value &n, keel::Allocator *mr)
{
    const ValueType rt = isIntegerType(a.type()) ? a.type() : ValueType::DOUBLE;
    if (rt == ValueType::DOUBLE) {
        return applyValueAndIndex<keel::f64>(a, n, rt, "bitget", [](keel::f64 xv, keel::i32 bit) {
            if (bit < 1 || bit > 64) return 0.0;
            const keel::u64 ux = keel::as<keel::u64>(toInt64(xv));
            return keel::as<keel::f64>((ux >> (bit - 1)) & 1ULL);
        }, mr);
    }
    return dispatchIntType(rt, [&](auto tag) {
        using T = decltype(tag);
        return applyValueAndIndex<T>(a, n, rt, "bitget", [](T x, keel::i32 bit) -> T {
            if (bit < 1 || bit > keel::Limits<T>::kBits) return static_cast<T>(0);
            return static_cast<T>((keel::as<keel::u64>(x) >> (bit - 1)) & 1ULL);
        }, mr);
    });
}

Value bitget(const Value &a, const Value &n, const Value &assumedType, keel::Allocator *mr)
{
    (void)assumedType;
    return bitget(a, n, mr);
}

} // namespace numkit::builtin
