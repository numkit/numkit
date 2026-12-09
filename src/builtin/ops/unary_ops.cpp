// src/builtin/src/ops/unary_ops.cpp

#include <keel/arena.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include <keel/linalg/blas3.h>
#include <numkit/builtin/ops.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/format.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::builtin {

namespace {

Value transpose2D(const Value &x, bool conjugate, const char *fnName,
                  keel::Allocator *p)
{
    if (x.dims().is3D())
        throw Error("transpose is not defined for N-D arrays",
                    0, 0, fnName, "", "numkit:transpose:3DInput");
    const keel::usize rows = x.dims().rows(), cols = x.dims().cols();
    const ValueType t = x.type();

    if (t == ValueType::COMPLEX) {
        if (x.isScalar()) {
            return Value::complexScalar(conjugate ? keel::conj(x.toComplex()) : x.toComplex(), p);
        }
        auto r = Value::complexMatrixUninit(cols, rows, p);
        if (rows > 0u && cols > 0u)
            keel::linalg::blas::transpose_complex_2d<keel::c64>(
                x.complexData(), r.complexDataMut(), rows, cols, conjugate);
        return r;
    }
    if (t == ValueType::COMPLEX_SINGLE) {
        if (x.isScalar()) {
            return Value::complexSingleScalar(
                conjugate ? keel::conj(x.toComplexSingle()) : x.toComplexSingle(), p);
        }
        auto r = Value::complexSingleMatrixUninit(cols, rows, p);
        if (rows > 0u && cols > 0u)
            keel::linalg::blas::transpose_complex_2d<keel::c32>(
                x.complexSingleData(), r.complexSingleDataMut(), rows, cols, conjugate);
        return r;
    }

    if (t == ValueType::CELL) {
        auto r = Value::cell(cols, rows, p);
        for (keel::usize i = 0; i < rows; ++i)
            for (keel::usize j = 0; j < cols; ++j)
                r.cellAt(i * cols + j) = x.cellAt(j * rows + i);
        return r;
    }

    if (t == ValueType::OBJECT)
        return x.objectTranspose(p);

    if (t == ValueType::STRING) {
        if (x.isScalar())
            return x;
        auto r = Value::stringArray(cols, rows, p);
        for (keel::usize i = 0; i < rows; ++i)
            for (keel::usize j = 0; j < cols; ++j)
                r.stringElemSet(i * cols + j, x.stringElem(j * rows + i));
        return r;
    }

    if (t == ValueType::STRUCT) {
        if (!x.isStructArray())
            return x;
        auto r = Value::structArray(cols, rows, p);
        for (const auto &fn : x.fieldNamesInOrder())
            r.setFieldAll(fn, Value());
        for (keel::usize i = 0; i < rows; ++i)
            for (keel::usize j = 0; j < cols; ++j)
                for (auto entry : x.structArrayElem(j * rows + i))
                    r.setField(i * cols + j, entry.key, entry.value);
        return r;
    }

    if (t == ValueType::FUNC_HANDLE)
        throw Error("Transpose not supported for this type",
                    0, 0, fnName, "", "numkit:transpose:unsupportedType");

    if (t == ValueType::DOUBLE && x.isScalar())
        return Value::scalar(x.toScalar(), p);
    const keel::usize es = elementSize(t);
    auto r = Value::matrixUninit(cols, rows, t, p);
    if (rows > 0 && cols > 0)
        keel::linalg::blas::transpose_bytes_2d(x.rawData(), r.rawDataMut(), rows, cols, es);
    return r;
}

} // namespace

// ════════════════════════════════════════════════════════════════════════
// Public API — unary operators
// ════════════════════════════════════════════════════════════════════════

Value uminus(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isEmpty()) {
        ValueType outType = (x.isChar() || x.isLogical()) ? ValueType::DOUBLE : x.type();
        return createLike(x, outType, p);
    }
    if (x.isComplex())
        return unaryComplex(x, [](keel::c64 v) { return -v; }, p);
    if (x.type() == ValueType::DOUBLE)
        return unaryDouble(x, [](keel::f64 v) { return -v; }, p);
    if (x.type() == ValueType::SINGLE)
        return unaryTyped<keel::f32>(x, ValueType::SINGLE, [](keel::f32 v) { return -v; }, p);
    if (isIntegerType(x.type())) {
        switch (x.type()) {
        case ValueType::INT8:   return unaryTyped<keel::i8>(x, x.type(),  [](keel::i8 v)   { return keel::sat_neg(v); }, p);
        case ValueType::INT16:  return unaryTyped<keel::i16>(x, x.type(), [](keel::i16 v)  { return keel::sat_neg(v); }, p);
        case ValueType::INT32:  return unaryTyped<keel::i32>(x, x.type(), [](keel::i32 v)  { return keel::sat_neg(v); }, p);
        case ValueType::INT64:  return unaryTyped<keel::i64>(x, x.type(), [](keel::i64 v)  { return keel::sat_neg(v); }, p);
        case ValueType::UINT8:  return unaryTyped<keel::u8>(x, x.type(), [](keel::u8)    { return keel::u8(0); },    p);
        case ValueType::UINT16: return unaryTyped<keel::u16>(x, x.type(),[](keel::u16)   { return keel::u16(0); },   p);
        case ValueType::UINT32: return unaryTyped<keel::u32>(x, x.type(),[](keel::u32)   { return keel::u32(0); },   p);
        case ValueType::UINT64: return unaryTyped<keel::u64>(x, x.type(),[](keel::u64)   { return keel::u64(0); },   p);
        default: break;
        }
    }
    throw Error("Unsupported unary -", 0, 0, "uminus", "", "numkit:uminus:unsupportedTypes");
}

Value uplus(const Value &x, keel::Allocator *)
{
    return x;
}

Value logical_not(const Value &x, keel::Allocator *mr)
{
    auto nanErr = [] {
        throw numkit::Error("NaN values cannot be converted to logicals.");
    };
    keel::Allocator *p = mr;
    if (x.isLogical()) {
        if (x.isScalar())
            return Value::logicalScalar(!x.toBool(), p);
        auto r = createLike(x, ValueType::LOGICAL, p);
        const keel::u8 *src = x.logicalData();
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < x.numel(); ++i)
            dst[i] = src[i] ? 0 : 1;
        return r;
    }
    if (x.type() == ValueType::DOUBLE) {
        if (x.isScalar()) {
            keel::f64 v = x.toScalar();
            if (keel::is_nan(v))
                nanErr();
            return Value::logicalScalar(v == 0.0, p);
        }
        auto r = createLike(x, ValueType::LOGICAL, p);
        const keel::f64 *src = x.doubleData();
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < x.numel(); ++i) {
            if (keel::is_nan(src[i]))
                nanErr();
            dst[i] = (src[i] == 0.0) ? 1 : 0;
        }
        return r;
    }
    if (x.type() == ValueType::COMPLEX) {
        auto r = createLike(x, ValueType::LOGICAL, p);
        const keel::c64 *src = x.complexData();
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < x.numel(); ++i) {
            if (keel::is_nan(src[i].real()) || keel::is_nan(src[i].imag()))
                nanErr();
            dst[i] = (src[i].real() == 0.0 && src[i].imag() == 0.0) ? 1 : 0;
        }
        return r;
    }
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        auto r = createLike(x, ValueType::LOGICAL, p);
        const keel::c32 *src = x.complexSingleData();
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < x.numel(); ++i) {
            if (keel::is_nan(src[i].real()) || keel::is_nan(src[i].imag()))
                nanErr();
            dst[i] = (src[i].real() == 0.0f && src[i].imag() == 0.0f) ? 1 : 0;
        }
        return r;
    }
    if (x.isScalar()) {
        keel::f64 v = x.toScalar();
        if (keel::is_nan(v))
            nanErr();
        return Value::logicalScalar(v == 0.0, p);
    }
    auto r = createLike(x, ValueType::LOGICAL, p);
    keel::u8 *dst = r.logicalDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(p);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < x.numel(); ++i) {
        keel::f64 v = xv[i];
        if (keel::is_nan(v))
            nanErr();
        dst[i] = (v == 0.0) ? 1 : 0;
    }
    return r;
}

Value ctranspose(const Value &x, keel::Allocator *mr)
{
    return transpose2D(x, /*conjugate=*/true, "ctranspose", mr);
}

Value transpose(const Value &x, keel::Allocator *mr)
{
    return transpose2D(x, /*conjugate=*/false, "transpose", mr);
}

Value any(const Value &x, keel::i32 /*dim*/, keel::Allocator *mr)
{
    if (x.isEmpty())
        return Value::logicalScalar(false, mr);
    const keel::usize n = x.numel();
    if (x.isLogical()) {
        const keel::u8 *d = x.logicalData();
        for (keel::usize i = 0; i < n; ++i) if (d[i]) return Value::logicalScalar(true, mr);
        return Value::logicalScalar(false, mr);
    }
    if (x.type() == ValueType::COMPLEX) {
        const keel::c64 *cd = x.complexData();
        for (keel::usize i = 0; i < n; ++i) {
            if (cd[i].real() != 0.0 || cd[i].imag() != 0.0)
                return Value::logicalScalar(true, mr);
        }
        return Value::logicalScalar(false, mr);
    }
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *cd = x.complexSingleData();
        for (keel::usize i = 0; i < n; ++i) {
            if (cd[i].real() != 0.0f || cd[i].imag() != 0.0f)
                return Value::logicalScalar(true, mr);
        }
        return Value::logicalScalar(false, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < n; ++i) {
        if (xv[i] != 0.0) return Value::logicalScalar(true, mr);
    }
    return Value::logicalScalar(false, mr);
}

Value all(const Value &x, keel::i32 /*dim*/, keel::Allocator *mr)
{
    if (x.isEmpty())
        return Value::logicalScalar(true, mr);
    const keel::usize n = x.numel();
    if (x.isLogical()) {
        const keel::u8 *d = x.logicalData();
        for (keel::usize i = 0; i < n; ++i) if (!d[i]) return Value::logicalScalar(false, mr);
        return Value::logicalScalar(true, mr);
    }
    if (x.type() == ValueType::COMPLEX) {
        const keel::c64 *cd = x.complexData();
        for (keel::usize i = 0; i < n; ++i) {
            if (cd[i].real() == 0.0 && cd[i].imag() == 0.0)
                return Value::logicalScalar(false, mr);
        }
        return Value::logicalScalar(true, mr);
    }
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *cd = x.complexSingleData();
        for (keel::usize i = 0; i < n; ++i) {
            if (cd[i].real() == 0.0f && cd[i].imag() == 0.0f)
                return Value::logicalScalar(false, mr);
        }
        return Value::logicalScalar(true, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < n; ++i) {
        if (xv[i] == 0.0) return Value::logicalScalar(false, mr);
    }
    return Value::logicalScalar(true, mr);
}

} // namespace numkit::builtin
