// src/builtin/elmat/elmat_nonzero_internal.hpp — private nonzero traversal helper inside ops/elmat.
#pragma once

#include <keel/complex.h>
#include <keel/core.h>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

template <typename T>
inline bool isNonzeroElemT(const T *p, keel::usize i) { return p[i] != T{0}; }

template <typename C>
inline bool isNonzeroComplex(const C *p, keel::usize i)
{
    using R = typename C::ValueType;
    return p[i].real() != R(0) || p[i].imag() != R(0);
}

template <typename Visit>
void forEachNonzero(const Value &x, Visit visit)
{
    const keel::usize n = x.numel();
    switch (x.type()) {
    case ValueType::LOGICAL: {
        const keel::u8 *p = x.logicalData();
        for (keel::usize i = 0; i < n; ++i) if (p[i]) visit(i);
        break;
    }
    case ValueType::DOUBLE: {
        const keel::f64 *p = x.doubleData();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::SINGLE: {
        const keel::f32 *p = x.singleData();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::COMPLEX: {
        const keel::c64 *p = x.complexData();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroComplex(p, i)) visit(i);
        break;
    }
    case ValueType::COMPLEX_SINGLE: {
        const keel::c32 *p = x.complexSingleData();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroComplex(p, i)) visit(i);
        break;
    }
    case ValueType::INT8: {
        const keel::i8 *p = x.int8Data();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::INT16: {
        const keel::i16 *p = x.int16Data();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::INT32: {
        const keel::i32 *p = x.int32Data();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::INT64: {
        const keel::i64 *p = x.int64Data();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::UINT8: {
        const keel::u8 *p = x.uint8Data();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::UINT16: {
        const keel::u16 *p = x.uint16Data();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::UINT32: {
        const keel::u32 *p = x.uint32Data();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::UINT64: {
        const keel::u64 *p = x.uint64Data();
        for (keel::usize i = 0; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    default:
        throw Error("nnz/nonzeros: unsupported element type",
                    0, 0, "nnz", "", "numkit:nnz:badType");
    }
}

} // namespace numkit::builtin::detail
