// include/numkit/builtin/compare.hpp
//
// Fast-path relational comparison contract (`==`, `~=`, `<`, `>`, `<=`, `>=`)
// between `compareImpl` and the Highway SIMD / portable backends.
//
// Covers 1D..ND arrays when:
//   * both operands have identical shape, OR one operand is scalar; AND
//   * operands are non-complex real numeric/logical values supported by the
//     backend (`DOUBLE`, `SINGLE`, `UINT8`, `LOGICAL`, `INT32`, including
//     integer/single arrays compared against scalar `DOUBLE`).
//
// Allocates uninitialized `LOGICAL` outputs through `mr` when provided.
// Returns `Value{}` (`isUnset()`) for unsupported operand pairs (complex,
// char/string, objects, 64-bit integer arrays, or non-scalar broadcasting),
// delegating to the generic `compareImpl` path.

#pragma once

#include <keel/core.h>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

namespace detail {

enum class CmpKind : keel::u8 { Eq, Ne, Lt, Gt, Le, Ge };

constexpr CmpKind flipCmp(CmpKind op) noexcept
{
    switch (op) {
    case CmpKind::Eq: return CmpKind::Eq;
    case CmpKind::Ne: return CmpKind::Ne;
    case CmpKind::Lt: return CmpKind::Gt;
    case CmpKind::Gt: return CmpKind::Lt;
    case CmpKind::Le: return CmpKind::Ge;
    case CmpKind::Ge: return CmpKind::Le;
    }
    return op;
}

inline bool isRealComparable(const Value &v) noexcept
{
    return (v.isNumeric() || v.isLogical()) && !v.isComplex();
}

inline bool compatibleShape(const Value &a, const Value &b) noexcept
{
    if (a.isScalar() || b.isScalar())
        return true;
    return a.dims() == b.dims();
}

inline bool isU8Like(const Value &v) noexcept
{
    const ValueType t = v.type();
    return t == ValueType::UINT8 || t == ValueType::LOGICAL;
}

inline const keel::u8 *u8LikeData(const Value &v)
{
    return (v.type() == ValueType::LOGICAL) ? v.logicalData() : v.uint8Data();
}

inline bool isSupportedScalar(const Value &v, keel::f64 &outS) noexcept
{
    if (!v.isScalar() || v.isComplex())
        return false;
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::SINGLE
        || t == ValueType::LOGICAL || t == ValueType::UINT8
        || t == ValueType::INT8 || t == ValueType::INT16
        || t == ValueType::INT32 || t == ValueType::UINT16
        || t == ValueType::UINT32) {
        outS = v.toScalar();
        return true;
    }
    return false;
}

} // namespace detail

Value eqFast(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
Value neFast(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
Value ltFast(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
Value gtFast(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
Value leFast(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
Value geFast(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

} // namespace numkit::builtin
