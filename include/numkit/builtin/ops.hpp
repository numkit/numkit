// include/numkit/builtin/ops.hpp
//
// Arithmetic, relational, logical operators and array transformations (reference-engine parity).
#pragma once

#include <keel/memory.h>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

/// @addtogroup group_ops
/// @{


/// @file
/// @ingroup group_ops
/// @brief Fundamental arithmetic, relational, logical, and array operator functions.
///
/// Provides an engine-free, highly-optimized C++ interface for standard operators,
/// supporting elementwise broadcasting, type promotions, and SIMD acceleration.

// ── Arithmetic Operations ───────────────────────────────────────────────────

/// @brief Elementwise addition (`y = a + b`).
///
/// Computes numeric addition with automatic singleton expansion (broadcasting).
/// For string and character arrays, performs concatenation or character promotion.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Sum array with broadcast shape.
/// @see minus, uplus, times
[[nodiscard]] Value plus(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise subtraction (`y = a - b`).
///
/// Computes numeric subtraction with automatic singleton expansion (broadcasting).
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Difference array with broadcast shape.
/// @see plus, uminus
[[nodiscard]] Value minus(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise multiplication (`y = a .* b`).
///
/// Multiplies arrays element-by-element with singleton expansion broadcasting.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Elementwise product array with broadcast shape.
/// @see mtimes, rdivide
[[nodiscard]] Value times(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Matrix multiplication (`Y = A * B`).
///
/// Performs standard 2-D matrix multiplication (`M x K * K x N -> M x N`).
/// If either operand is a scalar, automatically falls back to elementwise multiplication.
///
/// @param a Left matrix (`M x K`) or scalar.
/// @param b Right matrix (`K x N`) or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Matrix product (`M x N`).
/// @throws numkit::Error If inner matrix dimensions do not agree.
/// @see times, pagemtimes, mrdivide, mldivide
[[nodiscard]] Value mtimes(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Matrix multiplication with fused operand transposes (`trans`: 0=NoTrans, 1=Trans, 2=ConjTrans).
/// @param a Left matrix or scalar.
/// @param transA Transpose flag for @p a (`0`=NoTrans, `1`=Trans, `2`=ConjTrans).
/// @param b Right matrix or scalar.
/// @param transB Transpose flag for @p b (`0`=NoTrans, `1`=Trans, `2`=ConjTrans).
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Matrix product.
[[nodiscard]] Value mtimesTransposed(const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr = nullptr);

/// @brief Fused matrix multiply-accumulate `acc +/- op(A) * op(B)` (reuses `acc` in place when unique).
/// @param acc Accumulator matrix updated in place when unique.
/// @param isAdd True to add `op(A) * op(B)`, false to subtract.
/// @param a Left matrix or scalar.
/// @param transA Transpose flag for @p a (`0`=NoTrans, `1`=Trans, `2`=ConjTrans).
/// @param b Right matrix or scalar.
/// @param transB Transpose flag for @p b (`0`=NoTrans, `1`=Trans, `2`=ConjTrans).
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Accumulated matrix result.
[[nodiscard]] Value mtimesAccumulate(Value &acc, bool isAdd,
                       const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr = nullptr);

/// @brief Elementwise right division (`y = a ./ b`).
///
/// Divides each element of `a` by the corresponding element of `b` with singleton expansion.
///
/// @param a Numerator array or scalar.
/// @param b Denominator array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Elementwise quotient array with broadcast shape.
/// @see ldivide, mrdivide
[[nodiscard]] Value rdivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise left division (`y = a .\\ b` == `b ./ a`).
///
/// Divides each element of `b` by the corresponding element of `a` with singleton expansion.
///
/// @param a Denominator array or scalar.
/// @param b Numerator array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Elementwise quotient array (`b ./ a`) with broadcast shape.
/// @see rdivide, mldivide
[[nodiscard]] Value ldivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Matrix right division / slash (`y = A / B`).
///
/// Solves the linear system `Y * B = A` (or for scalar `B`, equivalent to `A ./ B`).
///
/// @param a Numerator matrix or scalar.
/// @param b Denominator matrix or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Solution matrix or quotient.
/// @see mldivide, rdivide
[[nodiscard]] Value mrdivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Matrix left division / backslash (`y = A \\ B`).
///
/// Solves the linear system `A * Y = B` (or for scalar `A`, equivalent to `B ./ A`).
///
/// @param a Coefficient matrix `A` or scalar.
/// @param b Right-hand side matrix `B` or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Solution vector or matrix.
/// @see mrdivide, ldivide
[[nodiscard]] Value mldivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise power (`y = a .^ b`).
///
/// Computes `a` raised to the power `b` element-by-element with singleton expansion.
/// Yields complex output when negative reals are raised to non-integer exponents.
///
/// @param a Base array or scalar.
/// @param b Exponent array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Elementwise power array with broadcast shape.
/// @see mpower
[[nodiscard]] Value power(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise power alias (`y = a .^ b`).
/// @param a Base array or scalar.
/// @param b Exponent array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Elementwise power array with broadcast shape.
[[nodiscard]] Value elementPower(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Matrix power (`Y = A ^ B`).
///
/// Computes square matrix `A` raised to the scalar power `B`.
///
/// @param a Square base matrix or scalar.
/// @param b Exponent scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Matrix power result.
/// @see power
[[nodiscard]] Value mpower(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Unary plus (`y = +a`).
///
/// Returns identity copy of array `a`.
///
/// @param a Input array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Copy of input array `a`.
/// @see uminus, plus
[[nodiscard]] Value uplus(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Unary minus / negation (`y = -a`).
///
/// Negates each element in array `a`. For signed integers, saturates at minimum value.
/// For logicals and characters, converts to double before negation.
///
/// @param a Input array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Elementwise negated array.
/// @see uplus, minus
[[nodiscard]] Value uminus(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Transposition operator for page-wise matrix multiplication.
enum class TranspOp {
    None,       ///< No transposition
    Transpose,  ///< Non-conjugate transpose (.')
    CTranspose  ///< Complex conjugate transpose (')
};

/// @brief Page-wise matrix multiplication (`pagemtimes(a, b)`).
///
/// Multiplies slices (pages) of N-D arrays along the first two dimensions with broadcasting.
///
/// @param a Left N-D matrix operand.
/// @param b Right N-D matrix operand.
/// @param mr Memory resource for allocations.
/// @return Resulting page-wise multiplied array.
/// @see mtimes
[[nodiscard]] Value pagemtimes(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Page-wise matrix multiplication with transpositions (`pagemtimes(x, tx, y, ty)`).
/// @param x Left operand.
/// @param tx Transposition operator for left operand (`None`, `Transpose`, `CTranspose`).
/// @param y Right operand.
/// @param ty Transposition operator for right operand (`None`, `Transpose`, `CTranspose`).
/// @param mr Memory resource.
/// @return Resulting page-wise multiplied array.
[[nodiscard]] Value pagemtimes(const Value &x, TranspOp tx, const Value &y, TranspOp ty, keel::Allocator *mr = nullptr);

// ── Relational & Comparison Operations ──────────────────────────────────────

/// @brief Elementwise equality (`y = a == b`).
///
/// Compares corresponding elements for equality with automatic singleton expansion.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
/// @see ne, lt, le, gt, ge
[[nodiscard]] Value eq(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise inequality (`y = a ~= b`).
///
/// Compares corresponding elements for inequality with automatic singleton expansion.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
/// @see eq, lt, le, gt, ge
[[nodiscard]] Value ne(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise less than (`y = a < b`).
///
/// Compares whether elements of `a` are strictly less than elements of `b`.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
/// @see le, gt, ge, eq
[[nodiscard]] Value lt(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise less than or equal (`y = a <= b`).
///
/// Compares whether elements of `a` are less than or equal to elements of `b`.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
/// @see lt, ge, gt, eq
[[nodiscard]] Value le(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise greater than (`y = a > b`).
///
/// Compares whether elements of `a` are strictly greater than elements of `b`.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
/// @see ge, lt, le, eq
[[nodiscard]] Value gt(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Elementwise greater than or equal (`y = a >= b`).
///
/// Compares whether elements of `a` are greater than or equal to elements of `b`.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
/// @see gt, le, lt, eq
[[nodiscard]] Value ge(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

// ── Logical Operations & Predicates ─────────────────────────────────────────

/// @brief Elementwise logical AND (`y = a & b`).
///
/// Converts non-zero values to `true` and performs elementwise AND with singleton expansion.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
/// @see logical_or, logical_not, and_op
[[nodiscard]] Value logical_and(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Alias for @ref logical_and (`y = a & b`).
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
[[nodiscard]] inline Value and_op(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    return logical_and(a, b, mr);
}

/// @brief Elementwise logical OR (`y = a | b`).
///
/// Converts non-zero values to `true` and performs elementwise OR with singleton expansion.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
/// @see logical_and, logical_not, or_op
[[nodiscard]] Value logical_or(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Alias for @ref logical_or (`y = a | b`).
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
[[nodiscard]] inline Value or_op(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    return logical_or(a, b, mr);
}

/// @brief Elementwise logical NOT (`y = ~a`).
///
/// Converts zeros to `true` and non-zeros to `false`.
///
/// @param a Input array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with same shape as `a`.
/// @see logical_and, logical_or, not_op
[[nodiscard]] Value logical_not(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Alias for @ref logical_not (`y = ~a`).
/// @param a Input array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with same shape as `a`.
[[nodiscard]] inline Value not_op(const Value &a, keel::Allocator *mr = nullptr)
{
    return logical_not(a, mr);
}

/// @brief Elementwise logical exclusive OR (`y = xor(a, b)`).
///
/// Returns `true` where exactly one of `a` or `b` is non-zero.
///
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
/// @see logical_and, logical_or, xor_op
[[nodiscard]] Value logical_xor(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Alias for @ref logical_xor (`y = xor(a, b)`).
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
[[nodiscard]] inline Value xor_op(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    return logical_xor(a, b, mr);
}

/// @brief True if any element of array is non-zero (`y = any(x, dim)`).
///
/// Tests whether any elements along the specified dimension are non-zero.
///
/// @param x Input array.
/// @param dim Dimension along which to operate (0 = first non-singleton dimension).
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL reduced array.
/// @see all, logical_or
[[nodiscard]] Value any(const Value &x, keel::i32 dim = 0, keel::Allocator *mr = nullptr);

/// @brief True if all elements of array are non-zero (`y = all(x, dim)`).
///
/// Tests whether all elements along the specified dimension are non-zero.
///
/// @param x Input array.
/// @param dim Dimension along which to operate (0 = first non-singleton dimension).
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL reduced array.
/// @see any, logical_and
[[nodiscard]] Value all(const Value &x, keel::i32 dim = 0, keel::Allocator *mr = nullptr);

// ── Transposition ──────────────────────────────────────────────────────────

/// @brief Complex conjugate transpose (`y = a'`).
///
/// Transposes 2-D matrix `a` and conjugates complex elements.
///
/// @param a Input 2-D matrix.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Conjugate transpose of `a`.
/// @throws numkit::Error If `a` is N-D with >2 dimensions.
/// @see transpose
[[nodiscard]] Value ctranspose(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Non-conjugate array transpose (`y = a.'`).
///
/// Transposes 2-D matrix `a` without conjugating complex elements.
///
/// @param a Input 2-D matrix.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Transpose of `a`.
/// @throws numkit::Error If `a` is N-D with >2 dimensions.
[[nodiscard]] Value transpose(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Alias for @ref logical_and.
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
[[nodiscard]] inline Value logicalAnd(const Value &a, const Value &b, keel::Allocator *mr = nullptr) { return logical_and(a, b, mr); }

/// @brief Alias for @ref logical_or.
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
[[nodiscard]] inline Value logicalOr(const Value &a, const Value &b, keel::Allocator *mr = nullptr) { return logical_or(a, b, mr); }

/// @brief Alias for @ref logical_not.
/// @param a Input array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with same shape as `a`.
[[nodiscard]] inline Value logicalNot(const Value &a, keel::Allocator *mr = nullptr) { return logical_not(a, mr); }

/// @brief Alias for @ref logical_xor.
/// @param a Left operand array or scalar.
/// @param b Right operand array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return LOGICAL array with broadcast shape.
[[nodiscard]] inline Value logicalXor(const Value &a, const Value &b, keel::Allocator *mr = nullptr) { return logical_xor(a, b, mr); }

/// @brief Non-conjugate transpose alias (`y = a.'`).
/// @param a Input 2-D matrix.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Transpose of `a`.
[[nodiscard]] inline Value transposeNC(const Value &a, keel::Allocator *mr = nullptr) { return transpose(a, mr); }

/// @brief Bitwise AND of integer arrays (`bitand(a, b)`).
/// @param a First integer operand.
/// @param b Second integer operand.
/// @param mr Memory resource.
/// @return Bitwise AND result.
[[nodiscard]] Value bitand_(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Bitwise AND of integer or double arrays with optional assumed type (`bitand(a, b, assumedtype)`).
/// @param a First operand.
/// @param b Second operand.
/// @param assumedType Optional assumed integer class name (or unset/empty).
/// @param mr Memory resource.
/// @return Bitwise AND result.
[[nodiscard]] Value bitand_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr = nullptr);

/// @brief Bitwise OR of integer arrays (`bitor(a, b)`).
/// @param a First integer operand.
/// @param b Second integer operand.
/// @param mr Memory resource.
/// @return Bitwise OR result.
[[nodiscard]] Value bitor_(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Bitwise OR of integer or double arrays with optional assumed type (`bitor(a, b, assumedtype)`).
/// @param a First operand.
/// @param b Second operand.
/// @param assumedType Optional assumed integer class name (or unset/empty).
/// @param mr Memory resource.
/// @return Bitwise OR result.
[[nodiscard]] Value bitor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr = nullptr);

/// @brief Bitwise XOR of integer arrays (`bitxor(a, b)`).
/// @param a First integer operand.
/// @param b Second integer operand.
/// @param mr Memory resource.
/// @return Bitwise XOR result.
[[nodiscard]] Value bitxor_(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Bitwise XOR of integer or double arrays with optional assumed type (`bitxor(a, b, assumedtype)`).
/// @param a First operand.
/// @param b Second operand.
/// @param assumedType Optional assumed integer class name (or unset/empty).
/// @param mr Memory resource.
/// @return Bitwise XOR result.
[[nodiscard]] Value bitxor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr = nullptr);

/// @brief Bitwise shift of integer values (`bitshift(a, k)`).
/// @param a Input integer array.
/// @param k Shift amount (positive for left shift, negative for right shift).
/// @param mr Memory resource.
/// @return Bitwise shifted values.
[[nodiscard]] Value bitshift(const Value &a, const Value &k, keel::Allocator *mr = nullptr);

/// @brief Bitwise shift with optional assumed integer class (`bitshift(a, k, assumedtype)`).
/// @param a Input array.
/// @param k Shift amount.
/// @param assumedType Optional assumed integer class name (or unset/empty).
/// @param mr Memory resource.
/// @return Bitwise shifted values.
[[nodiscard]] Value bitshift(const Value &a, const Value &k, const Value &assumedType, keel::Allocator *mr = nullptr);

/// @brief Bitwise complement (`bitcmp(a, width)`).
/// @param a Input integer array.
/// @param width Number of bits in unsigned bit representation (default: 64).
/// @param mr Memory resource.
/// @return Bitwise inverted values.
[[nodiscard]] Value bitcmp(const Value &a, keel::i32 width = 64, keel::Allocator *mr = nullptr);

/// @brief Bitwise complement with inferred class, assumed integer class name, or bit width (`bitcmp(a)` / `bitcmp(a, assumedtype)`).
/// @param a Input integer or double array.
/// @param assumedTypeOrWidth Empty (1-arg integer form), integer class string (`'uint8'`..`'int64'`), or scalar bit width `1..64`.
/// @param mr Memory resource.
/// @return Bitwise inverted values.
[[nodiscard]] Value bitcmp(const Value &a, const Value &assumedTypeOrWidth, keel::Allocator *mr = nullptr);

/// @brief Sets specified bit in integer array (`bitset(a, n, val)`).
/// @param a Input integer array.
/// @param n 1-based bit position index.
/// @param val Bit value (0 or 1, default 1).
/// @param mr Memory resource.
/// @return Modified integer array.
[[nodiscard]] Value bitset(const Value &a, const Value &n, const Value &val = Value(), keel::Allocator *mr = nullptr);

/// @brief Sets specified bit with optional assumed integer class (`bitset(a, n, val, assumedtype)`).
/// @param a Input array.
/// @param n 1-based bit position index.
/// @param val Bit value (0 or 1, unset/empty defaults to 1).
/// @param assumedType Optional assumed integer class name (or unset/empty).
/// @param mr Memory resource.
/// @return Modified array.
[[nodiscard]] Value bitset(const Value &a, const Value &n, const Value &val, const Value &assumedType, keel::Allocator *mr = nullptr);

/// @brief Gets bit value at specified bit position in integer array (`bitget(a, n)`).
/// @param a Input integer array.
/// @param n 1-based bit position index.
/// @param mr Memory resource.
/// @return Bit values (0 or 1).
[[nodiscard]] Value bitget(const Value &a, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Gets bit value with optional assumed integer class (`bitget(a, n, assumedtype)`).
/// @param a Input array.
/// @param n 1-based bit position index.
/// @param assumedType Optional assumed integer class name (or unset/empty).
/// @param mr Memory resource.
/// @return Bit values (0 or 1).
[[nodiscard]] Value bitget(const Value &a, const Value &n, const Value &assumedType, keel::Allocator *mr = nullptr);


/// @}
} // namespace numkit::builtin
