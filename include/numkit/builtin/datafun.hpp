// src/builtin/include/numkit/builtin/datafun.hpp
//
// Pure C++ Data analysis, reductions, and random number generation.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <numkit/value/value.hpp>
#include <numkit/sys/rng.hpp>

namespace numkit::builtin {

/// @addtogroup group_ops
/// @{

using ::numkit::sys::RngContext;
using ::numkit::sys::rand;
using ::numkit::sys::randn;
using ::numkit::sys::randND;
using ::numkit::sys::randnND;
using ::numkit::sys::randi;
using ::numkit::sys::randperm;

/// @file
/// @ingroup group_ops
/// @brief Data analysis, reductions, and random distributions.
///
/// Provides a clean, engine-free C++ API for reduction operators (sum, mean, min, max, prod)
/// and pseudo-random number distributions.

// ── Reductions ──────────────────────────────────────────────────────────────

/// @brief Sum of array elements along first non-singleton dimension (`sum(x)`).
/// @param x Input array.
/// @param mr Memory resource for allocations.
/// @return Sum array.
/// @see prod, mean, cumsum
[[nodiscard]] Value sum(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Sum of array elements along specified dimension (`sum(x, dim)`).
/// @param x Input array.
/// @param dim Dimension along which to sum (1-based, 0 = first non-singleton).
/// @param mr Memory resource.
/// @return Sum array.
/// @see prod, mean, cumsum
[[nodiscard]] Value sum(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Option-aware sum of array elements (`sum(x, ...)`).
/// @param x Input array.
/// @param opts Optional flags/dims (`dim`, `vecdim`, `'all'`, `'default'`/`'double'`/`'native'`, `'omitnan'`/`'includenan'`).
/// @param mr Memory resource for allocations.
/// @return Sum array.
[[nodiscard]] Value sum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Product of array elements along first non-singleton dimension (`prod(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Product array.
/// @see sum, mean, cumprod
[[nodiscard]] Value prod(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Product of array elements along specified dimension (`prod(x, dim)`).
/// @param x Input array.
/// @param dim Dimension along which to operate (1-based, 0 = first non-singleton).
/// @param mr Memory resource.
/// @return Product array.
/// @see sum, mean, cumprod
[[nodiscard]] Value prod(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Option-aware product of array elements (`prod(x, ...)`).
/// @param x Input array.
/// @param opts Optional flags/dims (`dim`, `vecdim`, `'all'`, `'default'`/`'double'`/`'native'`, `'omitnan'`/`'includenan'`).
/// @param mr Memory resource.
/// @return Product array.
[[nodiscard]] Value prod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Mean (arithmetic average) of array elements (`mean(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Mean array.
/// @see sum, median
[[nodiscard]] Value mean(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Mean (arithmetic average) of array elements along dimension (`mean(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension (1-based, 0 = first non-singleton).
/// @param mr Memory resource.
/// @return Mean array.
/// @see sum, median
[[nodiscard]] Value mean(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Option-aware mean (arithmetic average) of array elements (`mean(x, ...)`).
/// @param x Input array.
/// @param opts Optional flags/dims (`dim`, `vecdim`, `'all'`, `'default'`/`'double'`/`'native'`, `'omitnan'`/`'includenan'`).
/// @param mr Memory resource.
/// @return Mean array.
[[nodiscard]] Value mean(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Largest elements in array. Returns tuple `(values, indices)` (`[M, I] = max(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Tuple containing `{max_values, max_indices}`.
/// @see min, maxOmitNan
keel::Tuple<Value, Value> max(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Largest elements in array along specified dimension (`[M, I] = max(x, [], dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Tuple containing `{max_values, max_indices}`.
keel::Tuple<Value, Value> max(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Element-wise maximum of two arrays (`max(a, b)`).
/// @param a First array.
/// @param b Second array.
/// @param mr Memory resource.
/// @return Element-wise maximum array.
[[nodiscard]] Value max(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Largest elements in array along dimension omitting NaN values (`max(x, [], dim, 'omitnan')`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Tuple containing `{max_values, max_indices}`.
keel::Tuple<Value, Value> maxOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Element-wise maximum of two arrays omitting NaNs (`max(a, b, 'omitnan')`).
/// @param a First array.
/// @param b Second array.
/// @param mr Memory resource.
/// @return Element-wise maximum.
[[nodiscard]] Value maxOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Smallest elements in array. Returns tuple `(values, indices)` (`[M, I] = min(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Tuple containing `{min_values, min_indices}`.
/// @see max, minOmitNan
keel::Tuple<Value, Value> min(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Smallest elements in array along dimension (`[M, I] = min(x, [], dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Tuple containing `{min_values, min_indices}`.
keel::Tuple<Value, Value> min(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Element-wise minimum of two arrays (`min(a, b)`).
/// @param a First array.
/// @param b Second array.
/// @param mr Memory resource.
/// @return Element-wise minimum.
[[nodiscard]] Value min(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Smallest elements in array along dimension omitting NaNs (`min(x, [], dim, 'omitnan')`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Tuple containing `{min_values, min_indices}`.
keel::Tuple<Value, Value> minOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Element-wise minimum of two arrays omitting NaNs (`min(a, b, 'omitnan')`).
/// @param a First array.
/// @param b Second array.
/// @param mr Memory resource.
/// @return Element-wise minimum.
[[nodiscard]] Value minOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Option-aware maximum reduction or elementwise maximum (`[M, I] = max(a, ...)`).
/// @param a First array operand.
/// @param opts Optional second array or reduction dimension/flags (`[]`, `dim`, `'all'`, `'omitnan'`, `'includenan'`, `'linear'`).
/// @param outs Output slots (`1` for values, `2` for `[values, indices]`).
/// @param mr Memory resource.
void max(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Option-aware minimum reduction or elementwise minimum (`[M, I] = min(a, ...)`).
/// @param a First array operand.
/// @param opts Optional second array or reduction dimension/flags (`[]`, `dim`, `'all'`, `'omitnan'`, `'includenan'`, `'linear'`).
/// @param outs Output slots (`1` for values, `2` for `[values, indices]`).
/// @param mr Memory resource.
void min(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Cumulative sum of array elements (`cumsum(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Cumulative sum array.
/// @see sum, cumprod
[[nodiscard]] Value cumsum(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Cumulative sum of array elements along specified dimension (`cumsum(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Cumulative sum array.
[[nodiscard]] Value cumsum(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Cumulative product of array elements (`cumprod(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Cumulative product array.
/// @see prod, cumsum
[[nodiscard]] Value cumprod(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Cumulative product of array elements along specified dimension (`cumprod(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Cumulative product array.
[[nodiscard]] Value cumprod(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Cumulative maximum of array elements (`cummax(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Cumulative maximum array.
/// @see max, cummin
[[nodiscard]] Value cummax(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Cumulative maximum of array elements along dimension (`cummax(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Cumulative maximum array.
[[nodiscard]] Value cummax(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Cumulative minimum of array elements (`cummin(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Cumulative minimum array.
/// @see min, cummax
[[nodiscard]] Value cummin(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Cumulative minimum of array elements along dimension (`cummin(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Cumulative minimum array.
[[nodiscard]] Value cummin(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Differences between adjacent elements (`diff(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return First-order differences array.
[[nodiscard]] Value diff(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Nth-order differences between elements along dimension (`diff(x, n, dim)`).
/// @param x Input array.
/// @param n Difference order (default 1).
/// @param dim Operating dimension (default 0 for first non-singleton).
/// @param mr Memory resource.
/// @return Nth-order difference array.
[[nodiscard]] Value diff(const Value &x, keel::i32 n, keel::i32 dim = 0, keel::Allocator *mr = nullptr);

/// @brief True if any element along dimension is nonzero (`any(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension (0 for first non-singleton).
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value anyOf(const Value &x, keel::i32 dim = 0, keel::Allocator *mr = nullptr);

/// @brief True if all elements along dimension are nonzero (`all(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension (0 for first non-singleton).
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value allOf(const Value &x, keel::i32 dim = 0, keel::Allocator *mr = nullptr);

/// @brief Option-aware logical any reduction (`any(x, ...)`).
/// @param x Input array.
/// @param opts Optional `'all'`, scalar `dim`, or dimension vector.
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value any(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Option-aware logical all reduction (`all(x, ...)`).
/// @param x Input array.
/// @param opts Optional `'all'`, scalar `dim`, or dimension vector.
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value all(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Option-aware cumulative sum (`cumsum(x, ...)`).
/// @param x Input array.
/// @param opts Optional `dim`, `'forward'`/`'reverse'`, `'omitnan'`/`'includenan'`.
/// @param mr Memory resource.
/// @return Cumulative sum array.
[[nodiscard]] Value cumsum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Option-aware cumulative product (`cumprod(x, ...)`).
/// @param x Input array.
/// @param opts Optional `dim`, `'forward'`/`'reverse'`, `'omitnan'`/`'includenan'`.
/// @param mr Memory resource.
/// @return Cumulative product array.
[[nodiscard]] Value cumprod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Option-aware cumulative maximum (`[Y, I] = cummax(x, ...)`).
/// @param x Input array.
/// @param opts Optional `dim`, `'forward'`/`'reverse'`, `'omitnan'`/`'includenan'`.
/// @param outs Output slots (`1` for values, `2` for `[values, indices]`).
/// @param mr Memory resource.
void cummax(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Option-aware cumulative minimum (`[Y, I] = cummin(x, ...)`).
/// @param x Input array.
/// @param opts Optional `dim`, `'forward'`/`'reverse'`, `'omitnan'`/`'includenan'`.
/// @param outs Output slots (`1` for values, `2` for `[values, indices]`).
/// @param mr Memory resource.
void cummin(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Option-aware discrete differences (`diff(x, n, dim)`).
/// @param x Input array.
/// @param opts Optional `[n, dim]`.
/// @param mr Memory resource.
/// @return Difference array.
[[nodiscard]] Value diff(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

// ── Grid Vectors & Storage Conversion ───────────────────────────────────────

/// @brief Generates linearly spaced row vector (`linspace(d1, d2)` / `linspace(d1, d2, n)`).
/// @param d1 Start scalar value.
/// @param d2 End scalar value.
/// @param n Optional point count (default 100 when unset).
/// @param mr Memory resource.
/// @return Row vector of linearly spaced points.
[[nodiscard]] Value linspace(const Value &d1, const Value &d2, const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generates logarithmically spaced row vector (`logspace(d1, d2)` / `logspace(d1, d2, n)`).
/// @param d1 Start exponent scalar.
/// @param d2 End exponent scalar (or `pi` for `10^d1 .. pi`).
/// @param n Optional point count (default 50 when unset).
/// @param mr Memory resource.
/// @return Row vector of logarithmically spaced points.
[[nodiscard]] Value logspace(const Value &d1, const Value &d2, const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Converts sparse storage to full dense representation (`full(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Dense array.
[[nodiscard]] Value full(const Value &x, keel::Allocator *mr = nullptr);

// ── Random Number Generation ────────────────────────────────────────────────

/// @brief Uniformly distributed pseudorandom numbers (`rand(...)`).
/// @param opts Optional leading `RandStream` object, legacy state/seed flags, size arguments, and type name.
/// @param rng Session RNG context used when no `RandStream` object is passed.
/// @param mr Memory resource.
/// @return Array of uniform pseudorandom values (or queried RNG state/seed).
[[nodiscard]] Value rand(keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr = nullptr);

/// @brief Normally distributed pseudorandom numbers (`randn(...)`).
/// @param opts Optional leading `RandStream` object, legacy state/seed flags, size arguments, and type name.
/// @param rng Session RNG context used when no `RandStream` object is passed.
/// @param mr Memory resource.
/// @return Array of standard normal pseudorandom values (or queried RNG state/seed).
[[nodiscard]] Value randn(keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr = nullptr);

/// @brief Uniformly distributed pseudorandom integers (`randi(...)`).
/// @param opts Optional leading `RandStream` object, upper bound or `[imin, imax]`, size arguments, and type name.
/// @param rng Session RNG context used when no `RandStream` object is passed.
/// @param mr Memory resource.
/// @return Array of pseudorandom integers.
[[nodiscard]] Value randi(keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr = nullptr);

/// @brief Random permutation of integers (`randperm(n[, k])`).
/// @param opts Optional leading `RandStream` object, integer `n`, and optional selection count `k`.
/// @param rng Session RNG context used when no `RandStream` object is passed.
/// @param mr Memory resource.
/// @return Row vector of permuted integers `1..n`.
[[nodiscard]] Value randperm(keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr = nullptr);

/// @brief Control random number generator seed and state (`rng(...)`).
/// @param opts Optional seed, `'default'`, `'shuffle'`, generator name, or state struct.
/// @param rng Session RNG context.
/// @param outs Output slot (`0` to skip state snapshot, `1` to return previous state struct).
/// @param mr Memory resource.
void rng(keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @}
} // namespace numkit::builtin
