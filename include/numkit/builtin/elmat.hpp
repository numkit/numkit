// src/builtin/include/numkit/builtin/elmat.hpp
//
// Pure C++ Elementary matrices and array manipulation functions (reference-engine parity).
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/array.h>
#include <keel/tuple.h>
#include <numkit/value/value.hpp>

namespace numkit {
class PluginContext;
namespace sys {
class RngContext;
} // namespace sys
} // namespace numkit

namespace numkit::builtin {

/// @addtogroup group_ops
/// @{


/// @file
/// @ingroup group_ops
/// @brief Elementary matrices and array manipulation functions (reference-engine parity).
///
/// Provides a clean, engine-free C++ API for generating elementary matrices,
/// reshaping, reordering, padding, splitting, and multidimensional array manipulations.

// ── Multi-value Return Types ───────────────────────────────────────────────

/// @brief Result of 2D grid generation via meshgrid/ndgrid.
using Meshgrid2D = keel::Tuple<Value, Value>;

/// @brief Result of 3D grid generation via meshgrid/ndgrid.
using Meshgrid3D = keel::Tuple<Value, Value, Value>;

// ── Array Creation ──────────────────────────────────────────────────────────

/// @brief Creates an array filled with zeros.
/// @param dims Dimensions of the target matrix or N-D array.
/// @param dtype Data type of elements (default: ValueType::DOUBLE).
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Array filled with zeros of the requested shape and type.
/// @code
/// auto Z = numkit::builtin::zeros({3, 3});
/// @endcode
/// @see ones, eye
[[nodiscard]] Value zeros(keel::ArrayRef<keel::usize> dims, ValueType dtype = ValueType::DOUBLE, keel::Allocator *mr = nullptr);

/// @brief Creates a 2D matrix of zeros.
/// @param rows Number of rows.
/// @param cols Number of columns.
/// @param dtype Data type (default: ValueType::DOUBLE).
/// @param mr Memory resource.
/// @return `rows x cols` matrix of zeros.
[[nodiscard]] Value zeros(keel::usize rows, keel::usize cols, ValueType dtype = ValueType::DOUBLE, keel::Allocator *mr = nullptr);

/// @brief Creates an array filled with ones.
/// @param dims Dimensions of the target matrix or N-D array.
/// @param dtype Data type of elements (default: ValueType::DOUBLE).
/// @param mr Memory resource.
/// @return Array filled with ones of the requested shape and type.
/// @see zeros, eye
[[nodiscard]] Value ones(keel::ArrayRef<keel::usize> dims, ValueType dtype = ValueType::DOUBLE, keel::Allocator *mr = nullptr);

/// @brief Creates a 2D matrix of ones.
/// @param rows Number of rows.
/// @param cols Number of columns.
/// @param dtype Data type (default: ValueType::DOUBLE).
/// @param mr Memory resource.
/// @return `rows x cols` matrix of ones.
[[nodiscard]] Value ones(keel::usize rows, keel::usize cols, ValueType dtype = ValueType::DOUBLE, keel::Allocator *mr = nullptr);

/// @brief Creates an identity matrix of size `n x n` (`eye(n)`).
/// @param n Order of the identity matrix.
/// @param mr Memory resource.
/// @return `n x n` identity matrix.
[[nodiscard]] Value eye(keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Creates an identity matrix of size `m x n` (`eye(m, n)`).
/// @param m Row count.
/// @param n Column count.
/// @param mr Memory resource.
/// @return `m x n` identity matrix.
[[nodiscard]] Value eye(keel::usize m, keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Creates an identity matrix of size `n x n` with specified data type (`eye(n, dtype)`).
/// @param n Order of the identity matrix.
/// @param dtype Data type (e.g. ValueType::SINGLE, ValueType::INT32).
/// @param mr Memory resource.
/// @return `n x n` typed identity matrix.
[[nodiscard]] Value eye(keel::usize n, ValueType dtype, keel::Allocator *mr = nullptr);

/// @brief Creates an identity matrix of size `m x n` with specified data type (`eye(m, n, dtype)`).
/// @param m Row count.
/// @param n Column count.
/// @param dtype Data type.
/// @param mr Memory resource.
/// @return `m x n` typed identity matrix.
[[nodiscard]] Value eye(keel::usize m, keel::usize n, ValueType dtype, keel::Allocator *mr = nullptr);

/// @brief Returns array dimensions as a row vector (`size(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return `1 x D` vector of dimension lengths.
[[nodiscard]] Value size(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Returns length of specified dimension (`size(x, dim)`).
/// @param x Input array.
/// @param dim 1-based dimension index.
/// @param mr Memory resource.
/// @return Dimension length scalar.
[[nodiscard]] Value size(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Length of largest array dimension (`length(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Largest dimension length.
[[nodiscard]] Value length(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Number of array elements (`numel(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Total number of elements.
[[nodiscard]] Value numel(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Number of array dimensions (`ndims(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Dimension count (>= 2).
[[nodiscard]] Value ndims(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Page-wise transpose of N-D array (`pagetranspose(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Array with first two dimensions transposed per page.
[[nodiscard]] Value pagetranspose(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Page-wise complex conjugate transpose of N-D array (`pagectranspose(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Array with first two dimensions conjugate transposed per page.
[[nodiscard]] Value pagectranspose(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Generates peaks example surface function matrix (`peaks(n)`).
/// @param n Order of the square matrix (default: 49).
/// @param mr Memory resource.
/// @return `n x n` peaks matrix.
[[nodiscard]] Value peaks(keel::usize n = 49, keel::Allocator *mr = nullptr);

/// @brief Generates linearly spaced vector between `a` and `b`.
/// @param a Start point.
/// @param b End point.
/// @param n Number of points (default: 100).
/// @param mr Memory resource.
/// @return Row vector of `n` evenly spaced points.
/// @see logspace
[[nodiscard]] Value linspace(keel::f64 a, keel::f64 b, keel::usize n = 100, keel::Allocator *mr = nullptr);

/// @brief Generates logarithmically spaced vector between `10^a` and `10^b`.
/// @param a Exponent for start point (`10^a`).
/// @param b Exponent for end point (`10^b` or `pi` if `b == pi`).
/// @param n Number of points (default: 50).
/// @param mr Memory resource.
/// @return Row vector of `n` logarithmically spaced points.
/// @see linspace
[[nodiscard]] Value logspace(keel::f64 a, keel::f64 b, keel::usize n = 50, keel::Allocator *mr = nullptr);

/// @brief Creates an n-by-n magic square.
/// @param n Order of the magic square (n >= 3).
/// @param mr Memory resource.
/// @return `n x n` magic square matrix.
[[nodiscard]] Value magic(keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Creates a Hilbert matrix of order `n`.
/// @param n Order of the Hilbert matrix.
/// @param mr Memory resource.
/// @return `n x n` matrix where `H(i,j) = 1 / (i + j - 1)`.
/// @see invhilb
[[nodiscard]] Value hilb(keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Creates an exact inverse Hilbert matrix of order `n`.
/// @param n Order of the matrix (n <= 14).
/// @param mr Memory resource.
/// @return `n x n` integer inverse Hilbert matrix.
/// @see hilb
[[nodiscard]] Value invhilb(keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Creates a Pascal matrix of order `n`.
/// @param n Order of the matrix.
/// @param mr Memory resource.
/// @return `n x n` symmetric Pascal matrix.
[[nodiscard]] Value pascal(keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Creates a Pascal matrix with form selector `k` (`pascal(n, k)`).
/// @param n Order of the matrix.
/// @param k Form selector (0=symmetric, 1=lower triangular, 2=upper triangular Cholesky factor).
/// @param mr Memory resource.
/// @return `n x n` Pascal matrix.
[[nodiscard]] Value pascal(keel::usize n, keel::i32 k, keel::Allocator *mr = nullptr);

/// @brief Creates a Toeplitz matrix.
/// @param c First column vector.
/// @param r First row vector (optional, defaults to `c`).
/// @param mr Memory resource.
/// @return Toeplitz matrix formed from `c` and `r`.
[[nodiscard]] Value toeplitz(const Value &c, const Value &r = Value(), keel::Allocator *mr = nullptr);

/// @brief Creates a Vandermonde matrix.
/// @param v Input vector of points.
/// @param mr Memory resource.
/// @return Vandermonde matrix whose columns are powers of `v`.
[[nodiscard]] Value vander(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Creates a Wilkinson eigenvalue test matrix.
/// @param n Order of the matrix (must be odd).
/// @param mr Memory resource.
/// @return `n x n` tridiagonal Wilkinson matrix.
[[nodiscard]] Value wilkinson(keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Generates Rosser's test matrix (8x8 symmetric with exact eigenvalues).
/// @param mr Memory resource.
/// @return 8x8 Rosser matrix.
[[nodiscard]] Value rosser(keel::Allocator *mr = nullptr);

/// @brief Creates a Hadamard matrix of order `n`.
/// @param n Order of the matrix (1, 2, or a multiple of 4).
/// @param mr Memory resource.
/// @return `n x n` Hadamard matrix.
[[nodiscard]] Value hadamard(keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Creates a Hankel matrix.
/// @param c First column vector.
/// @param r Last row vector (optional, elements beyond `c` default to zero).
/// @param mr Memory resource.
/// @return Hankel matrix.
[[nodiscard]] Value hankel(const Value &c, const Value &r = Value(), keel::Allocator *mr = nullptr);

/// @brief Creates companion matrix of polynomial coefficients (`compan(p)`).
/// @param p Polynomial coefficients vector.
/// @param mr Memory resource.
/// @return Companion matrix.
[[nodiscard]] Value compan(const Value &p, keel::Allocator *mr = nullptr);

/// @brief 3-D surface mesh grid coordinate triple.
struct Surface3 {
    Value X;  ///< X coordinates
    Value Y;  ///< Y coordinates
    Value Z;  ///< Z coordinates
};

/// @brief Generates 3-D unit sphere surface coordinates (`[X,Y,Z] = sphere(n)`).
/// @param n Number of facets (default: 20).
/// @param mr Memory resource.
/// @return Surface3 struct.
Surface3 sphere(keel::usize n = 20, keel::Allocator *mr = nullptr);

/// @brief Generates 3-D cylinder surface coordinates (`[X,Y,Z] = cylinder(R, n)`).
/// @param R Profile curve radius vector.
/// @param n Number of points around circumference (default: 20).
/// @param mr Memory resource.
/// @return Surface3 struct.
Surface3 cylinder(const Value &R, keel::usize n = 20, keel::Allocator *mr = nullptr);

/// @brief Generates 3-D ellipsoid surface coordinates (`[X,Y,Z] = ellipsoid(xc,yc,zc,xr,yr,zr,n)`).
/// @param xc Center x-coordinate.
/// @param yc Center y-coordinate.
/// @param zc Center z-coordinate.
/// @param xr Semi-axis length x.
/// @param yr Semi-axis length y.
/// @param zr Semi-axis length z.
/// @param n Number of facets (default: 20).
/// @param mr Memory resource.
/// @return Surface3 struct.
Surface3 ellipsoid(keel::f64 xc, keel::f64 yc, keel::f64 zc, keel::f64 xr, keel::f64 yr, keel::f64 zr, keel::usize n = 20, keel::Allocator *mr = nullptr);

/// @brief 2-D meshgrid (`[X, Y] = meshgrid(x, y)`).
/// @param x x-axis grid coordinates.
/// @param y y-axis grid coordinates.
/// @param mr Memory resource.
/// @return `(X, Y)` grid pair of size `numel(y) x numel(x)`.
Meshgrid2D meshgrid(const Value &x, const Value &y, keel::Allocator *mr = nullptr);

/// @brief 2-D symmetric meshgrid (`[X, Y] = meshgrid(x)`).
/// @param x Grid coordinates for both axes.
/// @param mr Memory resource.
/// @return `(X, Y)` grid pair.
Meshgrid2D meshgrid(const Value &x, keel::Allocator *mr = nullptr);

/// @brief 3-D meshgrid (`[X, Y, Z] = meshgrid(x, y, z)`).
/// @param x x-axis grid.
/// @param y y-axis grid.
/// @param z z-axis grid.
/// @param mr Memory resource.
/// @return `(X, Y, Z)` grid triple of size `numel(y) x numel(x) x numel(z)`.
Meshgrid3D meshgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr = nullptr);

/// @brief 2-D N-D grid (`[X, Y] = ndgrid(x, y)`).
/// @param x First-axis grid.
/// @param y Second-axis grid.
/// @param mr Memory resource.
/// @return `(X, Y)` grid pair of size `numel(x) x numel(y)`.
Meshgrid2D ndgrid(const Value &x, const Value &y, keel::Allocator *mr = nullptr);

/// @brief 3-D N-D grid (`[X, Y, Z] = ndgrid(x, y, z)`).
/// @param x First-axis grid.
/// @param y Second-axis grid.
/// @param z Third-axis grid.
/// @param mr Memory resource.
/// @return `(X, Y, Z)` grid triple of size `numel(x) x numel(y) x numel(z)`.
Meshgrid3D ndgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr = nullptr);

// ── Array Manipulation & Reshaping ──────────────────────────────────────────

/// @brief Replicates and tiles an array.
/// @param x Input array.
/// @param reps Repetition factors along each dimension.
/// @param mr Memory resource.
/// @return Tiled array.
/// @see repelem, reshape
[[nodiscard]] Value repmat(const Value &x, keel::ArrayRef<keel::usize> reps, keel::Allocator *mr = nullptr);

/// @brief 2D convenience overload for repmat.
/// @param x Input array.
/// @param r Row repetition factor.
/// @param c Column repetition factor.
/// @param mr Memory resource.
/// @return 2-D tiled array.
[[nodiscard]] Value repmat(const Value &x, keel::usize r, keel::usize c, keel::Allocator *mr = nullptr);

/// @brief 3D convenience overload for repmat (`repmat(x, r, c, p)`).
/// @param x Input array.
/// @param r Row repetition factor.
/// @param c Column repetition factor.
/// @param p Page repetition factor.
/// @param mr Memory resource.
/// @return 3-D tiled array.
[[nodiscard]] Value repmat(const Value &x, keel::usize r, keel::usize c, keel::usize p, keel::Allocator *mr = nullptr);

/// @brief N-D array tiling overload for repmat.
/// @param x Input array.
/// @param tiles Span of repetition counts.
/// @param mr Memory resource.
/// @return N-D tiled array.
/// @return Tiled array.
[[nodiscard]] Value repmatND(const Value &x, keel::ArrayRef<keel::usize> tiles, keel::Allocator *mr = nullptr);

/// @brief Repeats elements of an array.
/// @param x Input array.
/// @param reps Repetition factors per dimension.
/// @param mr Memory resource.
/// @return Array with repeated elements.
[[nodiscard]] Value repelem(const Value &x, keel::ArrayRef<keel::usize> reps, keel::Allocator *mr = nullptr);

/// @brief Reshapes array to new dimensions with the same total number of elements.
/// @param x Input array.
/// @param newDims Target shape.
/// @param mr Memory resource.
/// @return Reshaped array (shares buffer COW when possible).
[[nodiscard]] Value reshape(const Value &x, keel::ArrayRef<keel::usize> newDims, keel::Allocator *mr = nullptr);

/// @brief Reshapes array with explicit rows, cols, and optional pages.
/// @param x Input array.
/// @param rows Target row count.
/// @param cols Target column count.
/// @param pages Target page count (0 for 2-D).
/// @param mr Memory resource.
/// @return Reshaped array.
[[nodiscard]] Value reshape(const Value &x, keel::usize rows, keel::usize cols, keel::usize pages = 0, keel::Allocator *mr = nullptr);

/// @brief Extracts diagonal or builds a diagonal matrix.
/// @param x Vector or matrix.
/// @param k Diagonal offset (0=main, >0=above, <0=below).
/// @param mr Memory resource.
/// @return Diagonal vector or diagonal matrix.
/// @see blkdiag
[[nodiscard]] Value diag(const Value &x, keel::i32 k = 0, keel::Allocator *mr = nullptr);

/// @brief Constructs a block diagonal matrix from input matrices.
/// @param matrices List of matrices to place on the diagonal.
/// @param mr Memory resource.
/// @return Block diagonal matrix.
[[nodiscard]] Value blkdiag(keel::ArrayRef<Value> matrices, keel::Allocator *mr = nullptr);

/// @brief Concatenates arrays along dimension `dim`.
/// @param dim 1-based dimension (1=rows, 2=cols, 3=pages, etc.).
/// @param arrays List of arrays to concatenate.
/// @param mr Memory resource.
/// @return Concatenated array.
[[nodiscard]] Value cat(keel::i32 dim, keel::ArrayRef<Value> arrays, keel::Allocator *mr = nullptr);

/// @brief Concatenates arrays horizontally (along columns, dim 2).
/// @param arrays List of arrays.
/// @param mr Memory resource.
/// @return Horizontally concatenated array.
[[nodiscard]] Value horzcat(keel::ArrayRef<Value> arrays, keel::Allocator *mr = nullptr);

/// @brief Concatenates arrays vertically (along rows, dim 1).
/// @param arrays List of arrays.
/// @param mr Memory resource.
/// @return Vertically concatenated array.
[[nodiscard]] Value vertcat(keel::ArrayRef<Value> arrays, keel::Allocator *mr = nullptr);

/// @brief Rotates a 2D matrix by 90 degrees counterclockwise `k` times.
/// @param x Input 2D matrix.
/// @param k Number of 90-degree rotations (default: 1).
/// @param mr Memory resource.
/// @return Rotated matrix.
[[nodiscard]] Value rot90(const Value &x, keel::i32 k = 1, keel::Allocator *mr = nullptr);

/// @brief Flips matrix left-to-right (along columns).
/// @param x Input 2D matrix.
/// @param mr Memory resource.
/// @return Flipped matrix.
[[nodiscard]] Value fliplr(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Flips matrix up-to-down (along rows).
/// @param x Input 2D matrix.
/// @param mr Memory resource.
/// @return Flipped matrix.
[[nodiscard]] Value flipud(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Reverses the order of elements along specified dimension.
/// @param x Input array.
/// @param dim Dimension to flip along (0 = first non-singleton dimension).
/// @param mr Memory resource.
/// @return Flipped array.
[[nodiscard]] Value flip(const Value &x, keel::i32 dim = 0, keel::Allocator *mr = nullptr);

/// @brief Circularly shifts elements of 1-D vector or along first non-singleton dimension (`circshift(x, k)`).
/// @param x Input array.
/// @param k Shift amount.
/// @param mr Memory resource.
/// @return Circularly shifted array.
[[nodiscard]] Value circshift(const Value &x, keel::i64 k, keel::Allocator *mr = nullptr);

/// @brief Circularly shifts elements of 2-D matrix along rows and columns (`circshift(x, [kRow, kCol])`).
/// @param x Input matrix.
/// @param kRow Row shift amount.
/// @param kCol Column shift amount.
/// @param mr Memory resource.
/// @return Circularly shifted matrix.
[[nodiscard]] Value circshift(const Value &x, keel::i64 kRow, keel::i64 kCol, keel::Allocator *mr = nullptr);

/// @brief Circularly shifts elements of array by shift vector (`circshift(x, shifts)`).
/// @param x Input array.
/// @param shifts Span of shift amounts per dimension.
/// @param mr Memory resource.
/// @return Circularly shifted array.
[[nodiscard]] Value circshift(const Value &x, keel::ArrayRef<keel::i64> shifts, keel::Allocator *mr = nullptr);

/// @brief Circularly shifts elements of N-D array.
/// @param x Input array.
/// @param shifts Span of shift amounts.
/// @param mr Memory resource.
/// @return Circularly shifted array.
[[nodiscard]] Value circshiftND(const Value &x, keel::ArrayRef<keel::i64> shifts, keel::Allocator *mr = nullptr);

/// @brief Repeats elements of array uniformly (`repelem(x, n)`).
/// @param x Input array.
/// @param n Repetition count per element.
/// @param mr Memory resource.
/// @return Array with repeated elements.
[[nodiscard]] Value repelem(const Value &x, keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Repeats elements along rows and columns (`repelem(x, m, n)`).
/// @param x Input matrix.
/// @param m Row repetition factor.
/// @param n Column repetition factor.
/// @param mr Memory resource.
/// @return Expanded matrix.
[[nodiscard]] Value repelem(const Value &x, keel::usize m, keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Repeats elements with variable counts per element (`repelem(x, counts)`).
/// @param x Input vector.
/// @param counts Repetition counts vector.
/// @param mr Memory resource.
/// @return Expanded vector.
[[nodiscard]] Value repelem(const Value &x, const Value &counts, keel::Allocator *mr = nullptr);

/// @brief Repeats elements along rows and columns with separate count vectors (`repelem(x, rCounts, cCounts)`).
/// @param x Input matrix.
/// @param rCounts Row repeat counts vector.
/// @param cCounts Column repeat counts vector.
/// @param mr Memory resource.
/// @return Expanded matrix.
[[nodiscard]] Value repelem(const Value &x, const Value &rCounts, const Value &cCounts, keel::Allocator *mr = nullptr);

/// @brief Permutes dimensions of an N-D array (`permute(x, order)`).
/// @param x Input array.
/// @param order Dimension permutation order vector (1-based).
/// @param mr Memory resource.
/// @return Permuted array.
/// @see ipermute
[[nodiscard]] Value permute(const Value &x, keel::ArrayRef<keel::i32> order, keel::Allocator *mr = nullptr);

/// @brief Permutes dimensions of an N-D array using keel::usize order vector.
/// @param x Input array.
/// @param order 1-based dimension indices.
/// @param mr Memory resource.
/// @return Permuted array.
[[nodiscard]] Value permute(const Value &x, keel::ArrayRef<keel::usize> order, keel::Allocator *mr = nullptr);

/// @brief Inverse permutes dimensions of an N-D array.
/// @param x Input array.
/// @param order Ordering of dimensions used in previous `permute` call.
/// @param mr Memory resource.
/// @return Array with dimensions restored.
[[nodiscard]] Value ipermute(const Value &x, keel::ArrayRef<keel::i32> order, keel::Allocator *mr = nullptr);

/// @brief Inverse permutes dimensions of an N-D array using keel::usize order vector.
/// @param x Input array.
/// @param order Ordering of dimensions.
/// @param mr Memory resource.
/// @return Array with dimensions restored.
[[nodiscard]] Value ipermute(const Value &x, keel::ArrayRef<keel::usize> order, keel::Allocator *mr = nullptr);

/// @brief Result of automatic dimension shift (`shiftdim(x)`).
struct ShiftDimAuto {
    Value v;          ///< Shifted array
    keel::i32 dropped = 0;  ///< Number of leading singleton dimensions removed
};

/// @brief Shifts dimensions of array by `n` steps (`shiftdim(x, n)`).
/// @param x Input array.
/// @param n Number of shifts (positive shifts left, negative shifts right / adds singletons).
/// @param mr Memory resource.
/// @return Shifted array.
/// @see shiftdimAuto, squeeze
[[nodiscard]] Value shiftdim(const Value &x, keel::i32 n = 0, keel::Allocator *mr = nullptr);

/// @brief Automatically shifts out leading singleton dimensions (`shiftdim(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return ShiftDimAuto struct with shifted array and number of dropped dimensions.
ShiftDimAuto shiftdimAuto(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Removes singleton dimensions from an array.
/// @param x Input array.
/// @param mr Memory resource.
/// @return Squeezed array.
[[nodiscard]] Value squeeze(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Returns the top `k` rows or elements of an array.
/// @param x Input array.
/// @param k Number of rows/elements (default: 8).
/// @param mr Memory resource.
/// @return Subarray containing top elements.
/// @see tail
[[nodiscard]] Value head(const Value &x, keel::usize k = 8, keel::Allocator *mr = nullptr);

/// @brief Returns the bottom `k` rows or elements of an array.
/// @param x Input array.
/// @param k Number of rows/elements (default: 8).
/// @param mr Memory resource.
/// @return Subarray containing bottom elements.
/// @see head
[[nodiscard]] Value tail(const Value &x, keel::usize k = 8, keel::Allocator *mr = nullptr);

/// @brief Pads data array to specified length with zeros (`paddata(x, len)`).
/// @param x Input array.
/// @param len Target length.
/// @param mr Memory resource.
/// @return Padded array.
/// @see trimdata
[[nodiscard]] Value paddata(const Value &x, keel::usize len, keel::Allocator *mr = nullptr);

/// @brief Pads data array to length along dimension (`paddata(x, len, dim, side)`).
/// @param x Input array.
/// @param len Target length.
/// @param dim Operating dimension.
/// @param side Direction (`"left"`, `"right"`).
/// @param mr Memory resource.
/// @return Padded array.
[[nodiscard]] Value paddata(const Value &x, keel::usize len, keel::i32 dim, keel::StringRef side = "right", keel::Allocator *mr = nullptr);
/// @brief Pads data array to length along dimension with explicit fill value (`paddata(x, len, dim, side, fillValue)`).
/// @param x Input array.
/// @param len Target length.
/// @param dim Operating dimension.
/// @param side Direction (`"left"`, `"right"`).
/// @param fillValue Fill scalar value.
/// @param mr Memory resource.
/// @return Padded array.
[[nodiscard]] Value paddata(const Value &x, keel::usize len, keel::i32 dim, keel::StringRef side, keel::f64 fillValue, keel::Allocator *mr = nullptr);

/// @brief Trims data array to specified length (`trimdata(x, len)`).
/// @param x Input array.
/// @param len Target length.
/// @param mr Memory resource.
/// @return Trimmed array.
/// @see paddata
[[nodiscard]] Value trimdata(const Value &x, keel::usize len, keel::Allocator *mr = nullptr);

/// @brief Trims data array along dimension (`trimdata(x, len, dim, side)`).
/// @param x Input array.
/// @param len Target length.
/// @param dim Operating dimension.
/// @param side Direction (`"left"`, `"right"`).
/// @param mr Memory resource.
/// @return Trimmed array.
[[nodiscard]] Value trimdata(const Value &x, keel::usize len, keel::i32 dim, keel::StringRef side = "right", keel::Allocator *mr = nullptr);

/// @brief Resizes 1-D vector to length `n` by padding or trimming (`resize(v, n)`).
/// @param v Input vector.
/// @param n Target length.
/// @param mr Memory resource.
/// @return Resized vector.
[[nodiscard]] Value resize(const Value &v, keel::usize n, keel::Allocator *mr = nullptr);
/// @brief Resizes vector along dimension with direction and fill value (`resize(v, n, dim, side, fillValue)`).
/// @param v Input array.
/// @param n Target length.
/// @param dim Operating dimension.
/// @param side Direction (`"left"`, `"right"`).
/// @param fillValue Fill scalar value.
/// @param mr Memory resource.
/// @return Resized array.
[[nodiscard]] Value resize(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::f64 fillValue = 0.0, keel::Allocator *mr = nullptr);

/// @brief Converts subscript indices to linear index (`sub2ind(siz, i, j, ...)`).
/// @param siz Array size vector.
/// @param subs Subscript index values.
/// @param mr Memory resource.
/// @return Linear index array.
/// @see ind2sub
[[nodiscard]] Value sub2ind(const Value &siz, keel::ArrayRef<Value> subs, keel::Allocator *mr = nullptr);

/// @brief Converts linear indices to subscript indices (`[I1, I2, ...] = ind2sub(siz, ind)`).
/// @param siz Array size vector.
/// @param ind Linear index array.
/// @param nout Number of subscript outputs requested.
/// @param mr Memory resource.
/// @return Vector of subscript arrays.
/// @see sub2ind
keel::Array<Value> ind2sub(const Value &siz, const Value &ind, keel::usize nout = 0, keel::Allocator *mr = nullptr);

/// @brief Applies element-wise binary operator with singleton expansion (broadcasting).
/// @param op Binary operator name (e.g. "plus", "times", "rdivide", "power").
/// @param a First array operand.
/// @param b Second array operand.
/// @param mr Memory resource.
/// @return Broadcasted result array.
[[nodiscard]] Value bsxfun(keel::StringRef op, const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Extracts lower triangular part of a matrix.
/// @param x Input matrix.
/// @param k Diagonal offset (0=main, >0=above, <0=below).
/// @param mr Memory resource.
/// @return Lower triangular matrix.
/// @see triu
[[nodiscard]] Value tril(const Value &x, keel::i32 k = 0, keel::Allocator *mr = nullptr);

/// @brief Extracts upper triangular part of a matrix.
/// @param x Input matrix.
/// @param k Diagonal offset (0=main, >0=above, <0=below).
/// @param mr Memory resource.
/// @return Upper triangular matrix.
/// @see tril
[[nodiscard]] Value triu(const Value &x, keel::i32 k = 0, keel::Allocator *mr = nullptr);

/// @brief Placement policy for NaN elements during sorting.
enum class NanPlace {
    Auto,   ///< Put NaNs at the end
    First,  ///< Put NaNs at the beginning
    Last    ///< Put NaNs at the end
};

/// @brief Sorts array elements in ascending or descending order without allocating sort indices (`B = sort(x, ...)`).
/// @param x Input array.
/// @param dim Operating dimension (0 for first non-singleton).
/// @param descend True for descending order.
/// @param nanPlace NaN positioning rule.
/// @param mr Memory resource.
/// @return Sorted array.
[[nodiscard]] Value sortValues(const Value &x, keel::i32 dim = 0, bool descend = false, NanPlace nanPlace = NanPlace::Auto, keel::Allocator *mr = nullptr);

/// @brief Sorts array elements in ascending or descending order (`[B, I] = sort(x, dim, direction)`).
/// @param x Input array.
/// @param dim Operating dimension (0 for first non-singleton).
/// @param descend True for descending order.
/// @param nanPlace NaN positioning rule.
/// @param mr Memory resource.
/// @return Tuple containing `{sorted_values, sort_indices}`.
/// @see sortrows, issorted
keel::Tuple<Value, Value> sort(const Value &x, keel::i32 dim = 0, bool descend = false, NanPlace nanPlace = NanPlace::Auto, keel::Allocator *mr = nullptr);

/// @brief Sorts rows of 2-D matrix in ascending order (`[B, I] = sortrows(x)`).
/// @param x Input 2-D matrix.
/// @param mr Memory resource.
/// @return Tuple containing `{sorted_matrix, sort_indices}`.
/// @see sort
keel::Tuple<Value, Value> sortrows(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Sorts rows of 2-D matrix based on specified columns (`[B, I] = sortrows(x, cols)`).
/// @param x Input 2-D matrix.
/// @param cols 1-based column indices.
/// @param mr Memory resource.
/// @return Tuple containing `{sorted_matrix, sort_indices}`.
keel::Tuple<Value, Value> sortrows(const Value &x, keel::ArrayRef<keel::i32> cols, keel::Allocator *mr = nullptr);

/// @brief Sorts rows based on columns and directions (`[B, I] = sortrows(x, cols, direction)`).
/// @param x Input 2-D matrix.
/// @param cols Column indices.
/// @param desc Descending flags per column.
/// @param mr Memory resource.
/// @return Tuple containing `{sorted_matrix, sort_indices}`.
keel::Tuple<Value, Value> sortrows(const Value &x, keel::ArrayRef<keel::i32> cols, keel::ArrayRef<bool> desc, keel::Allocator *mr = nullptr);

/// @brief Tests if array is sorted (`issorted(x, dim, direction)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param descend True if checking for descending order.
/// @param mr Memory resource.
/// @return Logical true if array is sorted.
[[nodiscard]] Value issorted(const Value &x, keel::i32 dim = 0, bool descend = false, keel::Allocator *mr = nullptr);

/// @brief Tests if rows of 2-D matrix are sorted based on columns and directions (`issortedrows(x, cols, desc)`).
/// @param x Input matrix.
/// @param cols Column indices.
/// @param desc Descending flags.
/// @param mr Memory resource.
/// @return Logical true if rows are sorted.
[[nodiscard]] Value issortedrows(const Value &x, keel::ArrayRef<keel::i32> cols, keel::ArrayRef<bool> desc = {}, keel::Allocator *mr = nullptr);

/// @brief Finds the top `k` sorted rows of a matrix (`[B, I] = topkrows(x, k, cols, desc)`).
/// @param x Input matrix.
/// @param k Number of rows to return.
/// @param cols Column indices.
/// @param desc Descending flags.
/// @param mr Memory resource.
/// @return Tuple containing `{top_k_rows, indices}`.
keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols = {}, keel::ArrayRef<bool> desc = {}, keel::Allocator *mr = nullptr);

/// @brief Finds the top `k` sorted rows of a real or complex matrix with comparison method (`[B, I] = topkrows(...)`).
/// @param x Input 2-D matrix.
/// @param k Number of rows to return.
/// @param cols 1-based column indices.
/// @param desc Descending flags per column.
/// @param comparisonMethod Comparison mode (`"auto"`, `"real"`, or `"abs"`).
/// @param mr Memory resource.
/// @return Tuple containing `{top_k_rows, indices}`.
keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols, keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod, keel::Allocator *mr = nullptr);

/// @brief Finds the top `k` sorted rows without allocating row indices (`B = topkrows(...)`).
/// @param x Input 2-D matrix.
/// @param k Number of rows to return.
/// @param cols 1-based column indices.
/// @param desc Descending flags per column.
/// @param comparisonMethod Comparison mode (`"auto"`, `"real"`, or `"abs"`).
/// @param mr Memory resource.
/// @return Matrix of top `k` rows preserving input element class.
[[nodiscard]] Value topkrowsValues(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols = {}, keel::ArrayRef<bool> desc = {}, keel::StringRef comparisonMethod = "auto", keel::Allocator *mr = nullptr);

/// @brief Finds indices of non-zero array elements (`find(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return 1-based linear indices of non-zero elements.
/// @see nnz, nonzeros
[[nodiscard]] Value find(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Finds up to `k` linear indices of non-zero elements (`find(x, k, direction)`).
/// @param x Input array.
/// @param k Maximum number of non-zeros to return (0 returns all non-zeros).
/// @param fromLast True to select the last `k` non-zeros (`'last'`), false for `'first'`.
/// @param mr Memory resource.
/// @return 1-based linear indices of non-zero elements.
/// @see nnz, nonzeros
[[nodiscard]] Value find(const Value &x, keel::usize k, bool fromLast = false, keel::Allocator *mr = nullptr);

/// @brief Finds non-zero subscripts and values (`[r, c, v] = find(x, k, direction)`).
/// @param x Input array.
/// @param k Maximum number of non-zeros to return (0 returns all non-zeros).
/// @param fromLast True to select the last `k` non-zeros (`'last'`), false for `'first'`.
/// @param outs Output slots (`1` for linear indices, `2` for `[row, col]`, `3` for `[row, col, val]`).
/// @param mr Memory resource.
/// @see nnz, nonzeros
void find(const Value &x, keel::usize k, bool fromLast, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Structured-binding companion for `find` (`auto [r, c, v] = find<3>(x)`).
/// @tparam N Number of requested outputs (`1`..`3`).
/// @param x Input array.
/// @param k Maximum number of non-zeros to return (0 returns all non-zeros).
/// @param fromLast True to select the last `k` non-zeros (`'last'`), false for `'first'`.
/// @param mr Memory resource.
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> find(const Value &x, keel::usize k = 0, bool fromLast = false, keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    find(x, k, fromLast, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief Number of non-zero matrix elements (`nnz(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Count of non-zero elements.
/// @see nonzeros, find
[[nodiscard]] Value nnz(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Non-zero elements of matrix as column vector (`nonzeros(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Column vector of non-zero values.
/// @see nnz, find
[[nodiscard]] Value nonzeros(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Logical exclusive OR of two arrays (`xor(a, b)`).
/// @param a First array.
/// @param b Second array.
/// @param mr Memory resource.
/// @return Logical array where true indicates either `a` or `b` is nonzero, but not both.
[[nodiscard]] Value xorOf(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

// ── Value-Level Builtin Entrypoints ─────────────────────────────────────────

[[nodiscard]] Value zeros(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value ones(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value eye(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value trueArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value falseArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value nanArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value infArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value rands(keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr = nullptr);
[[nodiscard]] Value colon(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value sparse(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
void spdiags(keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value ichol(const Value &A, const Value &opts = Value(), keel::Allocator *mr = nullptr);
[[nodiscard]] Value magic(const Value &n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value pascalMatrix(const Value &n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value hilb(const Value &n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value invhilb(const Value &n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value wilkinson(const Value &n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value hadamard(const Value &n, keel::Allocator *mr = nullptr);
void topkrows(const Value &x, const Value &k, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
void size(const Value &x, const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

[[nodiscard]] Value repmat(const Value &x, const Value &reps, keel::ArrayRef<Value> extraReps, keel::Allocator *mr = nullptr);
[[nodiscard]] Value rot90(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
[[nodiscard]] Value circshift(const Value &x, const Value &k, const Value &dim, keel::Allocator *mr = nullptr);
[[nodiscard]] Value tril(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
[[nodiscard]] Value triu(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
[[nodiscard]] Value flip(const Value &x, const Value &dim, keel::Allocator *mr = nullptr);
[[nodiscard]] Value paddata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value trimdata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value resize(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
void ind2sub(const Value &siz, const Value &ind, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value head(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
[[nodiscard]] Value tail(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
[[nodiscard]] Value bsxfun(const Value &fn, const Value &a, const Value &b, PluginContext *pctx, keel::Allocator *mr = nullptr);

[[nodiscard]] Value permute(const Value &x, const Value &order, keel::Allocator *mr = nullptr);
[[nodiscard]] Value ipermute(const Value &x, const Value &order, keel::Allocator *mr = nullptr);
[[nodiscard]] Value cat(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
void shiftdim(const Value &x, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

[[nodiscard]] Value reshape(const Value &x, const Value &dim1, keel::ArrayRef<Value> moreDims, keel::Allocator *mr = nullptr);
void peaks(const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
void sphere(const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
void cylinder(const Value &rOrN, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
void ellipsoid(const Value &xc, const Value &yc, const Value &zc, const Value &xr, const Value &yr, const Value &zr, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value pagemtimes(const Value &x, const Value &a1, const Value &a2, const Value &a3, keel::Allocator *mr = nullptr);
[[nodiscard]] Value diag(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
void sort(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
void sortrows(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
void find(const Value &x, const Value &k, const Value &dir, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
void meshgrid(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
void ndgrid(const Value &x0, keel::ArrayRef<Value> more, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

namespace detail {
[[nodiscard]] Value epsEntry(const Value &x, keel::Allocator *mr = nullptr);
} // namespace detail

/// @}
} // namespace numkit::builtin
