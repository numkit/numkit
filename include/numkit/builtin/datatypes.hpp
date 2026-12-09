// src/builtin/include/numkit/builtin/datatypes.hpp
//
// Pure C++ Data types: cells, structures, type predicates, conversions, limits.
#pragma once

#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

/// @addtogroup group_ops
/// @{


/// @file
/// @ingroup group_ops
/// @brief Data type construction, inspection, structures, cell arrays, and limits.
///
/// Provides a clean, engine-free C++ API for type predicates, structure manipulation,
/// cell array queries, and numeric range limits.

// ── Structure Manipulation ──────────────────────────────────────────────────

/// @brief Tests if structure contains field by string name (`isfield(s, field)`).
/// @param s Structure value.
/// @param field Field name string.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Logical true if field exists.
/// @see getfield, setfield, rmfield
[[nodiscard]] Value isfield(const Value &s, keel::StringRef field, keel::Allocator *mr = nullptr);

/// @brief Gets value of structure field by string name (`getfield(s, field)`).
/// @param s Structure value.
/// @param field Field name string.
/// @param mr Memory resource.
/// @return Value contained in structure field.
/// @see isfield, setfield, rmfield
[[nodiscard]] Value getfield(const Value &s, keel::StringRef field, keel::Allocator *mr = nullptr);

/// @brief Sets value of structure field by string name (`setfield(s, field, val)`).
/// @param s Structure value.
/// @param field Field name string.
/// @param val New field value.
/// @param mr Memory resource.
/// @return Updated structure value.
/// @see getfield, isfield, rmfield
[[nodiscard]] Value setfield(const Value &s, keel::StringRef field, const Value &val, keel::Allocator *mr = nullptr);

/// @brief Removes field from structure by string name (`rmfield(s, field)`).
/// @param s Structure value.
/// @param field Field name string to remove.
/// @param mr Memory resource.
/// @return Structure with field removed.
[[nodiscard]] Value rmfield(const Value &s, keel::StringRef field, keel::Allocator *mr = nullptr);

/// @brief Converts input array to double-precision floating point (`double(x)`).
/// @param x Input array or scalar.
/// @param mr Memory resource.
/// @return Double-precision array.
[[nodiscard]] Value toDouble(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to single-precision floating point (`single(x)`).
/// @param x Input array or scalar.
/// @param mr Memory resource.
/// @return Single-precision array.
[[nodiscard]] Value single(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to 8-bit signed integer (`int8(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return 8-bit signed integer array.
[[nodiscard]] Value int8(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to 16-bit signed integer (`int16(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return 16-bit signed integer array.
[[nodiscard]] Value int16(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to 32-bit signed integer (`int32(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return 32-bit signed integer array.
[[nodiscard]] Value int32(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to 64-bit signed integer (`int64(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return 64-bit signed integer array.
[[nodiscard]] Value int64(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to 8-bit unsigned integer (`uint8(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return 8-bit unsigned integer array.
[[nodiscard]] Value uint8(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to 16-bit unsigned integer (`uint16(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return 16-bit unsigned integer array.
[[nodiscard]] Value uint16(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to 32-bit unsigned integer (`uint32(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return 32-bit unsigned integer array.
[[nodiscard]] Value uint32(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to 64-bit unsigned integer (`uint64(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return 64-bit unsigned integer array.
[[nodiscard]] Value uint64(const Value &x = Value{}, keel::Allocator *mr = nullptr);

/// @brief Converts input array to logical boolean array (`logical(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Logical array where nonzero elements become true.
[[nodiscard]] Value logical(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Converts input value to character array (`char(x)`).
/// @param x Input value.
/// @param mr Memory resource.
/// @return Character array.
[[nodiscard]] Value toChar(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Converts input value to string array (`string(x)`).
/// @param x Input value.
/// @param mr Memory resource.
/// @return String array.
[[nodiscard]] Value toString(const Value &x, keel::Allocator *mr = nullptr);

// ── Type Predicates & Introspection ─────────────────────────────────────────

/// @brief Tests if input is a cell array (`iscell(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see isstruct, isnumeric
[[nodiscard]] Value iscell(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is a structure (`isstruct(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see iscell, isfield
[[nodiscard]] Value isstruct(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is numeric (double, single, integer) (`isnumeric(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see isfloat, isinteger
[[nodiscard]] Value isnumeric(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is a floating-point type (single or double) (`isfloat(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see isnumeric, isinteger
[[nodiscard]] Value isfloat(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is an integer class (`isinteger(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see isfloat, isnumeric
[[nodiscard]] Value isinteger(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is logical type (`islogical(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value islogical(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is character array (`ischar(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see isstring
[[nodiscard]] Value ischar(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is string array (`isstring(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see ischar
[[nodiscard]] Value isstring(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests array elements for NaN (`isnan(v)`).
/// @param v Input array.
/// @param mr Memory resource.
/// @return Logical array matching shape of `v`.
/// @see isinf, isfinite
[[nodiscard]] Value isnan(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests array elements for Infinity (`isinf(v)`).
/// @param v Input array.
/// @param mr Memory resource.
/// @return Logical array matching shape of `v`.
/// @see isnan, isfinite
[[nodiscard]] Value isinf(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests array elements for finiteness (`isfinite(v)`).
/// @param v Input array.
/// @param mr Memory resource.
/// @return Logical array matching shape of `v`.
/// @see isnan, isinf
[[nodiscard]] Value isfinite(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if array is empty (any dimension is 0) (`isempty(v)`).
/// @param v Input array.
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value isempty(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is a 1x1 scalar (`isscalar(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see isvector, ismatrix
[[nodiscard]] Value isscalar(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is a 1-D vector (1xN or Nx1) (`isvector(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see isrow, iscolumn, isscalar
[[nodiscard]] Value isvector(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is a 1xN row vector (`isrow(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see iscolumn, isvector
[[nodiscard]] Value isrow(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is an Nx1 column vector (`iscolumn(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see isrow, isvector
[[nodiscard]] Value iscolumn(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is a 2-D matrix (`ismatrix(v)`).
/// @param v Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
/// @see isvector, isscalar
[[nodiscard]] Value ismatrix(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Tests if input is single-precision floating point (`issingle(x)`).
/// @param x Input array or value.
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value issingle(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Tests if input is a sparse array (`issparse(x)`).
/// @param x Input value.
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value issparse(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Finds missing entries in array using default standard missing indicators (`ismissing(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Logical array where true indicates missing values (NaN, NaT, missing string/cell).
[[nodiscard]] Value ismissing(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Finds missing entries in array matching user-specified indicators (`ismissing(x, indicator)`).
/// @param x Input array.
/// @param indicator Value or cell array of values treated as missing indicators.
/// @param mr Memory resource.
/// @return Logical array matching shape of `x`.
[[nodiscard]] Value ismissing(const Value &x, const Value &indicator, keel::Allocator *mr = nullptr);

/// @brief Determines if array elements are sorted in ascending or descending order (`issorted(x, mode)`).
/// @param x Input array.
/// @param mode Sorting direction (e.g. `'ascend'`, `'descend'`).
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value issorted(const Value &x, const Value &mode = Value::Empty, keel::Allocator *mr = nullptr);

/// @brief Determines if matrix rows are sorted in ascending lexicographical order (`issortedrows(x)`).
/// @param x Input 2-D array.
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value issortedrows(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Determines if arrays are strictly identical in type, shape, and values (`isequal(a, b)`).
/// @param a First value.
/// @param b Second value.
/// @param mr Memory resource.
/// @return Logical scalar (NaNs are treated as not equal).
/// @see isequaln
[[nodiscard]] Value isequal(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Determines if all input arrays are strictly identical (`isequal(a, b, ...)`).
/// @param args Input array list (at least 2 elements).
/// @param mr Memory resource.
/// @return Logical scalar (NaNs are treated as not equal).
/// @see isequaln
[[nodiscard]] Value isequal(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Determines if arrays are equal, treating NaNs as equal (`isequaln(a, b)`).
/// @param a First value.
/// @param b Second value.
/// @param mr Memory resource.
/// @return Logical scalar (NaNs in matching positions are treated as equal).
/// @see isequal
[[nodiscard]] Value isequaln(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Determines if all input arrays are equal, treating NaNs as equal (`isequaln(a, b, ...)`).
/// @param args Input array list (at least 2 elements).
/// @param mr Memory resource.
/// @return Logical scalar (NaNs in matching positions are treated as equal).
/// @see isequal
[[nodiscard]] Value isequaln(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Tests deep structural and numerical equality of two values.
/// @param a First value.
/// @param b Second value.
/// @param nanEqual True to treat NaN elements as equal (`isequaln` semantics).
/// @param mr Memory resource for temporary scratch allocations.
/// @return True if both values have identical shape, compatible classes, and equal elements.
[[nodiscard]] bool valuesEqual(const Value &a, const Value &b, bool nanEqual = false, keel::Allocator *mr = nullptr);

// ── Type Conversion & Limits ────────────────────────────────────────────────

/// @brief Casts input array to target type name (`cast(v, targetType)`).
/// @param v Input array.
/// @param targetType Target class name (e.g. `'double'`, `'single'`, `'int32'`, `'uint8'`, `'logical'`).
/// @param mr Memory resource.
/// @return Casted array.
[[nodiscard]] Value cast(const Value &v, keel::StringRef targetType, keel::Allocator *mr = nullptr);

/// @brief Casts input array to target class name or matching prototype (`cast(v, targetOrLike, [proto])`).
/// @param v Input array.
/// @param targetOrLike Target class name text or `'like'`.
/// @param proto Prototype array when \p targetOrLike is `'like'`.
/// @param mr Memory resource.
/// @return Casted array.
[[nodiscard]] Value cast(const Value &v, const Value &targetOrLike, const Value &proto = Value{}, keel::Allocator *mr = nullptr);

/// @brief Replaces specified indicator values with standard missing values (`standardizeMissing(x, indicator)`).
/// @param x Input array.
/// @param indicator Value or array of values to convert into standard missing representation.
/// @param mr Memory resource.
/// @return Array with values replaced by NaNs / empty strings.
[[nodiscard]] Value standardizeMissing(const Value &x, const Value &indicator, keel::Allocator *mr = nullptr);

/// @brief Tests if array contains any missing entries (`anymissing(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Logical true if any element is missing.
[[nodiscard]] Value anymissing(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Tests if array has uniform element spacing (`isuniform(x)`).
/// @param x Input vector.
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value isuniform(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Returns the class name of an object or array (`class(x)`).
/// @param x Input value.
/// @param mr Memory resource.
/// @return String representing datatype class name.
[[nodiscard]] Value classOf(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Swaps byte order of array elements between little-endian and big-endian (`swapbytes(x)`).
/// @param x Input integer or floating-point array.
/// @param mr Memory resource.
/// @return Array with reversed byte order per element.
[[nodiscard]] Value swapbytes(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Reinterprets binary data between datatypes without changing underlying bytes (`typecast(x, datatype)`).
/// @param x Input numeric array.
/// @param datatype Target data type name.
/// @param mr Memory resource.
/// @return Typecasted array.
[[nodiscard]] Value typecast(const Value &x, keel::StringRef datatype, keel::Allocator *mr = nullptr);

/// @brief Reinterprets binary data between datatypes without changing underlying bytes (`typecast(x, datatype)`).
/// @param x Input numeric array.
/// @param datatype Target data type name as text Value.
/// @param mr Memory resource.
/// @return Typecasted array.
[[nodiscard]] Value typecast(const Value &x, const Value &datatype, keel::Allocator *mr = nullptr);

/// @brief True if all elements are finite numbers (`allfinite(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value allfinite(const Value &x, keel::Allocator *mr = nullptr);

/// @brief True if any array element is NaN (`anynan(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value anynan(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Distance from 1.0 to the next larger double precision number (`eps`).
/// @param mr Memory resource.
/// @return Scalar floating-point relative accuracy `2^-52`.
/// @see realmin, realmax
[[nodiscard]] Value eps(keel::Allocator *mr = nullptr);

/// @brief Floating-point relative accuracy for a named class (`eps(className)`).
/// @param className Floating-point class name (`"double"` or `"single"`).
/// @param mr Memory resource.
/// @return Scalar floating-point relative accuracy.
/// @throws numkit::Error `numkit:eps:invalidClassName` if \p className is neither `"double"` nor `"single"`.
[[nodiscard]] Value eps(keel::StringRef className, keel::Allocator *mr = nullptr);

/// @brief Positive distance from `|x|` to the next larger floating-point number of the same class (`eps(x)`).
/// @param x Floating-point scalar/array (`double`, `single`, or `complex`) or class name (`"double"`/`"single"`).
/// @param mr Memory resource.
/// @return Elementwise ULP spacing preserving floating-point precision (`single` vs `double`).
/// @throws numkit::Error `numkit:eps:invalidClassName` on unsupported input class.
[[nodiscard]] Value eps(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Smallest positive normalized floating-point number (`realmin(className)`).
/// @param className Floating-point class name (`"double"` or `"single"`).
/// @param mr Memory resource.
/// @return Smallest positive normalized float.
/// @see realmax, eps
[[nodiscard]] Value realmin(keel::StringRef className = "double", keel::Allocator *mr = nullptr);

/// @brief Smallest positive normalized floating-point number (`realmin(t)`).
/// @param t Type name value.
/// @param mr Memory resource.
/// @return Smallest positive float.
[[nodiscard]] Value realmin(const Value &t, keel::Allocator *mr = nullptr);

/// @brief Largest finite floating-point number (`realmax(className)`).
/// @param className Floating-point class name (`"double"` or `"single"`).
/// @param mr Memory resource.
/// @return Largest finite float.
/// @see realmin, intmax
[[nodiscard]] Value realmax(keel::StringRef className = "double", keel::Allocator *mr = nullptr);

/// @brief Largest finite floating-point number (`realmax(t)`).
/// @param t Type name value.
/// @param mr Memory resource.
/// @return Largest finite float.
[[nodiscard]] Value realmax(const Value &t, keel::Allocator *mr = nullptr);

/// @brief Smallest integer value for specified integer class (`intmin(className)`).
/// @param className Integer class name (e.g. `"int8"`, `"int16"`, `"int32"`, `"int64"`, `"uint8"`, `"uint16"`, `"uint32"`, `"uint64"`).
/// @param mr Memory resource.
/// @return Smallest integer value.
/// @see intmax
[[nodiscard]] Value intmin(keel::StringRef className = "int32", keel::Allocator *mr = nullptr);

/// @brief Smallest integer value for specified integer class value (`intmin(t)`).
/// @param t Integer class value.
/// @param mr Memory resource.
/// @return Smallest integer value.
[[nodiscard]] Value intmin(const Value &t, keel::Allocator *mr = nullptr);

/// @brief Largest integer value for specified integer class (`intmax(className)`).
/// @param className Integer class name.
/// @param mr Memory resource.
/// @return Largest integer value.
/// @see intmin
[[nodiscard]] Value intmax(keel::StringRef className = "int32", keel::Allocator *mr = nullptr);

/// @brief Largest integer value for specified integer class value (`intmax(t)`).
/// @param t Integer class value.
/// @param mr Memory resource.
/// @return Largest integer value.
[[nodiscard]] Value intmax(const Value &t, keel::Allocator *mr = nullptr);

/// @brief Largest consecutive integer accurately representable in floating-point format (`flintmax(className)`).
/// @param className Floating-point class name (`"double"` for `2^53`, `"single"` for `2^24`).
/// @param mr Memory resource.
/// @return Maximum consecutive float integer.
[[nodiscard]] Value flintmax(keel::StringRef className = "double", keel::Allocator *mr = nullptr);

/// @brief Largest consecutive integer accurately representable in floating-point format (`flintmax(t)`).
/// @param t Type name value.
/// @param mr Memory resource.
/// @return Maximum consecutive float integer.
[[nodiscard]] Value flintmax(const Value &t, keel::Allocator *mr = nullptr);

/// @brief Validates class, shape, size, and element attributes of an array (`validateattributes(...)`).
/// @param val Input value to validate.
/// @param classes Allowed class names (cell array of char vectors or string array; empty allows any).
/// @param attrs Attribute names and paired attribute values (cell array or string array; empty skips).
/// @param arg4 Optional function name (`char`/`string`), argument index (when 4 args), or empty.
/// @param arg5 Optional variable name (`char`/`string`) or empty.
/// @param arg6 Optional positive integer scalar argument index.
/// @param mr Memory resource for temporary scratch allocations.
void validateattributes(const Value &val, const Value &classes, const Value &attrs,
                        const Value &arg4 = Value{}, const Value &arg5 = Value{},
                        const Value &arg6 = Value{}, keel::Allocator *mr = nullptr);


/// @}
} // namespace numkit::builtin
