// include/numkit/builtin/unary_hint.hpp
//
// L1 output-buffer reuse overloads for unary elementary math functions.
// When `hint` points to a uniquely-owned heap Value of matching shape and
// output type, the implementation steals its buffer instead of allocating
// and zero-filling a fresh array.
#pragma once

#include <keel/memory.h>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

// Trigonometry & hyperbolics
Value sin   (const Value &x, Value *hint, keel::Allocator *mr);
Value cos   (const Value &x, Value *hint, keel::Allocator *mr);
Value tan   (const Value &x, Value *hint, keel::Allocator *mr);
Value asin  (const Value &x, Value *hint, keel::Allocator *mr);
Value acos  (const Value &x, Value *hint, keel::Allocator *mr);
Value atan  (const Value &x, Value *hint, keel::Allocator *mr);

Value sinh  (const Value &x, Value *hint, keel::Allocator *mr);
Value cosh  (const Value &x, Value *hint, keel::Allocator *mr);
Value tanh  (const Value &x, Value *hint, keel::Allocator *mr);
Value asinh (const Value &x, Value *hint, keel::Allocator *mr);
Value acosh (const Value &x, Value *hint, keel::Allocator *mr);
Value atanh (const Value &x, Value *hint, keel::Allocator *mr);

Value sind  (const Value &x, Value *hint, keel::Allocator *mr);
Value cosd  (const Value &x, Value *hint, keel::Allocator *mr);
Value tand  (const Value &x, Value *hint, keel::Allocator *mr);
Value asind (const Value &x, Value *hint, keel::Allocator *mr);
Value acosd (const Value &x, Value *hint, keel::Allocator *mr);
Value atand (const Value &x, Value *hint, keel::Allocator *mr);

Value sinpi (const Value &x, Value *hint, keel::Allocator *mr);
Value cospi (const Value &x, Value *hint, keel::Allocator *mr);

Value sec   (const Value &x, Value *hint, keel::Allocator *mr);
Value csc   (const Value &x, Value *hint, keel::Allocator *mr);
Value cot   (const Value &x, Value *hint, keel::Allocator *mr);
Value sech  (const Value &x, Value *hint, keel::Allocator *mr);
Value csch  (const Value &x, Value *hint, keel::Allocator *mr);
Value coth  (const Value &x, Value *hint, keel::Allocator *mr);
Value secd  (const Value &x, Value *hint, keel::Allocator *mr);
Value cscd  (const Value &x, Value *hint, keel::Allocator *mr);
Value cotd  (const Value &x, Value *hint, keel::Allocator *mr);
Value asec  (const Value &x, Value *hint, keel::Allocator *mr);
Value acsc  (const Value &x, Value *hint, keel::Allocator *mr);
Value acot  (const Value &x, Value *hint, keel::Allocator *mr);
Value asech (const Value &x, Value *hint, keel::Allocator *mr);
Value acsch (const Value &x, Value *hint, keel::Allocator *mr);
Value acoth (const Value &x, Value *hint, keel::Allocator *mr);
Value asecd (const Value &x, Value *hint, keel::Allocator *mr);
Value acscd (const Value &x, Value *hint, keel::Allocator *mr);
Value acotd (const Value &x, Value *hint, keel::Allocator *mr);

// Angle conversions & wrapping
Value deg2rad  (const Value &x, Value *hint, keel::Allocator *mr);
Value rad2deg  (const Value &x, Value *hint, keel::Allocator *mr);
Value wrapToPi (const Value &x, Value *hint, keel::Allocator *mr);
Value wrapTo2Pi(const Value &x, Value *hint, keel::Allocator *mr);
Value wrapTo180(const Value &x, Value *hint, keel::Allocator *mr);
Value wrapTo360(const Value &x, Value *hint, keel::Allocator *mr);

// Exponentials, logarithms & roots
Value exp     (const Value &x, Value *hint, keel::Allocator *mr);
Value expm1   (const Value &x, Value *hint, keel::Allocator *mr);
Value log     (const Value &x, Value *hint, keel::Allocator *mr);
Value log2    (const Value &x, Value *hint, keel::Allocator *mr);
Value log10   (const Value &x, Value *hint, keel::Allocator *mr);
Value log1p   (const Value &x, Value *hint, keel::Allocator *mr);
Value sqrt    (const Value &x, Value *hint, keel::Allocator *mr);
Value cbrt    (const Value &x, Value *hint, keel::Allocator *mr);
Value pow2    (const Value &x, Value *hint, keel::Allocator *mr);
Value reallog (const Value &x, Value *hint, keel::Allocator *mr);
Value realsqrt(const Value &x, Value *hint, keel::Allocator *mr);

// Magnitude, sign & rounding
Value abs    (const Value &x, Value *hint, keel::Allocator *mr);
Value sign   (const Value &x, Value *hint, keel::Allocator *mr);
Value floor  (const Value &x, Value *hint, keel::Allocator *mr);
Value ceil   (const Value &x, Value *hint, keel::Allocator *mr);
Value round  (const Value &x, Value *hint, keel::Allocator *mr);
Value fix    (const Value &x, Value *hint, keel::Allocator *mr);
Value subplus(const Value &x, Value *hint, keel::Allocator *mr);

// Complex unaries
Value real (const Value &x, Value *hint, keel::Allocator *mr);
Value imag (const Value &x, Value *hint, keel::Allocator *mr);
Value conj (const Value &x, Value *hint, keel::Allocator *mr);
Value angle(const Value &x, Value *hint, keel::Allocator *mr);

} // namespace numkit::builtin
