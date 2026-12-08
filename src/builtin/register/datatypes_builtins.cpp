// src/bundle/src/register/builtin/builtin_datatypes.cpp
//
// Registration for numkit::builtin pure datatypes, conversions, and predicates.

#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/builtin/datatypes.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>

// Each registered adapter in datatypes/*_reg.cpp enforces argcheck::checkNargin.
namespace numkit::builtin::detail {
void builtin_allfinite(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_anymissing(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_anynan(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cast(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_double(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_flintmax(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_int16(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_int32(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_int64(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_int8(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_intmax(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_intmin(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_iscell(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ischar(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_iscolumn(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isempty(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isequal(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isequaln(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isfinite(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isfloat(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isinf(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isinteger(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_islogical(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ismatrix(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ismissing(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isnan(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isnumeric(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isreal(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isrow(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isscalar(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_issingle(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_issorted(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_issortedrows(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_issparse(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isstring(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isstruct(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isuniform(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isvector(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_logical(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_realmax(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_realmin(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_single(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_standardizeMissing(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_swapbytes(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_typecast(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_uint16(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_uint32(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_uint64(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_uint8(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_validateattributes(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
} // namespace numkit::builtin::detail

namespace numkit::builtin::detail {

void register_datatypes(Engine &engine) {
    // Pure numeric and array type constructors & conversions
    engine.registerFunction("double",    &::numkit::builtin::detail::builtin_double);
    engine.registerFunction("single",    &::numkit::builtin::detail::builtin_single);
    engine.registerFunction("int8",      &::numkit::builtin::detail::builtin_int8);
    engine.registerFunction("int16",     &::numkit::builtin::detail::builtin_int16);
    engine.registerFunction("int32",     &::numkit::builtin::detail::builtin_int32);
    engine.registerFunction("int64",     &::numkit::builtin::detail::builtin_int64);
    engine.registerFunction("uint8",     &::numkit::builtin::detail::builtin_uint8);
    engine.registerFunction("uint16",    &::numkit::builtin::detail::builtin_uint16);
    engine.registerFunction("uint32",    &::numkit::builtin::detail::builtin_uint32);
    engine.registerFunction("uint64",    &::numkit::builtin::detail::builtin_uint64);
    engine.registerFunction("logical",   &::numkit::builtin::detail::builtin_logical);
    engine.registerFunction("cast",      &::numkit::builtin::detail::builtin_cast);
    engine.registerFunction("swapbytes", &::numkit::builtin::detail::builtin_swapbytes);
    engine.registerFunction("typecast",  &::numkit::builtin::detail::builtin_typecast);

    // Array type and shape predicates
    engine.registerFunction("isnumeric", &::numkit::builtin::detail::builtin_isnumeric);
    engine.registerFunction("islogical", &::numkit::builtin::detail::builtin_islogical);
    engine.registerFunction("ischar",    &::numkit::builtin::detail::builtin_ischar);
    engine.registerFunction("isstr",     &::numkit::builtin::detail::builtin_ischar);
    engine.registerFunction("isstring",  &::numkit::builtin::detail::builtin_isstring);
    engine.registerFunction("iscell",    &::numkit::builtin::detail::builtin_iscell);
    engine.registerFunction("isstruct",  &::numkit::builtin::detail::builtin_isstruct);
    engine.registerFunction("isempty",   &::numkit::builtin::detail::builtin_isempty);
    engine.registerFunction("isscalar",  &::numkit::builtin::detail::builtin_isscalar);
    engine.registerFunction("isreal",    &::numkit::builtin::detail::builtin_isreal);
    engine.registerFunction("isinteger", &::numkit::builtin::detail::builtin_isinteger);
    engine.registerFunction("isfloat",   &::numkit::builtin::detail::builtin_isfloat);
    engine.registerFunction("issingle",  &::numkit::builtin::detail::builtin_issingle);
    engine.registerFunction("issparse",  &::numkit::builtin::detail::builtin_issparse);
    engine.registerFunction("isnan",     &::numkit::builtin::detail::builtin_isnan);
    engine.registerFunction("isinf",     &::numkit::builtin::detail::builtin_isinf);
    engine.registerFunction("isfinite",  &::numkit::builtin::detail::builtin_isfinite);
    engine.registerFunction("ismissing", &::numkit::builtin::detail::builtin_ismissing);
    engine.registerFunction("anymissing",&::numkit::builtin::detail::builtin_anymissing);
    engine.registerFunction("standardizeMissing", &::numkit::builtin::detail::builtin_standardizeMissing);
    engine.registerFunction("isvector",   &::numkit::builtin::detail::builtin_isvector);
    engine.registerFunction("isrow",      &::numkit::builtin::detail::builtin_isrow);
    engine.registerFunction("iscolumn",   &::numkit::builtin::detail::builtin_iscolumn);
    engine.registerFunction("ismatrix",   &::numkit::builtin::detail::builtin_ismatrix);
    engine.registerFunction("issorted",   &::numkit::builtin::detail::builtin_issorted);
    engine.registerFunction("issortedrows",&::numkit::builtin::detail::builtin_issortedrows);
    engine.registerFunction("isuniform",  &::numkit::builtin::detail::builtin_isuniform);

    // Numeric limits
    engine.registerFunction("flintmax",   &::numkit::builtin::detail::builtin_flintmax);
    engine.registerFunction("intmax",     &::numkit::builtin::detail::builtin_intmax);
    engine.registerFunction("intmin",     &::numkit::builtin::detail::builtin_intmin);
    engine.registerFunction("realmax",    &::numkit::builtin::detail::builtin_realmax);
    engine.registerFunction("realmin",    &::numkit::builtin::detail::builtin_realmin);
    engine.registerFunction("allfinite",  &::numkit::builtin::detail::builtin_allfinite);
    engine.registerFunction("anynan",     &::numkit::builtin::detail::builtin_anynan);
    engine.registerFunction("isequal",   &::numkit::builtin::detail::builtin_isequal);
    engine.registerFunction("isequaln",  &::numkit::builtin::detail::builtin_isequaln);
    engine.registerFunction("validateattributes", &::numkit::builtin::detail::builtin_validateattributes);
}

} // namespace numkit::builtin::detail
