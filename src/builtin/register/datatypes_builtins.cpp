// src/builtin/register/datatypes_builtins.cpp
//
// Declarative registration for numkit::builtin datatypes, conversions, and predicates.

#include <numkit/builtin/datatypes.hpp>
#include <numkit/builtin/elfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/sys/bind.hpp>

namespace numkit::builtin::detail {

namespace {

static constexpr BuiltinEntry kDatatypesBuiltins[] = {
    // Numeric and array type constructors & conversions
    sys::entryN<"double", 0u, 1u, numkit::builtin::toDouble>(),
    sys::entryN<"single", 0u, 1u, numkit::builtin::single>(),
    sys::entryN<"int8",   0u, 1u, numkit::builtin::int8>(),
    sys::entryN<"int16",  0u, 1u, numkit::builtin::int16>(),
    sys::entryN<"int32",  0u, 1u, numkit::builtin::int32>(),
    sys::entryN<"int64",  0u, 1u, numkit::builtin::int64>(),
    sys::entryN<"uint8",  0u, 1u, numkit::builtin::uint8>(),
    sys::entryN<"uint16", 0u, 1u, numkit::builtin::uint16>(),
    sys::entryN<"uint32", 0u, 1u, numkit::builtin::uint32>(),
    sys::entryN<"uint64", 0u, 1u, numkit::builtin::uint64>(),
    sys::entry<"logical",   numkit::builtin::logical>(),
    sys::entryN<"cast",     2u, 3u, numkit::builtin::cast>(),
    sys::entry<"swapbytes", numkit::builtin::swapbytes>(),
    sys::entryN<"typecast", 2u, 2u, numkit::builtin::typecast>(),

    // Array type and shape predicates
    sys::entry<"isnumeric",          numkit::builtin::isnumeric>(),
    sys::entry<"islogical",          numkit::builtin::islogical>(),
    sys::entry<"ischar",             numkit::builtin::ischar>(),
    sys::entry<"isstr",              numkit::builtin::ischar>(),
    sys::entry<"isstring",           numkit::builtin::isstring>(),
    sys::entry<"iscell",             numkit::builtin::iscell>(),
    sys::entry<"isstruct",           numkit::builtin::isstruct>(),
    sys::entry<"isempty",            numkit::builtin::isempty>(),
    sys::entry<"isscalar",           numkit::builtin::isscalar>(),
    sys::entry<"isreal",             numkit::builtin::isreal>(),
    sys::entry<"isinteger",          numkit::builtin::isinteger>(),
    sys::entry<"isfloat",            numkit::builtin::isfloat>(),
    sys::entry<"issingle",           numkit::builtin::issingle>(),
    sys::entry<"issparse",           numkit::builtin::issparse>(),
    sys::entry<"isnan",              numkit::builtin::isnan>(),
    sys::entry<"isinf",              numkit::builtin::isinf>(),
    sys::entry<"isfinite",           numkit::builtin::isfinite>(),
    sys::entryN<"ismissing",         1u, 2u, numkit::builtin::ismissing>(),
    sys::entry<"anymissing",         numkit::builtin::anymissing>(),
    sys::entry<"standardizeMissing", numkit::builtin::standardizeMissing>(),
    sys::entry<"isvector",           numkit::builtin::isvector>(),
    sys::entry<"isrow",              numkit::builtin::isrow>(),
    sys::entry<"iscolumn",           numkit::builtin::iscolumn>(),
    sys::entry<"ismatrix",           numkit::builtin::ismatrix>(),
    sys::entryN<"issorted",          1u, 2u, numkit::builtin::issorted>(),
    sys::entry<"issortedrows",       numkit::builtin::issortedrows>(),
    sys::entry<"isuniform",          numkit::builtin::isuniform>(),

    // Numeric limits, whole-array predicates, equality, and validation
    sys::entryN<"flintmax", 0u, 1u, numkit::builtin::flintmax>(),
    sys::entryN<"intmax",   0u, 1u, numkit::builtin::intmax>(),
    sys::entryN<"intmin",   0u, 1u, numkit::builtin::intmin>(),
    sys::entryN<"realmax",  0u, 1u, numkit::builtin::realmax>(),
    sys::entryN<"realmin",  0u, 1u, numkit::builtin::realmin>(),
    sys::entry<"allfinite", numkit::builtin::allfinite>(),
    sys::entry<"anynan",    numkit::builtin::anynan>(),
    sys::entryOpts<"isequal",  2u, 0u, numkit::builtin::isequal>(),
    sys::entryOpts<"isequaln", 2u, 0u, numkit::builtin::isequaln>(),
    sys::entry<"validateattributes", numkit::builtin::validateattributes, 3u>(),
};

} // namespace

void register_datatypes(Engine &engine)
{
    engine.registerFunctions(kDatatypesBuiltins);
}

} // namespace numkit::builtin::detail
