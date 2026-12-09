// src/builtin/register/elfun_builtins.cpp
//
// Declarative registration for numkit::builtin elementary mathematical functions.

#include <keel/ref.h>
#include <numkit/builtin/elfun.hpp>
#include <numkit/builtin/unary_hint.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/sys/bind.hpp>

namespace numkit::builtin::detail {

namespace {

static constexpr BuiltinEntry kElfunBuiltins[] = {
    // Primary & degree trigonometry
    sys::entryHint<"sin",   &numkit::builtin::sin>(),
    sys::entryHint<"cos",   &numkit::builtin::cos>(),
    sys::entryHint<"tan",   &numkit::builtin::tan>(),
    sys::entryHint<"asin",  &numkit::builtin::asin>(),
    sys::entryHint<"acos",  &numkit::builtin::acos>(),
    sys::entryHint<"atan",  &numkit::builtin::atan>(),
    sys::entry<"atan2",     &numkit::builtin::atan2>(),
    sys::entryHint<"sind",  &numkit::builtin::sind>(),
    sys::entryHint<"cosd",  &numkit::builtin::cosd>(),
    sys::entryHint<"tand",  &numkit::builtin::tand>(),
    sys::entryHint<"asind", &numkit::builtin::asind>(),
    sys::entryHint<"acosd", &numkit::builtin::acosd>(),
    sys::entryHint<"atand", &numkit::builtin::atand>(),
    sys::entry<"atan2d",    &numkit::builtin::atan2d>(),
    sys::entryHint<"sinpi", &numkit::builtin::sinpi>(),
    sys::entryHint<"cospi", &numkit::builtin::cospi>(),

    // Hyperbolic functions
    sys::entryHint<"sinh",  &numkit::builtin::sinh>(),
    sys::entryHint<"cosh",  &numkit::builtin::cosh>(),
    sys::entryHint<"tanh",  &numkit::builtin::tanh>(),
    sys::entryHint<"asinh", &numkit::builtin::asinh>(),
    sys::entryHint<"acosh", &numkit::builtin::acosh>(),
    sys::entryHint<"atanh", &numkit::builtin::atanh>(),

    // Reciprocal & inverse reciprocal trigonometry
    sys::entryHint<"sec",   &numkit::builtin::sec>(),
    sys::entryHint<"csc",   &numkit::builtin::csc>(),
    sys::entryHint<"cot",   &numkit::builtin::cot>(),
    sys::entryHint<"sech",  &numkit::builtin::sech>(),
    sys::entryHint<"csch",  &numkit::builtin::csch>(),
    sys::entryHint<"coth",  &numkit::builtin::coth>(),
    sys::entryHint<"secd",  &numkit::builtin::secd>(),
    sys::entryHint<"cscd",  &numkit::builtin::cscd>(),
    sys::entryHint<"cotd",  &numkit::builtin::cotd>(),
    sys::entryHint<"asec",  &numkit::builtin::asec>(),
    sys::entryHint<"acsc",  &numkit::builtin::acsc>(),
    sys::entryHint<"acot",  &numkit::builtin::acot>(),
    sys::entryHint<"asech", &numkit::builtin::asech>(),
    sys::entryHint<"acsch", &numkit::builtin::acsch>(),
    sys::entryHint<"acoth", &numkit::builtin::acoth>(),
    sys::entryHint<"asecd", &numkit::builtin::asecd>(),
    sys::entryHint<"acscd", &numkit::builtin::acscd>(),
    sys::entryHint<"acotd", &numkit::builtin::acotd>(),

    // Angle conversions & wrapping
    sys::entryHint<"deg2rad",   &numkit::builtin::deg2rad>(),
    sys::entryHint<"degtorad",  &numkit::builtin::deg2rad>(),
    sys::entryHint<"rad2deg",   &numkit::builtin::rad2deg>(),
    sys::entryHint<"radtodeg",  &numkit::builtin::rad2deg>(),
    sys::entryHint<"wrapToPi",  &numkit::builtin::wrapToPi>(),
    sys::entryHint<"wrapTo2Pi", &numkit::builtin::wrapTo2Pi>(),
    sys::entryHint<"wrapTo180", &numkit::builtin::wrapTo180>(),
    sys::entryHint<"wrapTo360", &numkit::builtin::wrapTo360>(),

    // Coordinate transforms
    sys::entryMulti<"cart2pol", 2u, 3u, 3u, &numkit::builtin::cart2pol>(),
    sys::entryMulti<"pol2cart", 2u, 3u, 3u, &numkit::builtin::pol2cart>(),
    sys::entryMulti<"cart2sph", 3u, 3u, 3u, &numkit::builtin::cart2sph>(),
    sys::entryMulti<"sph2cart", 3u, 3u, 3u, &numkit::builtin::sph2cart>(),

    // Exponentials, logarithms, and roots
    sys::entryHint<"exp",      &numkit::builtin::exp>(),
    sys::entryHint<"expm1",    &numkit::builtin::expm1>(),
    sys::entryHint<"log",      &numkit::builtin::log>(),
    sys::entryMulti<"log2",    1u, 1u, 2u, &numkit::builtin::log2>(),
    sys::entryHint<"log10",    &numkit::builtin::log10>(),
    sys::entryHint<"log1p",    &numkit::builtin::log1p>(),
    sys::entryN<"pow2",        1u, 2u, &numkit::builtin::pow2>(),
    sys::entry<"realpow",      &numkit::builtin::realpow>(),
    sys::entryHint<"reallog",  &numkit::builtin::reallog>(),
    sys::entryHint<"sqrt",     &numkit::builtin::sqrt>(),
    sys::entryHint<"realsqrt", &numkit::builtin::realsqrt>(),
    sys::entry<"nthroot",      &numkit::builtin::nthroot>(),
    sys::entry<"hypot",        &numkit::builtin::hypot>(),

    // Rounding, remainder, sign, and magnitude
    sys::entryHint<"abs",     &numkit::builtin::abs>(),
    sys::entryHint<"floor",   &numkit::builtin::floor>(),
    sys::entryHint<"ceil",    &numkit::builtin::ceil>(),
    sys::entryN<"round",      1u, 3u, &numkit::builtin::round>(),
    sys::entryHint<"fix",     &numkit::builtin::fix>(),
    sys::entry<"mod",         &numkit::builtin::mod>(),
    sys::entry<"rem",         &numkit::builtin::rem>(),
    sys::entryHint<"sign",    &numkit::builtin::sign>(),
    sys::entryHint<"subplus", &numkit::builtin::subplus>(),

    // Complex numbers
    sys::entryHint<"real",  &numkit::builtin::real>(),
    sys::entryHint<"imag",  &numkit::builtin::imag>(),
    sys::entryHint<"conj",  &numkit::builtin::conj>(),
    sys::entryHint<"angle", &numkit::builtin::angle>(),
    sys::entryN<"complex",  1u, 2u, &numkit::builtin::complex>(),
};

} // namespace

void register_elfun(Engine &engine)
{
    engine.registerFunctions(keel::ArrayRef<BuiltinEntry>(kElfunBuiltins));
}

} // namespace numkit::builtin::detail
