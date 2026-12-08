// src/bundle/src/register/builtin/builtin_elfun.cpp

#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/builtin/elfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/core/types.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>

// Each registered adapter in elfun/*_reg.cpp enforces argcheck::checkNargin.
namespace numkit::builtin::detail {
void builtin_abs(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_acos(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_acosd(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_acosh(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_acot(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_acotd(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_acoth(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_acsc(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_acscd(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_acsch(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_angle(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_asec(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_asecd(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_asech(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_asin(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_asind(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_asinh(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_atan(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_atan2(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_atan2d(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_atand(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_atanh(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cart2pol(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cart2sph(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ceil(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_complex(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_conj(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cos(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cosd(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cosh(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cospi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cot(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cotd(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_coth(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_csc(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cscd(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_csch(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_exp(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_expm1(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_fix(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_floor(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_hypot(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_imag(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_log(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_log10(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_log1p(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_log2(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_mod(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_pol2cart(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_pow(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_real(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_rem(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_round(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sec(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_secd(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sech(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sign(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sin(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sind(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sinh(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sinpi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sph2cart(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sqrt(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_subplus(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_tan(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_tand(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_tanh(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
} // namespace numkit::builtin::detail

namespace numkit::builtin::detail {

void register_elfun(Engine &engine) {
    engine.registerFunction("sqrt",     &::numkit::builtin::detail::builtin_sqrt);
    engine.registerFunction("abs",      &::numkit::builtin::detail::builtin_abs);
    engine.registerFunction("sin",      &::numkit::builtin::detail::builtin_sin);
    engine.registerFunction("cos",      &::numkit::builtin::detail::builtin_cos);
    engine.registerFunction("tan",      &::numkit::builtin::detail::builtin_tan);
    engine.registerFunction("asin",     &::numkit::builtin::detail::builtin_asin);
    engine.registerFunction("acos",     &::numkit::builtin::detail::builtin_acos);
    engine.registerFunction("atan",     &::numkit::builtin::detail::builtin_atan);
    engine.registerFunction("atan2",    &::numkit::builtin::detail::builtin_atan2);
    engine.registerFunction("sinh",     &::numkit::builtin::detail::builtin_sinh);
    engine.registerFunction("cosh",     &::numkit::builtin::detail::builtin_cosh);
    engine.registerFunction("tanh",     &::numkit::builtin::detail::builtin_tanh);
    engine.registerFunction("asinh",    &::numkit::builtin::detail::builtin_asinh);
    engine.registerFunction("acosh",    &::numkit::builtin::detail::builtin_acosh);
    engine.registerFunction("atanh",    &::numkit::builtin::detail::builtin_atanh);
    engine.registerFunction("sind",     &::numkit::builtin::detail::builtin_sind);
    engine.registerFunction("cosd",     &::numkit::builtin::detail::builtin_cosd);
    engine.registerFunction("tand",     &::numkit::builtin::detail::builtin_tand);
    engine.registerFunction("asind",    &::numkit::builtin::detail::builtin_asind);
    engine.registerFunction("acosd",    &::numkit::builtin::detail::builtin_acosd);
    engine.registerFunction("atand",    &::numkit::builtin::detail::builtin_atand);
    engine.registerFunction("atan2d",   &::numkit::builtin::detail::builtin_atan2d);
    engine.registerFunction("sinpi",    &::numkit::builtin::detail::builtin_sinpi);
    engine.registerFunction("cospi",    &::numkit::builtin::detail::builtin_cospi);
    engine.registerFunction("sec",      &::numkit::builtin::detail::builtin_sec);
    engine.registerFunction("csc",      &::numkit::builtin::detail::builtin_csc);
    engine.registerFunction("cot",      &::numkit::builtin::detail::builtin_cot);
    engine.registerFunction("sech",     &::numkit::builtin::detail::builtin_sech);
    engine.registerFunction("csch",     &::numkit::builtin::detail::builtin_csch);
    engine.registerFunction("coth",     &::numkit::builtin::detail::builtin_coth);
    engine.registerFunction("secd",     &::numkit::builtin::detail::builtin_secd);
    engine.registerFunction("cscd",     &::numkit::builtin::detail::builtin_cscd);
    engine.registerFunction("cotd",     &::numkit::builtin::detail::builtin_cotd);
    engine.registerFunction("asec",     &::numkit::builtin::detail::builtin_asec);
    engine.registerFunction("acsc",     &::numkit::builtin::detail::builtin_acsc);
    engine.registerFunction("acot",     &::numkit::builtin::detail::builtin_acot);
    engine.registerFunction("asech",    &::numkit::builtin::detail::builtin_asech);
    engine.registerFunction("acsch",    &::numkit::builtin::detail::builtin_acsch);
    engine.registerFunction("acoth",    &::numkit::builtin::detail::builtin_acoth);
    engine.registerFunction("asecd",    &::numkit::builtin::detail::builtin_asecd);
    engine.registerFunction("acscd",    &::numkit::builtin::detail::builtin_acscd);
    engine.registerFunction("acotd",    &::numkit::builtin::detail::builtin_acotd);
    engine.registerFunction("cart2pol", &::numkit::builtin::detail::builtin_cart2pol);
    engine.registerFunction("pol2cart", &::numkit::builtin::detail::builtin_pol2cart);
    engine.registerFunction("cart2sph", &::numkit::builtin::detail::builtin_cart2sph);
    engine.registerFunction("sph2cart", &::numkit::builtin::detail::builtin_sph2cart);
    engine.registerFunction("exp",      &::numkit::builtin::detail::builtin_exp);
    engine.registerFunction("log",      &::numkit::builtin::detail::builtin_log);
    engine.registerFunction("log2",     &::numkit::builtin::detail::builtin_log2);
    engine.registerFunction("log10",    &::numkit::builtin::detail::builtin_log10);
    engine.registerFunction("floor",    &::numkit::builtin::detail::builtin_floor);
    engine.registerFunction("ceil",     &::numkit::builtin::detail::builtin_ceil);
    engine.registerFunction("round",    &::numkit::builtin::detail::builtin_round);
    engine.registerFunction("fix",      &::numkit::builtin::detail::builtin_fix);
    engine.registerFunction("mod",      &::numkit::builtin::detail::builtin_mod);
    engine.registerFunction("rem",      &::numkit::builtin::detail::builtin_rem);
    engine.registerFunction("sign",     &::numkit::builtin::detail::builtin_sign);
    engine.registerFunction("subplus",  &::numkit::builtin::detail::builtin_subplus);
    engine.registerFunction("real",     &::numkit::builtin::detail::builtin_real);
    engine.registerFunction("imag",     &::numkit::builtin::detail::builtin_imag);
    engine.registerFunction("conj",     &::numkit::builtin::detail::builtin_conj);
    engine.registerFunction("angle",    &::numkit::builtin::detail::builtin_angle);
    engine.registerFunction("complex",  &::numkit::builtin::detail::builtin_complex);
    engine.registerFunction("hypot",    &::numkit::builtin::detail::builtin_hypot);
}

} // namespace numkit::builtin::detail
