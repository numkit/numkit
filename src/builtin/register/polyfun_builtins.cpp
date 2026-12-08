// src/bundle/src/register/builtin/builtin_polyfun.cpp

#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/builtin/polyfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>

// Each registered adapter in polyfun/*_reg.cpp enforces argcheck::checkNargin.
namespace numkit::builtin {
void registerIntegralM(Engine &engine);
void registerInlineImpulseM(Engine &engine);
void registerInterpolantClasses(Engine &engine);
}

namespace numkit::builtin::detail {

void builtin_cumtrapz(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_gk15_nodes(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_integral2(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_integral3(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_interp1(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_interp2(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_interp3(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_interpn(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_makima(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_mkpp(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_padecoef(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_pchip(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_poly(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_polyder(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_polydiv(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_polyfit(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_polyint(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_polyval(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_polyvalm(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ppval(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_quad2d(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_quadgk(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_residue(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_residuez(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_roots(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_spline(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_tf2zp(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_trapz(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_unmkpp(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_zp2tf(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_latc2tf(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);

} // namespace numkit::builtin::detail

namespace numkit::builtin::detail {

void register_polyfun(Engine &engine) {
    engine.registerFunction("__gk15_nodes", &::numkit::builtin::detail::builtin_gk15_nodes);
    ::numkit::builtin::registerIntegralM(engine);
    ::numkit::builtin::registerInlineImpulseM(engine);
    ::numkit::builtin::registerInterpolantClasses(engine);
    engine.registerFunction("integral2", &::numkit::builtin::detail::builtin_integral2);
    engine.registerFunction("integral3", &::numkit::builtin::detail::builtin_integral3);
    engine.registerFunction("quadgk",    &::numkit::builtin::detail::builtin_quadgk);
    engine.registerFunction("quad2d",    &::numkit::builtin::detail::builtin_quad2d);

    engine.registerFunction("cumtrapz",  &::numkit::builtin::detail::builtin_cumtrapz);
    engine.registerFunction("interp1",   &::numkit::builtin::detail::builtin_interp1);
    engine.registerFunction("interp2",   &::numkit::builtin::detail::builtin_interp2);
    engine.registerFunction("interp3",   &::numkit::builtin::detail::builtin_interp3);
    engine.registerFunction("interpn",   &::numkit::builtin::detail::builtin_interpn);
    engine.registerFunction("makima",    &::numkit::builtin::detail::builtin_makima);
    engine.registerFunction("mkpp",      &::numkit::builtin::detail::builtin_mkpp);
    engine.registerFunction("padecoef",  &::numkit::builtin::detail::builtin_padecoef);
    engine.registerFunction("pchip",     &::numkit::builtin::detail::builtin_pchip);
    engine.registerFunction("poly",      &::numkit::builtin::detail::builtin_poly);
    engine.registerFunction("polyder",   &::numkit::builtin::detail::builtin_polyder);
    engine.registerFunction("polydiv",   &::numkit::builtin::detail::builtin_polydiv);
    engine.registerFunction("polyfit",   &::numkit::builtin::detail::builtin_polyfit);
    engine.registerFunction("polyint",   &::numkit::builtin::detail::builtin_polyint);
    engine.registerFunction("polyval",   &::numkit::builtin::detail::builtin_polyval);
    engine.registerFunction("polyvalm",  &::numkit::builtin::detail::builtin_polyvalm);
    engine.registerFunction("ppval",     &::numkit::builtin::detail::builtin_ppval);
    engine.registerFunction("residue",   &::numkit::builtin::detail::builtin_residue);
    engine.registerFunction("residuez",  &::numkit::builtin::detail::builtin_residuez);
    engine.registerFunction("roots",     &::numkit::builtin::detail::builtin_roots);
    engine.registerFunction("spline",    &::numkit::builtin::detail::builtin_spline);
    engine.registerFunction("tf2zp",     &::numkit::builtin::detail::builtin_tf2zp);
    engine.registerFunction("trapz",     &::numkit::builtin::detail::builtin_trapz);
    engine.registerFunction("unmkpp",    &::numkit::builtin::detail::builtin_unmkpp);
    engine.registerFunction("zp2tf",     &::numkit::builtin::detail::builtin_zp2tf);
    engine.registerFunction("latc2tf",   &::numkit::builtin::detail::builtin_latc2tf);
}

} // namespace numkit::builtin::detail
