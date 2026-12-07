// toolboxes/optim/src/library.cpp
//
// Registration hub for toolboxes/optim. Three currently-implemented MATLAB-base
// optimization functions live here: fzero, fminbnd, fminsearch — all
// promoted to the top-level (no namespace) so MATLAB-base UX is preserved
// without requiring `import optim.*` (same precedent as Signal's 6
// cross-domain promotions for fft / conv / xcorr / etc.).
//
// Future toolbox-level entries (lsqnonneg, fmincon, linprog, ga, ...) will
// register here too. Toolbox-grade entries may live under namespaced
// `optim.*` instead — that decision is made per function as they land.

#include <numkit/optim.hpp>
#include <numkit/optim/library.hpp>
#include <numkit/core/engine.hpp>

namespace numkit::optim {
void registerFzeroM(Engine &engine);        // fzero_reg.cpp
void registerFminsearchM(Engine &engine);   // fzero_reg.cpp
void registerFsolveM(Engine &engine);       // fsolve_reg.cpp
void registerLsqnonlinM(Engine &engine);    // lsqnonlin_reg.cpp
void registerFminuncM(Engine &engine);      // fminunc_reg.cpp
void registerQuadprogM(Engine &engine);     // quadprog_reg.cpp
void registerLinprogM(Engine &engine);      // linprog_reg.cpp
void registerFminconM(Engine &engine);      // fmincon_reg.cpp
} // namespace numkit::optim

namespace numkit {

void OptimLibrary::install(Engine &engine)
{
    optim::install(engine);
    // Embedded `.m` wrappers shadow C++ fzero/fminsearch on both backends for pausable objectives.
    optim::registerFzeroM(engine);
    optim::registerFminsearchM(engine);
    optim::registerFsolveM(engine);
    optim::registerLsqnonlinM(engine);
    optim::registerFminuncM(engine);
    optim::registerQuadprogM(engine);
    optim::registerLinprogM(engine);
    optim::registerFminconM(engine);
}

} // namespace numkit
