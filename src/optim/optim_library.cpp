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
void registerFzeroM(Engine &engine);        // builtin_fzero.cpp
void registerFminsearchM(Engine &engine);   // builtin_fzero.cpp
void registerFsolveM(Engine &engine);       // builtin_fsolve.cpp
void registerLsqnonlinM(Engine &engine);    // builtin_lsqnonlin.cpp
void registerFminuncM(Engine &engine);      // builtin_fminunc.cpp
void registerQuadprogM(Engine &engine);     // builtin_quadprog.cpp
void registerLinprogM(Engine &engine);      // builtin_linprog.cpp
void registerFminconM(Engine &engine);      // builtin_fmincon.cpp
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
