#include <numkit/ode.hpp>
#include <numkit/ode/library.hpp>
#include <numkit/core/engine.hpp>

namespace numkit::ode {
void registerOde45M(Engine &engine);
void registerOde23M(Engine &engine);
} // namespace numkit::ode

namespace numkit {

void OdeLibrary::install(Engine &engine)
{
    ode::install(engine);
    // Embedded `.m` wrappers shadow C++ integrators on both backends for pausable RHS execution.
    ode::registerOde45M(engine);
    ode::registerOde23M(engine);
}

} // namespace numkit
