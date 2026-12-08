// Registration hub for the Linear Algebra module: installs modules/linalg
// builtins and registers the decomposition handle class.

#include <numkit/core/engine.hpp>
#include <numkit/linalg.hpp>
#include <numkit/linalg/library.hpp>

namespace numkit::linalg::detail {
void register_decomposition(Engine &engine);
} // namespace numkit::linalg::detail

namespace numkit {

void LinalgLibrary::install(Engine &engine)
{
    linalg::install(engine);
    linalg::detail::register_decomposition(engine);
}

} // namespace numkit
