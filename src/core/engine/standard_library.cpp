// src/bundle/standard_library.cpp
//
// StandardLibrary::install — wires language runtime, builtins, and SIMD fusion rules into an Engine.
// Toolboxes (signal, stats, etc.) are loaded dynamically as plugins via PluginLoader.

#include <keel/memory.h>
#include <keel/smart_ptr.h>
#include <numkit/core/standard_library.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/runtime/runtime.hpp>
#include <numkit/builtin/library.hpp>
#include <numkit/linalg/library.hpp>
#include <numkit/math/library.hpp>
#include <numkit/dsp.hpp>
#include <numkit/ode/library.hpp>
#include <numkit/optim/library.hpp>
#include <numkit/io/library.hpp>
#include <numkit/core/help.hpp>

namespace numkit {

// Defined in register/fusion/fused_rules.cpp — registers element-wise fusion
// rules (idiom -> ops kernel) on the engine's FusionRule registry.
void registerFusionRules(Engine &engine);

void StandardLibrary::install(Engine &engine)
{
    // 1. Language runtime
    RuntimeLibrary::install(engine);

    // 2. Builtin standard language algorithms
    BuiltinLibrary::install(engine);

    // 3. Base mathematical and I/O libraries
    LinalgLibrary::install(engine);
    MathLibrary::install(engine);
    dsp::install(engine);
    OdeLibrary::install(engine);
    OptimLibrary::install(engine);
    IoLibrary::install(engine);

    // 3b. Linked higher-layer standard extensions (e.g., numkit_graphics)
    Engine::runStandardLibraryHooks(engine);

    // 4. Help & Discovery system
    bundle::HelpLibrary::install(engine);

    // 5. Element-wise SIMD fusion rules — registered after builtins exist
    registerFusionRules(engine);
}

keel::UniquePtr<Engine> makeStandardEngine(keel::Allocator *mr)
{
    auto engine = keel::make_unique<Engine>(mr);
    StandardLibrary::install(*engine);
    return engine;
}

} // namespace numkit
