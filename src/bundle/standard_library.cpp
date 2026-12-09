// src/bundle/standard_library.cpp
//
// StandardLibrary::install — composes language runtime, domain toolboxes,
// help, and domain fusion/callback extensions into an Engine.

#include <keel/memory.h>
#include <keel/smart_ptr.h>
#include <numkit/core/engine.hpp>
#include <numkit/core/help.hpp>
#include <numkit/core/lang.hpp>
#include <numkit/core/standard_library.hpp>
#include <numkit/dsp.hpp>
#include <numkit/hdf5.hpp>
#include <numkit/io.hpp>
#include <numkit/linalg.hpp>
#include <numkit/math.hpp>
#include <numkit/ode.hpp>
#include <numkit/optim.hpp>
#include <numkit/str.hpp>
#include <numkit/table.hpp>
#include <numkit/time.hpp>

namespace numkit {

namespace fusion {
void install(Engine &engine);
} // namespace fusion

void registerCryptoBuiltins(PluginContext &ctx);

void StandardLibrary::install(Engine &engine)
{
    lang::install(engine);
    registerCryptoBuiltins(engine);
    numkit::str::install(engine);
    numkit::time::install(engine);
    numkit::table::install(engine);
    numkit::math::install(engine);
    numkit::linalg::install(engine);
    numkit::dsp::install(engine);
    numkit::ode::install(engine);
    numkit::optim::install(engine);
    numkit::io::install(engine);
    numkit::hdf5::install(engine);
    Engine::runStandardLibraryHooks(engine);
    bundle::HelpLibrary::install(engine);
    fusion::install(engine);
}

keel::UniquePtr<Engine> makeStandardEngine(keel::Allocator *mr)
{
    auto engine = keel::make_unique<Engine>(mr);
    StandardLibrary::install(*engine);
    return engine;
}

} // namespace numkit
