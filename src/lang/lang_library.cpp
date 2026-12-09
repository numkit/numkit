// src/lang/lang_library.cpp
//
// Master installer for the pure language runtime (numkit::lang).

#include "lang/lang_internal.hpp"
#include <numkit/core/lang.hpp>
#include <numkit/core/engine.hpp>

namespace numkit::lang {

void install(Engine &engine)
{
    registerContainerBuiltins(engine);

    registerEvalFamily(engine);
    registerWorkspaceRuntime(engine);
    registerFunctionHandles(engine);
    registerHigherOrderBuiltins(engine);
    registerReflectionRuntime(engine);
    registerDiagnosticsRuntime(engine);
    registerEnvAndProcessRuntime(engine);
    registerSessionTimerBuiltins(engine);
}

} // namespace numkit::lang
