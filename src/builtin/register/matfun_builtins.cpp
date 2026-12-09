// src/builtin/register/matfun_builtins.cpp
//
// Declarative registration for numkit::builtin matrix functions.

#include <keel/ref.h>
#include <numkit/builtin/matfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/sys/bind.hpp>

namespace numkit::builtin::detail {

namespace {

static constexpr BuiltinEntry kMatfunBuiltins[] = {
    sys::entryN<"idivide", 2u, 3u, &numkit::builtin::idivide>(),
};

} // namespace

void register_matfun(Engine &engine)
{
    engine.registerFunctions(keel::ArrayRef<BuiltinEntry>(kMatfunBuiltins));
}

} // namespace numkit::builtin::detail
