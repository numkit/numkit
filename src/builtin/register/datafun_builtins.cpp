// src/builtin/register/datafun_builtins.cpp
//
// Declarative registration table for datafun builtins and RandStream class.

#include <keel/ref.h>

#include <numkit/builtin/datafun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::builtin::detail {

void registerRandStreamClass(Engine &engine);

namespace {

static constexpr BuiltinEntry kDatafunBuiltins[] = {
    sys::entryN<"linspace", 2u, 3u, &builtin::linspace>(),
    sys::entryN<"logspace", 2u, 3u, &builtin::logspace>(),
    sys::entryOptsRng<"rand",     0u, &builtin::rand>(),
    sys::entryOptsRng<"randn",    0u, &builtin::randn>(),
    sys::entryOptsRng<"randi",    1u, 0u, &builtin::randi>(),
    sys::entryOptsRng<"randperm", 1u, 0u, &builtin::randperm>(),
    sys::entryMultiOptsRng<"rng", 0u, 0u, 1u, &builtin::rng, true>(),
    sys::entryMultiOpts<"max",    1u, 1u, 2u, &builtin::max>(),
    sys::entryMultiOpts<"min",    1u, 1u, 2u, &builtin::min>(),
    sys::entryOpts<"sum",         1u, &builtin::sum>(),
    sys::entryOpts<"prod",        1u, &builtin::prod>(),
    sys::entryOpts<"mean",        1u, &builtin::mean>(),
    sys::entryOpts<"any",         1u, &builtin::any>(),
    sys::entryOpts<"all",         1u, &builtin::all>(),
    sys::entryOpts<"cumsum",      1u, &builtin::cumsum>(),
    sys::entryOpts<"cumprod",     1u, &builtin::cumprod>(),
    sys::entryMultiOpts<"cummax", 1u, 1u, 2u, &builtin::cummax>(),
    sys::entryMultiOpts<"cummin", 1u, 1u, 2u, &builtin::cummin>(),
    sys::entryOpts<"diff",        1u, &builtin::diff>(),
    sys::entry<"full",            &builtin::full>(),
};

} // namespace

void register_datafun(Engine &engine)
{
    engine.registerFunctions(keel::ArrayRef<BuiltinEntry>(kDatafunBuiltins));
    registerRandStreamClass(engine);
}

} // namespace numkit::builtin::detail
