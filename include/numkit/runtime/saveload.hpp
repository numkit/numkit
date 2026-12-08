// runtime/include/numkit/runtime/saveload.hpp
#pragma once

#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/value/value.hpp>

namespace numkit {

/// @addtogroup group_iofun
/// @{

class Engine;
class Environment;
}

namespace numkit::runtime {

/// @file saveload.hpp
/// @ingroup group_iofun
/// @brief Workspace persistence — `save` / `load` (ASCII + matio v5 .mat).
///
/// Companion to the session-state workspace runtime builtins (`clear` /
/// `who` / `whos` / `clearvars`) registered alongside these via
/// `runtime::registerWorkspaceRuntime`; those live in-process, these
/// read/write files. Both touch the VM's variable environment, so the
/// public C++ API takes `Engine&` (for VFS) and `Environment&` (for var
/// lookup / assignment).
///
/// `load`'s no-LHS branch writes into `Environment` using a
/// stem-derived var name; passing an empty `outs` slice invokes the
/// no-LHS form, whereas a non-empty `outs` returns the loaded struct in `outs[0]`.

/// @brief Save workspace variables to an ASCII file
/// (`save filename var1 var2 ...`).
///
/// Looks each requested variable up in `env`, formats it as ASCII,
/// and writes the file through `engine`'s VFS. With no variables
/// specified, saves the entire workspace.
///
/// @param engine  Engine context (VFS).
/// @param env     Variable environment to read from.
/// @param args    `(filename [, var1, var2, …])` — strings or symbol
///                names.
/// @throws Error  On VFS failure or unknown variable name.
/// @see load
void save(Engine &engine, Environment &env, keel::ArrayRef<Value> args);

/// @brief Load workspace variables from an ASCII file
/// (`load filename` / `S = load(filename)`).
///
/// Reads the file through `engine`'s VFS, parses ASCII matrices, and
/// either:
/// - (no-LHS form) writes each parsed variable into `env` using a
///   stem-derived var name, or
/// - (LHS form) returns a struct with one field per variable.
///
/// @param engine   Engine context (VFS).
/// @param env      Variable environment to assign into.
/// @param args     `(filename [, var1, var2, …])`.
/// @param outs     Empty for command form (assign into `env`), or 1+ slot for struct return.
/// @throws Error   On VFS failure, parse failure, or unknown variable.
/// @see save
void load(Engine &engine, Environment &env, keel::ArrayRef<Value> args,
          keel::MutArrayRef<Value> outs);


/// @}
} // namespace numkit::runtime
