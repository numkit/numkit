#pragma once

#include <keel/array.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/value.hpp>

namespace numkit {
class Engine;
}

namespace numkit::lang {

/// Register all language runtime builtins and classes on an Engine.
void install(Engine &engine);

/// Process environment variable access (`setenv` / `getenv`).
void setenv(keel::StringRef name, keel::StringRef value = "");
keel::String getenv(keel::StringRef name);
Value getenv(const Value &name, keel::Allocator *mr = nullptr);

/// Language reserved keywords and identifier predicates (`iskeyword` / `isvarname`).
const keel::Array<keel::String> &keywords();
bool iskeyword(keel::StringRef name);
Value iskeyword(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
bool isvarname(keel::StringRef name);
Value isvarname(const Value &a, keel::Allocator *mr = nullptr);
Value isvarname(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

} // namespace numkit::lang
