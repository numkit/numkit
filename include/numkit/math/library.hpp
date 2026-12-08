/// @file library.hpp
/// @ingroup group_math
// include/numkit/math/library.hpp
//
// Core Mathematical Library installer — wires the `numkit::math` module
// builtins and embedded .m / classdef sources into an Engine.

#pragma once

namespace numkit {

class Engine;

/// @brief Installs the `numkit::math` toolbox functions and M-level helpers.
class MathLibrary
{
public:
    /// Register all `numkit::math` functions and embedded .m / classdef
    /// sources on `engine`.
    static void install(Engine &engine);
};

} // namespace numkit
