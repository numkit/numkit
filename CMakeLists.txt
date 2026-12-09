cmake_minimum_required(VERSION 3.21)
project(numkit VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    add_compile_options(/MP /bigobj)
else()
    add_compile_options(-Wall -Wextra -fPIC)
endif()

option(NUMKIT_WITH_SIMD   "Enable Highway SIMD acceleration" ON)
option(NUMKIT_BUILD_CLI   "Build numkit command-line executable" ON)
option(NUMKIT_BUILD_TESTS "Build GoogleTest suite" ON)

include(FetchContent)

# ── Domain foundation modules (value, sys, math, linalg, ode, optim, dsp, io, hdf5) ──
foreach(_dom_mod value sys math linalg ode optim dsp io hdf5)
    if(NOT TARGET numkit_${_dom_mod})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../${_dom_mod}/CMakeLists.txt")
            message(STATUS "Using local numkit/${_dom_mod} from ${CMAKE_CURRENT_SOURCE_DIR}/../${_dom_mod}")
            add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../${_dom_mod}" _deps/numkit_${_dom_mod})
        else()
            FetchContent_Declare(
                numkit_${_dom_mod}
                GIT_REPOSITORY https://github.com/numkit/${_dom_mod}.git
                GIT_TAG main
            )
            FetchContent_MakeAvailable(numkit_${_dom_mod})
        endif()
    endif()
endforeach()

# ── Pure Engine & Language Runtime: numkit_engine ─────────────────────────
file(GLOB NUMKIT_ENGINE_SOURCES CONFIGURE_DEPENDS
    "src/frontend/*.cpp"
    "src/compiler/*.cpp"
    "src/vm/*.cpp"
    "src/engine/*.cpp"
    "src/lang/*.cpp"
    "src/debug/*.cpp"
    "src/reactive/*.cpp"
)
list(REMOVE_ITEM NUMKIT_ENGINE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/standard_library.cpp")

add_library(numkit_engine STATIC ${NUMKIT_ENGINE_SOURCES})
add_library(numkit::engine ALIAS numkit_engine)

target_include_directories(numkit_engine
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_engine
    PUBLIC
        numkit_value
        numkit_sys
    PRIVATE
        keel::keel
        keel::vmath
)

if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_engine PUBLIC NUMKIT_WITH_SIMD=1)
endif()

# ── Package Manager Add-on: numkit_pkg ────────────────────────────────────
file(GLOB NUMKIT_PKG_SOURCES CONFIGURE_DEPENDS "src/pkg/*.cpp")
add_library(numkit_pkg STATIC ${NUMKIT_PKG_SOURCES})
add_library(numkit::pkg ALIAS numkit_pkg)
target_include_directories(numkit_pkg
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(numkit_pkg
    PUBLIC  numkit_engine
    PRIVATE keel::keel
)

# ── Composition Library: numkit ───────────────────────────────────────────
add_library(numkit STATIC src/engine/standard_library.cpp)
add_library(numkit::numkit ALIAS numkit)
add_library(numkit::core ALIAS numkit)

target_include_directories(numkit
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit
    PUBLIC
        numkit_engine
        numkit_math
        numkit_linalg
        numkit_ode
        numkit_optim
        numkit_dsp
        numkit_io
        numkit_hdf5
    PRIVATE
        numkit_pkg
)

# ── Shared C-ABI Library: numkit_c ────────────────────────────────────────
add_library(numkit_c SHARED
    src/c_api/c_api.cpp
)
add_library(numkit::c ALIAS numkit_c)
target_compile_definitions(numkit_c PRIVATE NUMKIT_C_BUILD=1)
target_include_directories(numkit_c
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(numkit_c
    PUBLIC  numkit_value_c
    PRIVATE numkit ${CMAKE_DL_LIBS}
)
if(APPLE)
    set_target_properties(numkit_c PROPERTIES
        BUILD_RPATH "@loader_path;@loader_path/.."
        INSTALL_RPATH "@loader_path"
    )
elseif(UNIX)
    set_target_properties(numkit_c PROPERTIES
        BUILD_RPATH "$ORIGIN;$ORIGIN/.."
        INSTALL_RPATH "$ORIGIN"
    )
endif()

# ── Executable: numkit CLI / REPL ─────────────────────────────────────────
if(NUMKIT_BUILD_CLI)
    add_executable(numkit_cli apps/numkit/main.cpp)
    set_target_properties(numkit_cli PROPERTIES
        RUNTIME_OUTPUT_NAME numkit
        ARCHIVE_OUTPUT_NAME numkit_cli
    )
    target_link_libraries(numkit_cli PRIVATE numkit numkit_pkg)
    if(MSVC)
        target_link_options(numkit_cli PRIVATE /STACK:8388608)
    endif()
endif()

# ── Testing: numkit_gtest ─────────────────────────────────────────────────
if(NUMKIT_BUILD_TESTS)
    enable_testing()

    if(NOT TARGET GTest::gtest)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()

    set(NUMKIT_TEST_SOURCES
        tests/gtest/main.cpp
        tests/gtest/plugin_loader_test.cpp
        tests/gtest/builtins_test.cpp
        tests/gtest/decomposition_test.cpp
        tests/gtest/lang_test.cpp
        tests/gtest/matrix_test.cpp
        tests/gtest/ops_test.cpp
        tests/gtest/numeric_test.cpp
        tests/gtest/package_manager_test.cpp
        tests/gtest/reactive_session_test.cpp
        tests/gtest/known_bugs_test.cpp
        tests/gtest/wave1_safety_test.cpp
        tests/gtest/wave2_vm_tw_independence_test.cpp
        tests/gtest/wave3_semantics_isolation_test.cpp
        tests/gtest/wave4_perf_and_debloat_test.cpp
        tests/gtest/wave5_production_hardening_test.cpp
        tests/gtest/hdf5_test.cpp
    )

    add_executable(numkit_gtest ${NUMKIT_TEST_SOURCES})
    target_include_directories(numkit_gtest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/gtest/support
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(numkit_gtest PRIVATE
        numkit
        numkit_pkg
        keel::compress
        GTest::gtest
    )
    if(MSVC)
        target_link_options(numkit_gtest PRIVATE /STACK:8388608)
    endif()

    include(GoogleTest)
    gtest_discover_tests(numkit_gtest)

    add_executable(numkit_engine_c_test
        tests/c_api/engine_c_api.cpp
    )
    target_link_libraries(numkit_engine_c_test PRIVATE
        numkit_c
        GTest::gtest_main
    )
    add_test(NAME numkit_engine_c_test COMMAND numkit_engine_c_test)

    add_executable(numkit_cpp_api_test
        tests/cpp_api_test.cpp
    )
    target_link_libraries(numkit_cpp_api_test PRIVATE
        numkit
        GTest::gtest_main
    )
    add_test(NAME numkit_cpp_api_test COMMAND numkit_cpp_api_test)
endif()
