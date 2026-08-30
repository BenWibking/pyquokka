# ABOUTME: Builds the PyQuokka SDK: runtime library, plugin SDK target, and _native module.
# ABOUTME: Generates the canonical SDK build identity from the public header tree hash.
cmake_minimum_required(VERSION 3.25)
project(PyQuokkaSDK VERSION 0.1.0 LANGUAGES C CXX)

set(PYQUOKKA_SPACEDIM "1" CACHE STRING
  "AMReX spatial dimension used by this PyQuokka build")
set_property(CACHE PYQUOKKA_SPACEDIM PROPERTY STRINGS 1 2)
if(NOT PYQUOKKA_SPACEDIM MATCHES "^[12]$")
  message(FATAL_ERROR
    "PYQUOKKA_SPACEDIM must be 1 or 2; 3D is not supported by this project")
endif()
set(PYQUOKKA_AMREX_COMPONENT "${PYQUOKKA_SPACEDIM}D")
set(PYQUOKKA_AMREX_TARGET "AMReX::amrex_${PYQUOKKA_SPACEDIM}d")

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

if(DEFINED ENV{CONDA_PREFIX})
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
  set(ENV{PKG_CONFIG_PATH}
    "$ENV{CONDA_PREFIX}/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}")
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(AMReX CONFIG REQUIRED
  COMPONENTS ${PYQUOKKA_AMREX_COMPONENT} MPI DOUBLE)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

file(GLOB_RECURSE PYQUOKKA_PUBLIC_HEADERS
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pyquokka/*.hpp")
list(SORT PYQUOKKA_PUBLIC_HEADERS)
set(_header_material "")
foreach(_header IN LISTS PYQUOKKA_PUBLIC_HEADERS)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/include/${_header}" _header_sha)
  string(APPEND _header_material "${_header}:${_header_sha}\n")
endforeach()
string(SHA256 PYQUOKKA_SDK_HEADER_SHA256 "${_header_material}")

set(PYQUOKKA_SDK_IDENTITY_BASE_JSON
  "{\"abi_definitions\":{\"mpi\":true,\"openmp\":true},\"amrex_version\":\"26.08\",\"backend\":\"CPU\",\"compiler\":\"${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}\",\"cxx_standard\":20,\"dimension\":${PYQUOKKA_SPACEDIM},\"header_sha256\":\"${PYQUOKKA_SDK_HEADER_SHA256}\",\"particle_precision\":\"double\",\"plugin_api_version\":1,\"pyamrex_version\":\"26.08\",\"real_precision\":\"double\",\"sdk_version\":\"${PROJECT_VERSION}\"}")
string(SHA256 PYQUOKKA_SDK_BUILD_ID "${PYQUOKKA_SDK_IDENTITY_BASE_JSON}")
set(PYQUOKKA_SDK_IDENTITY_JSON
  "{\"abi_definitions\":{\"mpi\":true,\"openmp\":true},\"amrex_version\":\"26.08\",\"backend\":\"CPU\",\"compiler\":\"${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}\",\"cxx_standard\":20,\"dimension\":${PYQUOKKA_SPACEDIM},\"header_sha256\":\"${PYQUOKKA_SDK_HEADER_SHA256}\",\"particle_precision\":\"double\",\"plugin_api_version\":1,\"pyamrex_version\":\"26.08\",\"real_precision\":\"double\",\"sdk_build_id\":\"${PYQUOKKA_SDK_BUILD_ID}\",\"sdk_version\":\"${PROJECT_VERSION}\"}")

set(_generated_include "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
file(MAKE_DIRECTORY "${_generated_include}/pyquokka/generated")
configure_file(
  cmake/sdk_build_identity.hpp.in
  "${_generated_include}/pyquokka/generated/sdk_build_identity.hpp"
  @ONLY)

add_library(pyquokka_runtime SHARED
  src/compiler/graph.cpp
  src/runtime/amr_execution.cpp
  src/runtime/amr_hierarchy.cpp
  src/runtime/checkpoint.cpp
  src/runtime/execution_runtime.cpp
  src/runtime/plugin_catalog.cpp
  src/runtime/runtime_environment.cpp
  src/runtime/runtime.cpp)
add_library(PyQuokka::RuntimeABI ALIAS pyquokka_runtime)
target_compile_features(pyquokka_runtime PUBLIC cxx_std_20)
target_include_directories(pyquokka_runtime
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${_generated_include}>"
    "$<INSTALL_INTERFACE:pyquokka/_sdk/include>")
target_include_directories(pyquokka_runtime PRIVATE src/compiler src/runtime)
target_link_libraries(pyquokka_runtime PRIVATE OpenSSL::Crypto
  ${PYQUOKKA_AMREX_TARGET})
set_target_properties(pyquokka_runtime PROPERTIES EXPORT_NAME RuntimeABI)

add_library(pyquokka_plugin_sdk INTERFACE)
add_library(PyQuokka::PluginSDK ALIAS pyquokka_plugin_sdk)
set_target_properties(pyquokka_plugin_sdk PROPERTIES EXPORT_NAME PluginSDK)
target_compile_features(pyquokka_plugin_sdk INTERFACE cxx_std_20)
target_include_directories(pyquokka_plugin_sdk INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${_generated_include}>"
  "$<INSTALL_INTERFACE:pyquokka/_sdk/include>")
target_link_libraries(pyquokka_plugin_sdk INTERFACE pyquokka_runtime
  ${PYQUOKKA_AMREX_TARGET})

pybind11_add_module(_native MODULE
  src/python/amr_driver_bindings.cpp
  src/python/checkpoint_bindings.cpp
  src/python/execution_bindings.cpp
  src/python/pyquokka_module.cpp)
target_compile_features(_native PRIVATE cxx_std_20)
target_link_libraries(_native PRIVATE pyquokka_runtime ${PYQUOKKA_AMREX_TARGET})
target_include_directories(_native PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include" "${_generated_include}"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/compiler"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime")
if(APPLE)
  set_target_properties(_native PROPERTIES INSTALL_RPATH "@loader_path/_sdk/lib")
else()
  set_target_properties(_native PROPERTIES INSTALL_RPATH "$ORIGIN/_sdk/lib")
endif()

install(TARGETS _native LIBRARY DESTINATION pyquokka)
install(TARGETS pyquokka_runtime pyquokka_plugin_sdk
  EXPORT PyQuokkaSDKTargets
  LIBRARY DESTINATION pyquokka/_sdk/lib
  ARCHIVE DESTINATION pyquokka/_sdk/lib)
install(DIRECTORY include/pyquokka DESTINATION pyquokka/_sdk/include)
install(FILES "${_generated_include}/pyquokka/generated/sdk_build_identity.hpp"
  DESTINATION pyquokka/_sdk/include/pyquokka/generated)

configure_package_config_file(
  cmake/PyQuokkaSDKConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/PyQuokkaSDKConfig.cmake"
  INSTALL_DESTINATION pyquokka/_sdk/lib/cmake/PyQuokkaSDK)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/PyQuokkaSDKConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY ExactVersion)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/PyQuokkaSDKConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/PyQuokkaSDKConfigVersion.cmake"
  DESTINATION pyquokka/_sdk/lib/cmake/PyQuokkaSDK)
install(EXPORT PyQuokkaSDKTargets
  NAMESPACE PyQuokka::
  DESTINATION pyquokka/_sdk/lib/cmake/PyQuokkaSDK)

enable_testing()
add_executable(pyquokka_execution_runtime_test EXCLUDE_FROM_ALL
  tests/cpp/test_execution_runtime.cpp)
target_compile_features(pyquokka_execution_runtime_test PRIVATE cxx_std_20)
target_include_directories(pyquokka_execution_runtime_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${_generated_include}"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/compiler"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime")
target_link_libraries(pyquokka_execution_runtime_test PRIVATE
  pyquokka_runtime ${PYQUOKKA_AMREX_TARGET})
add_test(NAME execution-runtime-native
  COMMAND pyquokka_execution_runtime_test)

add_executable(pyquokka_plugin_authoring_test EXCLUDE_FROM_ALL
  tests/cpp/test_plugin_authoring.cpp)
target_compile_features(pyquokka_plugin_authoring_test PRIVATE cxx_std_20)
target_include_directories(pyquokka_plugin_authoring_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${_generated_include}")
target_link_libraries(pyquokka_plugin_authoring_test PRIVATE
  pyquokka_runtime ${PYQUOKKA_AMREX_TARGET})
add_test(NAME plugin-authoring-native
  COMMAND pyquokka_plugin_authoring_test)

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/sdk_identity.json"
  "${PYQUOKKA_SDK_IDENTITY_JSON}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/sdk_identity.json"
  DESTINATION pyquokka/_sdk)
