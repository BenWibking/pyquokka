# ABOUTME: Builds one Python package with independent dimension-specific backends.
# ABOUTME: Each backend owns its AMReX library, compiled plugins and build identity.
cmake_minimum_required(VERSION 3.25)
project(PyQuokka VERSION 0.1.0 LANGUAGES C CXX)

set(PYQUOKKA_SPACEDIM "1;2" CACHE STRING
  "Semicolon-separated AMReX spatial dimensions to build (1, 2)")
if(NOT PYQUOKKA_SPACEDIM MATCHES "^[12](;[12])*$")
  message(FATAL_ERROR "PYQUOKKA_SPACEDIM must be 1, 2 or 1;2; 3D is not supported")
endif()
list(REMOVE_DUPLICATES PYQUOKKA_SPACEDIM)
list(TRANSFORM PYQUOKKA_SPACEDIM APPEND "D" OUTPUT_VARIABLE amrex_components)
option(PYQUOKKA_BUILD_TESTING_MODULE
  "Build test-only Python bindings for each enabled backend" OFF)

include(GNUInstallDirs)

if(DEFINED ENV{CONDA_PREFIX})
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
  set(ENV{PKG_CONFIG_PATH}
    "$ENV{CONDA_PREFIX}/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}")
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE _nanobind_cmake_dir
  RESULT_VARIABLE _nanobind_cmake_result)
if(_nanobind_cmake_result EQUAL 0 AND _nanobind_cmake_dir)
  list(PREPEND CMAKE_PREFIX_PATH "${_nanobind_cmake_dir}")
endif()
find_package(nanobind CONFIG REQUIRED)
find_package(AMReX CONFIG REQUIRED
  COMPONENTS ${amrex_components} MPI DOUBLE)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

set(PYQUOKKA_SOURCE_INTERFACE_VERSION 1)

# Register each plugin once, but attach its sources and dependencies directly
# to matching modules. Never share AMReX-dependent objects between dimensions.
foreach(dim IN LISTS PYQUOKKA_SPACEDIM)
  nanobind_add_module(_native_${dim}d NB_STATIC NB_DOMAIN pyquokka_${dim}d
    src/python/amr_driver_bindings.cpp
    src/python/checkpoint_bindings.cpp
    src/python/execution_bindings.cpp
    src/python/fatal_error_bindings.cpp
    src/python/pyquokka_module.cpp)
endforeach()

function(pyquokka_add_source_plugin)
  cmake_parse_arguments(PARSE_ARGV 0 PLUGIN "" "SOURCE_INTERFACE"
    "DIMENSIONS;SOURCES;INCLUDE_DIRECTORIES;LINK_LIBRARIES;PROVENANCE_FILES")
  if(NOT PLUGIN_SOURCE_INTERFACE STREQUAL
      "${PYQUOKKA_SOURCE_INTERFACE_VERSION}")
    message(FATAL_ERROR
      "source plugin requires interface ${PLUGIN_SOURCE_INTERFACE}; "
      "this PyQuokka source tree provides ${PYQUOKKA_SOURCE_INTERFACE_VERSION}")
  endif()
  if(NOT PLUGIN_SOURCES)
    message(FATAL_ERROR "source plugin registered no sources")
  endif()
  if(PLUGIN_UNPARSED_ARGUMENTS OR PLUGIN_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "Invalid arguments to pyquokka_add_source_plugin: ${ARGN}")
  endif()
  foreach(dim IN LISTS PLUGIN_DIMENSIONS)
    if(NOT dim MATCHES "^[123]$")
      message(FATAL_ERROR "Invalid plugin DIMENSIONS entry: ${dim}")
    endif()
  endforeach()
  foreach(dim IN LISTS PYQUOKKA_SPACEDIM)
    if(DEFINED PLUGIN_DIMENSIONS AND NOT dim IN_LIST PLUGIN_DIMENSIONS)
      continue()
    endif()
    set(target _native_${dim}d)
    target_sources(${target} PRIVATE ${PLUGIN_SOURCES})
    target_include_directories(${target} PRIVATE ${PLUGIN_INCLUDE_DIRECTORIES})
    target_link_libraries(${target} PRIVATE ${PLUGIN_LINK_LIBRARIES})
    set_property(TARGET ${target} APPEND PROPERTY PYQUOKKA_PLUGIN_PROVENANCE_FILES
      ${PLUGIN_SOURCES} ${PLUGIN_PROVENANCE_FILES})
  endforeach()
endfunction()

pyquokka_add_source_plugin(SOURCE_INTERFACE 1 SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/advection_upwind.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/gravity_constant.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/hydro_euler.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/hydro_material.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/hydro_material_mixture.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/integrator_forward_euler.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/integrator_ssprk2.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/diagnostic_conserved_mass.cpp"
  PROVENANCE_FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pyquokka/hydro/ideal_gas_hllc.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pyquokka/hydro/material_llf.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pyquokka/hydro/material_mixture.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pyquokka/hydro/two_wave_flux.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pyquokka/hydro/hllc_flux.hpp")
set(PYQUOKKA_EXTRA_PLUGIN_DIRS "" CACHE STRING
  "Semicolon-separated directories containing pyquokka-plugin.cmake")
foreach(_plugin_dir IN LISTS PYQUOKKA_EXTRA_PLUGIN_DIRS)
  get_filename_component(_plugin_dir_abs "${_plugin_dir}" ABSOLUTE)
  if(NOT EXISTS "${_plugin_dir_abs}/pyquokka-plugin.cmake")
    message(FATAL_ERROR
      "source plugin directory has no pyquokka-plugin.cmake: ${_plugin_dir_abs}")
  endif()
  include("${_plugin_dir_abs}/pyquokka-plugin.cmake")
endforeach()

file(GLOB_RECURSE PYQUOKKA_PUBLIC_HEADERS
  CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pyquokka/*.hpp")
list(SORT PYQUOKKA_PUBLIC_HEADERS)
set(_header_material "")
foreach(_header IN LISTS PYQUOKKA_PUBLIC_HEADERS)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/${_header}")
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/include/${_header}" _header_sha)
  string(APPEND _header_material "${_header}:${_header_sha}\n")
endforeach()
string(SHA256 PYQUOKKA_SOURCE_INTERFACE_SHA256 "${_header_material}")

function(pyquokka_build_identity PYQUOKKA_SPACEDIM _generated_include)
  get_target_property(provenance_files _native_${PYQUOKKA_SPACEDIM}d
    PYQUOKKA_PLUGIN_PROVENANCE_FILES)
  set(_plugin_source_abs_files "")
  foreach(_source IN LISTS provenance_files)
    get_filename_component(_source_abs "${_source}" ABSOLUTE
      BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT EXISTS "${_source_abs}")
      message(FATAL_ERROR "plugin provenance file does not exist: ${_source}")
    endif()
    list(APPEND _plugin_source_abs_files "${_source_abs}")
  endforeach()
  list(REMOVE_DUPLICATES _plugin_source_abs_files)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_plugin_source_abs_files})
  set(_plugin_source_shas "")
  foreach(_source_abs IN LISTS _plugin_source_abs_files)
    file(SHA256 "${_source_abs}" _source_sha)
    list(APPEND _plugin_source_shas "${_source_sha}")
  endforeach()
  list(SORT _plugin_source_shas)
  set(_plugin_source_material "")
  foreach(_source_sha IN LISTS _plugin_source_shas)
    string(APPEND _plugin_source_material "${_source_sha}\n")
  endforeach()
  string(SHA256 PYQUOKKA_PLUGIN_SOURCE_SHA256 "${_plugin_source_material}")

  if(NOT AMReX_VERSION)
    message(FATAL_ERROR "AMReX_VERSION was not populated by find_package(AMReX)")
  endif()
  set(PYQUOKKA_BUILD_IDENTITY_BASE_JSON
    "{\"amrex_version\":\"${AMReX_VERSION}\",\"backend\":\"CPU\",\"compiler\":\"${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}\",\"cxx_standard\":20,\"dimension\":${PYQUOKKA_SPACEDIM},\"plugin_source_sha256\":\"${PYQUOKKA_PLUGIN_SOURCE_SHA256}\",\"pyquokka_version\":\"${PROJECT_VERSION}\",\"real_precision\":\"double\",\"source_interface_sha256\":\"${PYQUOKKA_SOURCE_INTERFACE_SHA256}\",\"source_interface_version\":${PYQUOKKA_SOURCE_INTERFACE_VERSION}}")
  string(SHA256 PYQUOKKA_BUILD_ID "${PYQUOKKA_BUILD_IDENTITY_BASE_JSON}")
  set(PYQUOKKA_BUILD_IDENTITY_JSON
    "{\"amrex_version\":\"${AMReX_VERSION}\",\"backend\":\"CPU\",\"build_id\":\"${PYQUOKKA_BUILD_ID}\",\"compiler\":\"${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}\",\"cxx_standard\":20,\"dimension\":${PYQUOKKA_SPACEDIM},\"plugin_source_sha256\":\"${PYQUOKKA_PLUGIN_SOURCE_SHA256}\",\"pyquokka_version\":\"${PROJECT_VERSION}\",\"real_precision\":\"double\",\"source_interface_sha256\":\"${PYQUOKKA_SOURCE_INTERFACE_SHA256}\",\"source_interface_version\":${PYQUOKKA_SOURCE_INTERFACE_VERSION}}")

  file(MAKE_DIRECTORY "${_generated_include}/pyquokka/generated")
  configure_file(
    cmake/build_identity.hpp.in
    "${_generated_include}/pyquokka/generated/build_identity.hpp"
    @ONLY)

  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/${PYQUOKKA_SPACEDIM}d/build_identity.json"
    "${PYQUOKKA_BUILD_IDENTITY_JSON}\n")
endfunction()

enable_testing()
add_custom_target(pyquokka_cpp_tests)
include(cmake/NativeTests.cmake)

foreach(dim IN LISTS PYQUOKKA_SPACEDIM)
  set(suffix "${dim}d")
  set(amrex_target AMReX::amrex_${suffix})
  set(core pyquokka_core_${suffix})
  set(_generated_include "${CMAKE_CURRENT_BINARY_DIR}/${suffix}/generated/include")
  pyquokka_build_identity(${dim} "${_generated_include}")

  add_library(${core} STATIC
    src/common/value.cpp
    src/compiler/canonical.cpp
    src/compiler/contract_validation.cpp
    src/compiler/graph.cpp
    src/compiler/lifecycle_rules.cpp
    src/compiler/lowering.cpp
    src/compiler/schedule_validation.cpp
    src/runtime/amr_execution.cpp
    src/runtime/amr_hierarchy.cpp
    src/runtime/state_interpolater.cpp
    src/runtime/boundary_fill.cpp
    src/runtime/boundary_ledger.cpp
    src/runtime/checkpoint.cpp
    src/runtime/diagnostic_runner.cpp
    src/runtime/execution_runtime.cpp
    src/runtime/flux_register.cpp
    src/runtime/hierarchy_summary.cpp
    src/runtime/mpi_codec.cpp
    src/runtime/parameter_store.cpp
    src/runtime/component_catalog.cpp
    src/runtime/run_logger.cpp
    src/runtime/runtime_environment.cpp
    src/runtime/step_executor.cpp)
  add_library(PyQuokka::Core_${suffix} ALIAS ${core})
  set_target_properties(${core} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_features(${core} PUBLIC cxx_std_20)
  target_include_directories(${core}
    PUBLIC
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
      "$<BUILD_INTERFACE:${_generated_include}>")
  target_include_directories(${core} PRIVATE
    src/common src/compiler src/runtime)
  target_link_libraries(${core} PRIVATE OpenSSL::Crypto
    ${amrex_target})

  set(native _native_${suffix})
  target_compile_definitions(${native} PRIVATE PYQUOKKA_MODULE_NAME=${native})
  target_link_libraries(${native} PRIVATE ${core} ${amrex_target})
  target_include_directories(${native} PRIVATE src/common src/compiler src/runtime)
  install(TARGETS ${native} LIBRARY DESTINATION pyquokka)

  # Test bindings never enter the runtime's build identity.
  if(PYQUOKKA_BUILD_TESTING_MODULE)
    set(testing _testing_${suffix})
    nanobind_add_module(${testing} NB_STATIC NB_DOMAIN pyquokka_${suffix}
      src/python/testing_module.cpp)
    target_compile_definitions(${testing} PRIVATE PYQUOKKA_MODULE_NAME=${testing})
    target_compile_features(${testing} PRIVATE cxx_std_20)
    target_include_directories(${testing} PRIVATE include)
    target_link_libraries(${testing} PRIVATE ${amrex_target})
    install(TARGETS ${testing} LIBRARY DESTINATION pyquokka)
  endif()

  pyquokka_add_native_tests(${suffix} ${core} ${amrex_target})
endforeach()
