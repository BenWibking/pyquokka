# ABOUTME: Builds one PyQuokka native extension with its compiled source plugins.
# ABOUTME: Generates a build identity covering the source interface and build configuration.
cmake_minimum_required(VERSION 3.25)
project(PyQuokka VERSION 0.1.0 LANGUAGES C CXX)

set(PYQUOKKA_SPACEDIM "1" CACHE STRING
  "AMReX spatial dimension used by this PyQuokka build")
set_property(CACHE PYQUOKKA_SPACEDIM PROPERTY STRINGS 1 2)
if(NOT PYQUOKKA_SPACEDIM MATCHES "^[12]$")
  message(FATAL_ERROR
    "PYQUOKKA_SPACEDIM must be 1 or 2; 3D is not supported by this project")
endif()
set(PYQUOKKA_AMREX_COMPONENT "${PYQUOKKA_SPACEDIM}D")
set(PYQUOKKA_AMREX_TARGET "AMReX::amrex_${PYQUOKKA_SPACEDIM}d")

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
  COMPONENTS ${PYQUOKKA_AMREX_COMPONENT} MPI DOUBLE)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

set(PYQUOKKA_SOURCE_INTERFACE_VERSION 1)

function(pyquokka_add_source_plugin)
  cmake_parse_arguments(PARSE_ARGV 0 PLUGIN "" "SOURCE_INTERFACE"
    "SOURCES;INCLUDE_DIRECTORIES;LINK_LIBRARIES;PROVENANCE_FILES")
  if(NOT PLUGIN_SOURCE_INTERFACE STREQUAL
      "${PYQUOKKA_SOURCE_INTERFACE_VERSION}")
    message(FATAL_ERROR
      "source plugin requires interface ${PLUGIN_SOURCE_INTERFACE}; "
      "this PyQuokka source tree provides ${PYQUOKKA_SOURCE_INTERFACE_VERSION}")
  endif()
  if(NOT PLUGIN_SOURCES)
    message(FATAL_ERROR "source plugin registered no sources")
  endif()
  set_property(GLOBAL APPEND PROPERTY PYQUOKKA_COMPILED_PLUGIN_SOURCES
    ${PLUGIN_SOURCES})
  set_property(GLOBAL APPEND PROPERTY PYQUOKKA_PLUGIN_PROVENANCE_FILES
    ${PLUGIN_SOURCES} ${PLUGIN_PROVENANCE_FILES})
  set_property(GLOBAL APPEND PROPERTY PYQUOKKA_PLUGIN_INCLUDE_DIRECTORIES
    ${PLUGIN_INCLUDE_DIRECTORIES})
  set_property(GLOBAL APPEND PROPERTY PYQUOKKA_PLUGIN_LINK_LIBRARIES
    ${PLUGIN_LINK_LIBRARIES})
endfunction()

pyquokka_add_source_plugin(SOURCE_INTERFACE 1 SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/advection_upwind.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/hydro_euler.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/integrator_forward_euler.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/integrator_ssprk2.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/plugins/diagnostic_conserved_mass.cpp"
  PROVENANCE_FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pyquokka/hydro/ideal_gas_hllc.hpp")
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
get_property(PYQUOKKA_COMPILED_PLUGIN_SOURCES GLOBAL PROPERTY
  PYQUOKKA_COMPILED_PLUGIN_SOURCES)
get_property(PYQUOKKA_PLUGIN_INCLUDE_DIRECTORIES GLOBAL PROPERTY
  PYQUOKKA_PLUGIN_INCLUDE_DIRECTORIES)
get_property(PYQUOKKA_PLUGIN_LINK_LIBRARIES GLOBAL PROPERTY
  PYQUOKKA_PLUGIN_LINK_LIBRARIES)
get_property(PYQUOKKA_PLUGIN_PROVENANCE_FILES GLOBAL PROPERTY
  PYQUOKKA_PLUGIN_PROVENANCE_FILES)

file(GLOB_RECURSE PYQUOKKA_PUBLIC_HEADERS
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pyquokka/*.hpp")
list(SORT PYQUOKKA_PUBLIC_HEADERS)
set(_header_material "")
foreach(_header IN LISTS PYQUOKKA_PUBLIC_HEADERS)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/include/${_header}" _header_sha)
  string(APPEND _header_material "${_header}:${_header_sha}\n")
endforeach()
string(SHA256 PYQUOKKA_SOURCE_INTERFACE_SHA256 "${_header_material}")

set(_plugin_source_abs_files "")
foreach(_source IN LISTS PYQUOKKA_PLUGIN_PROVENANCE_FILES)
  get_filename_component(_source_abs "${_source}" ABSOLUTE
    BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  if(NOT EXISTS "${_source_abs}")
    message(FATAL_ERROR "plugin provenance file does not exist: ${_source}")
  endif()
  list(APPEND _plugin_source_abs_files "${_source_abs}")
endforeach()
list(REMOVE_DUPLICATES _plugin_source_abs_files)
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

set(_generated_include "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
file(MAKE_DIRECTORY "${_generated_include}/pyquokka/generated")
configure_file(
  cmake/build_identity.hpp.in
  "${_generated_include}/pyquokka/generated/build_identity.hpp"
  @ONLY)

add_library(pyquokka_core STATIC
  src/common/value.cpp
  src/compiler/canonical.cpp
  src/compiler/contract_validation.cpp
  src/compiler/graph.cpp
  src/compiler/lowering.cpp
  src/compiler/schedule_validation.cpp
  src/runtime/amr_execution.cpp
  src/runtime/amr_hierarchy.cpp
  src/runtime/checkpoint.cpp
  src/runtime/diagnostic_runner.cpp
  src/runtime/execution_runtime.cpp
  src/runtime/flux_register.cpp
  src/runtime/hierarchy_summary.cpp
  src/runtime/mpi_codec.cpp
  src/runtime/parameter_store.cpp
  src/runtime/component_catalog.cpp
  src/runtime/runtime_environment.cpp
  src/runtime/step_executor.cpp)
add_library(PyQuokka::Core ALIAS pyquokka_core)
set_target_properties(pyquokka_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(pyquokka_core PUBLIC cxx_std_20)
target_include_directories(pyquokka_core
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${_generated_include}>")
target_include_directories(pyquokka_core PRIVATE
  src/common src/compiler src/runtime)
target_link_libraries(pyquokka_core PRIVATE OpenSSL::Crypto
  ${PYQUOKKA_AMREX_TARGET})

nanobind_add_module(_native NB_STATIC
  ${PYQUOKKA_COMPILED_PLUGIN_SOURCES}
  src/python/amr_driver_bindings.cpp
  src/python/checkpoint_bindings.cpp
  src/python/execution_bindings.cpp
  src/python/pyquokka_module.cpp)
target_compile_features(_native PRIVATE cxx_std_20)
target_link_libraries(_native PRIVATE pyquokka_core ${PYQUOKKA_AMREX_TARGET})
target_include_directories(_native PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include" "${_generated_include}"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/compiler"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime"
  ${PYQUOKKA_PLUGIN_INCLUDE_DIRECTORIES})
target_link_libraries(_native PRIVATE ${PYQUOKKA_PLUGIN_LINK_LIBRARIES})
install(TARGETS _native LIBRARY DESTINATION pyquokka)

# Test-only batched kernel entry points for property-based tests. It is kept
# out of _native so test bindings never enter the runtime's build identity.
option(PYQUOKKA_BUILD_TESTING_MODULE
  "Build the pyquokka._testing module used by property-based tests" OFF)
if(PYQUOKKA_BUILD_TESTING_MODULE)
  nanobind_add_module(_testing NB_STATIC src/python/testing_module.cpp)
  target_compile_features(_testing PRIVATE cxx_std_20)
  target_include_directories(_testing PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(_testing PRIVATE ${PYQUOKKA_AMREX_TARGET})
  install(TARGETS _testing LIBRARY DESTINATION pyquokka)
endif()

enable_testing()
add_executable(pyquokka_execution_runtime_test EXCLUDE_FROM_ALL
  tests/cpp/test_execution_runtime.cpp)
target_compile_features(pyquokka_execution_runtime_test PRIVATE cxx_std_20)
target_include_directories(pyquokka_execution_runtime_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${_generated_include}"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/compiler"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime")
target_link_libraries(pyquokka_execution_runtime_test PRIVATE
  pyquokka_core ${PYQUOKKA_AMREX_TARGET})
add_test(NAME execution-runtime-native
  COMMAND pyquokka_execution_runtime_test)

add_executable(pyquokka_source_plugin_authoring_test EXCLUDE_FROM_ALL
  tests/cpp/test_plugin_authoring.cpp)
target_compile_features(pyquokka_source_plugin_authoring_test PRIVATE cxx_std_20)
target_include_directories(pyquokka_source_plugin_authoring_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime"
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${_generated_include}")
target_link_libraries(pyquokka_source_plugin_authoring_test PRIVATE
  pyquokka_core ${PYQUOKKA_AMREX_TARGET})
add_test(NAME source-plugin-authoring-native
  COMMAND pyquokka_source_plugin_authoring_test)

add_executable(pyquokka_hydro_test EXCLUDE_FROM_ALL
  tests/cpp/test_hydro.cpp)
target_compile_features(pyquokka_hydro_test PRIVATE cxx_std_20)
target_include_directories(pyquokka_hydro_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(pyquokka_hydro_test PRIVATE ${PYQUOKKA_AMREX_TARGET})
add_test(NAME hydro-native COMMAND pyquokka_hydro_test)

add_executable(pyquokka_compiler_contracts_test EXCLUDE_FROM_ALL
  tests/cpp/test_compiler_contracts.cpp)
target_compile_features(pyquokka_compiler_contracts_test PRIVATE cxx_std_20)
target_include_directories(pyquokka_compiler_contracts_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/compiler"
  "${_generated_include}")
target_link_libraries(pyquokka_compiler_contracts_test PRIVATE pyquokka_core)
add_test(NAME compiler-contracts-native
  COMMAND pyquokka_compiler_contracts_test)

# Native tests use assert for both checks and callback invocations, including
# when the extension itself is built in Release mode.
foreach(_test
  pyquokka_execution_runtime_test
  pyquokka_source_plugin_authoring_test
  pyquokka_hydro_test
  pyquokka_compiler_contracts_test)
  target_compile_options(${_test} PRIVATE
    $<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-UNDEBUG>)
endforeach()

add_custom_target(pyquokka_cpp_tests
  DEPENDS
    pyquokka_execution_runtime_test
    pyquokka_source_plugin_authoring_test
    pyquokka_hydro_test
    pyquokka_compiler_contracts_test)

function(pyquokka_abort_test name target scenario expected)
  add_test(NAME ${name}
    COMMAND ${Python_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/assert_abort.py"
      "${expected}" $<TARGET_FILE:${target}> "${scenario}")
  set_tests_properties(${name} PROPERTIES TIMEOUT 40)
endfunction()

pyquokka_abort_test(abort-operator-status pyquokka_execution_runtime_test
  operator_status "status 17")
pyquokka_abort_test(abort-operator-exception pyquokka_execution_runtime_test
  operator_exception "injected native operator exception")
pyquokka_abort_test(abort-timestep-nan pyquokka_execution_runtime_test
  timestep_nan "invalid timestep")
pyquokka_abort_test(abort-borrowed-environment pyquokka_execution_runtime_test
  borrowed_abort "injected borrowed-environment abort")
pyquokka_abort_test(abort-invalid-session pyquokka_execution_runtime_test
  invalid_session "compiled component has no invocation table")
pyquokka_abort_test(abort-restart-metadata pyquokka_execution_runtime_test
  restart_metadata "checkpoint contains unknown diagnostic state")
pyquokka_abort_test(abort-checkpoint-collision pyquokka_execution_runtime_test
  checkpoint_collision "checkpoint already exists")
pyquokka_abort_test(abort-plugin-exception pyquokka_source_plugin_authoring_test
  callback_exception "injected plugin exception")
set(_expected_unknown_task "unknown task id")
set(_expected_missing_task "missing task id")
set(_expected_parameter_kind "parameter kind mismatch")
set(_expected_diagnostic_state "diagnostic state size mismatch")
foreach(_scenario unknown_task missing_task parameter_kind diagnostic_state)
  pyquokka_abort_test(abort-plugin-${_scenario} pyquokka_source_plugin_authoring_test
    ${_scenario} "${_expected_${_scenario}}")
endforeach()
add_test(NAME borrowed-environment-restoration
  COMMAND pyquokka_execution_runtime_test borrowed_restore)

set(_expected_operator_status "rank 1, status 17")
set(_expected_operator_exception "injected native operator exception")
set(_expected_timestep_nan "invalid timestep")
set(_expected_borrowed_abort "injected borrowed-environment abort")
foreach(_scenario operator_status operator_exception timestep_nan borrowed_abort)
  add_test(NAME abort-mpi-${_scenario}
    COMMAND ${Python_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/assert_abort.py"
      "${_expected_${_scenario}}" ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
      $<TARGET_FILE:pyquokka_execution_runtime_test> ${_scenario})
  set_tests_properties(abort-mpi-${_scenario} PROPERTIES TIMEOUT 40)
endforeach()

pyquokka_abort_test(abort-unsynchronized-read pyquokka_execution_runtime_test
  unsynchronized_read "hierarchy read precedes AMR synchronization")

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/build_identity.json"
  "${PYQUOKKA_BUILD_IDENTITY_JSON}\n")
