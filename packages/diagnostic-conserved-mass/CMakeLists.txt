cmake_minimum_required(VERSION 3.25)
project(PyQuokkaDiagnosticConservedMass VERSION 0.1.0 LANGUAGES C CXX)

if(DEFINED ENV{CONDA_PREFIX})
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
  set(ENV{PKG_CONFIG_PATH}
    "$ENV{CONDA_PREFIX}/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}")
endif()

find_package(Python REQUIRED COMPONENTS Interpreter)
if(NOT PYQUOKKA_SDK_PREFIX)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import pyquokka; print(pyquokka.sdk_prefix())"
    OUTPUT_VARIABLE PYQUOKKA_SDK_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
endif()
find_package(PyQuokkaSDK 0.1.0 EXACT CONFIG REQUIRED
  PATHS "${PYQUOKKA_SDK_PREFIX}/lib/cmake/PyQuokkaSDK" NO_DEFAULT_PATH)

add_library(pyquokka_diagnostic_conserved_mass MODULE src/plugin.cpp)
target_link_libraries(pyquokka_diagnostic_conserved_mass PRIVATE PyQuokka::PluginSDK)
target_compile_features(pyquokka_diagnostic_conserved_mass PRIVATE cxx_std_20)
set_target_properties(pyquokka_diagnostic_conserved_mass PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "pyquokka_diagnostic_conserved_mass"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
if(APPLE)
  set_target_properties(pyquokka_diagnostic_conserved_mass PROPERTIES
    INSTALL_RPATH "@loader_path/../../pyquokka/_sdk/lib")
else()
  set_target_properties(pyquokka_diagnostic_conserved_mass PROPERTIES
    INSTALL_RPATH "$ORIGIN/../../pyquokka/_sdk/lib")
endif()
install(TARGETS pyquokka_diagnostic_conserved_mass
  LIBRARY DESTINATION pyquokka_diagnostic_conserved_mass/_native)
