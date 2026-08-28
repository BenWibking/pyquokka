cmake_minimum_required(VERSION 3.25)
project(PyQuokkaIntegratorForwardEuler VERSION 0.1.0 LANGUAGES C CXX)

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

add_library(pyquokka_integrator_forward_euler MODULE src/plugin.cpp)
target_link_libraries(pyquokka_integrator_forward_euler PRIVATE PyQuokka::PluginSDK)
target_compile_features(pyquokka_integrator_forward_euler PRIVATE cxx_std_20)
set_target_properties(pyquokka_integrator_forward_euler PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "pyquokka_integrator_forward_euler"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
if(APPLE)
  set_target_properties(pyquokka_integrator_forward_euler PROPERTIES
    INSTALL_RPATH "@loader_path/../../pyquokka/_sdk/lib")
else()
  set_target_properties(pyquokka_integrator_forward_euler PROPERTIES
    INSTALL_RPATH "$ORIGIN/../../pyquokka/_sdk/lib")
endif()
install(TARGETS pyquokka_integrator_forward_euler
  LIBRARY DESTINATION pyquokka_integrator_forward_euler/_native)
