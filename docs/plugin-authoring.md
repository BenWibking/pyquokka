# Authoring a source plugin

PyQuokka plugins are C++ source extensions. They are compiled into the same
native extension as the graph compiler and runtime; PyQuokka does not define or
load a plugin binary ABI. Adding a plugin therefore rebuilds PyQuokka.

## Source interface

Include the major-versioned authoring interface:

```cpp
#include <pyquokka/source/v1/plugin.hpp>

namespace {

struct MyComponent;

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;
  Plugin plugin("org.example.physics", "1.0.0");
  plugin.add(Component::operator_component<MyComponent>(
      "org.example.physics:operator"));
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
```

Source interface version 1 retains the existing typed authoring model:
`Semantic`, `Resource`, `Task`, `Capability`, typed parameters,
`OperatorInvocation`, `ScheduleBuilder`, diagnostic hierarchy views, and AMReX
resolved views. Breaking source changes require a new major-versioned include
directory. A mismatched requested version is rejected at CMake configure time.

Numerical traversal must use AMReX execution primitives. Pointwise work uses
`amrex::ParallelFor`; reductions use AMReX reduction types and the required MPI
collectives. Borrowed views and hierarchy aliases remain callback-scoped.

## Adding a plugin to a build

A plugin source directory supplies `pyquokka-plugin.cmake`:

```cmake
find_package(MyDependency CONFIG REQUIRED)

pyquokka_add_source_plugin(
  SOURCE_INTERFACE 1
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/plugin.cpp"
  INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/include"
  LINK_LIBRARIES MyDependency::MyDependency)
```

Rebuild the PyQuokka wheel with that directory included:

```bash
CMAKE_ARGS="-DPYQUOKKA_EXTRA_PLUGIN_DIRS=/absolute/path/to/my-plugin" \
  python -m pip install . --no-build-isolation --force-reinstall
```

Multiple directories are passed as a semicolon-separated CMake list. The
result is one customized `pyquokka` wheel that replaces the stock build; it is
not a separately installable plugin wheel.

The stock `pip install pyquokka` wheel compiles the base operator, integrator,
and diagnostic sources from this repository. Two-dimensional builds also
compile the vortex-Godunov operator.

## Provenance and restart

The build identity covers the source-interface headers, compiled plugin source
files, compiler, dimension, precision, backend, and AMReX version. Checkpoints
also record the installed native-extension hash, compiled component IDs,
execution-plan hash, and simulation-script hash. A mismatch is rejected before
field data are read.
