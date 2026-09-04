# Introduction

PyQuokka is an executable prototype of a typed physics-graph compiler and a
native adaptive-mesh-refinement runtime built on AMReX. A simulation case uses
Python to select compiled C++ physics operators, integrators, and diagnostics
and to provide small leaf callbacks; the native compiler validates those
declarations and lowers them into an inspectable, deterministic Execution Plan.
C++ then owns the distributed mesh state, time integration, AMR subcycling and
synchronization, diagnostics, and checkpoints. The project is exploring
whether explicit semantic Fields, resource effects, and a constrained runtime
program can make multiphysics composition safer without moving
performance-critical execution into Python. It is currently a deliberately
limited prototype rather than a replacement for production Quokka.

## Suggested first steps

1. **Install the development environment.** From the repository root, create
   the pinned environment and build the default one-dimensional native
   extension:

   ```bash
   pixi install
   pixi run install
   ```

2. **Inspect a compiled case before running it.** This prints the Execution
   Plan for the AMR advection example and exposes the distinction between the
   Python case description and the native program that will execute:

   ```bash
   pixi run inspect
   ```

3. **Run the smallest examples.** Start with scalar advection, then try the
   ideal-gas Euler/HLLC acoustic-wave case:

   ```bash
   pixi run run-example
   pixi run run-hydro
   ```

   Their case descriptions are
   [`examples/advection_amr.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/advection_amr.py)
   and
   [`examples/hydro_acoustic.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/hydro_acoustic.py).

4. **Build the mental model.** Read [Architecture](architecture.md) for the
   implemented ownership boundaries and runtime invariants. Then use
   [How PyQuokka differs from Quokka, Uintah, and Parthenon](architecture-comparison.md)
   to place those choices in context. The pages marked “proposal for review”
   describe possible future designs, not current behavior.

5. **Trace one component end to end.** Read [Plugin authoring](plugin-authoring.md),
   find the component selected by an example, and follow its Field and Task
   declarations into the inspected plan. This is the most direct route to
   understanding which responsibilities belong to a physics component and
   which belong to the compiler and runtime.

6. **Run the test suite before changing contracts.** The default suite rebuilds
   the editable extension and exercises the Python-facing behavior:

   ```bash
   pixi run test
   ```

   PyQuokka's native extension is compiled for a particular dimension. Use
   `pixi run install-2d` and `pixi run test-2d` when working on the two-dimensional
   configuration; do not mix tests and extensions built for different
   dimensions.

