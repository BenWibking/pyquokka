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

1. **Install and configure Lix/Nix (one-time per machine).** Follow the
   [Nix setup guide](nix-setup.md) to install Lix (a drop-in Nix implementation
   with flakes enabled by default) and configure the `pyquokka` Cachix binary
   cache in a single command on macOS or Linux. Skipping cache setup causes Nix
   to ignore `pyquokka.cachix.org` and compile MPICH and AMReX from source.

2. **Build both native backends.** From the repository root:

   ```bash
   nix develop
   make
   ```

   The shell provides a local Python environment backed by Nix. `make`
   installs PyQuokka in editable mode with its test bindings. Rerun it after
   changing native code; Python-only edits need no rebuild.

3. **Inspect a compiled case before running it.** This prints the Execution
   Plan for the AMR advection example and exposes the distinction between the
   Python case description and the native program that will execute:

   ```bash
   pyquokka inspect examples/advection_amr.py --stage execution
   ```

4. **Run the smallest examples.** Start with scalar advection, then try the
   ideal-gas Euler/HLLC acoustic-wave case:

   ```bash
   pyquokka run examples/advection_amr.py
   pyquokka run examples/hydro_acoustic.py
   ```

   Their case descriptions are
   [`examples/advection_amr.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/advection_amr.py)
   and
   [`examples/hydro_acoustic.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/hydro_acoustic.py).

5. **Build the mental model.** Read [Architecture](architecture.md) for the
   implemented ownership boundaries and runtime invariants. Then use
   [How PyQuokka differs from Quokka, Uintah, and Parthenon](architecture-comparison.md)
   to place those choices in context. The pages marked “proposal for review”
   describe possible future designs, not current behavior.

6. **Trace one component end to end.** Read [Plugin authoring](plugin-authoring.md),
   find the component selected by an example, and follow its Field and Task
   declarations into the inspected plan. This is the most direct route to
   understanding which responsibilities belong to a physics component and
   which belong to the compiler and runtime.

7. **Run the test suite before changing contracts.** Run the Python tests in
   your active environment or run the full hermetic Nix check suite:

   ```bash
   python -m pytest -q
   # or run all 1D/2D C++, Python, and docs checks via Nix:
   nix flake check
   ```

   Both dimensions are installed together. The first simulation you compile
   selects the AMReX backend for that Python process. Use a new process to
   change dimensions, not a new build. For example, run
   `pyquokka inspect examples/hydro_richtmeyer_meshkov.py --stage execution`
   to inspect a 2D case.
