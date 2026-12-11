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

1. **Install and configure Nix (one-time per machine).** Follow the
   [Nix setup guide](nix-setup.md) to install Nix on macOS or Linux, enable
   `nix-command` and `flakes`, configure the `pyquokka` Cachix binary cache in
   `nix-daemon`, and restart the daemon. Skipping daemon cache setup causes Nix
   to ignore `pyquokka.cachix.org` and compile MPICH and AMReX from source.

2. **Enter the development environment and build the 1D extension.** From the
   repository root, enter the pinned Nix shell and build the default
   one-dimensional native extension:

   ```bash
   nix develop
   python -m venv --system-site-packages .venv
   source .venv/bin/activate
   CMAKE_ARGS="-DPYQUOKKA_SPACEDIM=1 -DPYQUOKKA_BUILD_TESTING_MODULE=ON" \
     python -m pip install --no-build-isolation --no-deps -e .
   ```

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

   PyQuokka's native extension is compiled for a particular dimension. When
   working on the two-dimensional configuration, reinstall with
   `-DPYQUOKKA_SPACEDIM=2` or use `cmake --preset 2d-release`; do not mix tests
   and extensions built for different dimensions.

