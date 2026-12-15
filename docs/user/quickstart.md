# Quick start

This page walks through getting PyQuokka running, inspecting a compiled
Execution Plan, and running the included 1D and 2D examples.

## 1. Choose how to install or run PyQuokka

PyQuokka is distributed in two ways:

- **Local workstation (Apple Silicon macOS or Linux):** Use the Nix flake and
  prebuilt Cachix binary cache.
  1. Complete the one-time [Nix and Lix setup](../nix-setup.md) so flakes and
     `https://pyquokka.cachix.org` are configured (otherwise Nix compiles MPICH
     and AMReX from source).
  2. From the repository root, enter the development shell and build an editable
     installation containing both the 1D and 2D native backends:

     ```bash
     nix develop
     make
     ```

     `make` compiles and installs both 1D and 2D backends into the shell's local
     virtual environment. Python edits take effect immediately; rerun `make`
     only after changing C++ code. (Use `make 1d` or `make 2d` if you only want
     one dimension locally.)
- **HPC cluster (Linux):** Pull the prebuilt OCI image with Apptainer—no Nix
  installation is required on the cluster. See
  [HPC and containers (Apptainer)](hpc-and-containers.md) for MPI configuration
  and cluster usage.

## 2. Inspect a compiled Execution Plan

Before running a simulation, you can compile a Python case file and inspect the
native Execution Plan without evolving the mesh:

```bash
pyquokka inspect examples/advection_amr.py --stage execution
```

To explore the compiled plan visually as an interactive HTML diagram in your
browser:

```bash
pyquokka flowchart examples/advection_amr.py
```

On a headless machine or cluster, pass `--no-open -o plan.html` to save a
self-contained HTML file you can copy locally and open in any browser.

## 3. Run the included examples

Start with the 1D AMR scalar-advection example, then run the 1D Euler
acoustic-wave case and the 2D Richtmyer–Meshkov case from the **same**
installation—no rebuild is needed to switch dimensions or physics:

```bash
pyquokka run examples/advection_amr.py
pyquokka run examples/hydro_acoustic.py
pyquokka run examples/hydro_richtmeyer_meshkov.py
```

You can also run any case across multiple MPI ranks:

```bash
mpiexec -n 2 pyquokka run examples/advection_amr.py
```

View the example scripts on GitHub:

- [`examples/advection_amr.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/advection_amr.py) — 1D AMR upwind advection with conserved-mass diagnostics and live steering.
- [`examples/hydro_acoustic.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/hydro_acoustic.py) — 1D ideal-gas Euler/HLLC acoustic wave with SSP-RK2 and plotfile output.
- [`examples/hydro_richtmeyer_meshkov.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/hydro_richtmeyer_meshkov.py) — 2D periodic Richtmyer–Meshkov hydro problem.

> **One dimension per Python process:** Both 1D and 2D backends are installed
> together, and `import pyquokka` does not lock a dimension. The first
> simulation compile, component catalog query, or checkpoint check selects a
> single AMReX backend for the lifetime of that Python process. Use a separate
> process (each `pyquokka` CLI invocation is its own process) when switching
> between 1D and 2D.

## Next steps

- Learn how to configure domains, AMR, callbacks, and live steering in
  [Writing a simulation case](writing-simulations.md).
- Browse the available physics operators, integrators, and diagnostics in
  [Built-in components](built-in-components.md).
- Explore all CLI commands, logging flags, plotfiles, and checkpoint/restart
  rules in [CLI, outputs, and checkpoints](cli-and-outputs.md).
- Looking to build C++ physics plugins or modify the compiler/runtime? Head to
  the [Developer Guide](../architecture.md).
