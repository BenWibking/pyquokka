# PyQuokka: a vibe-coded prototype of a next-generation multiphysics code

This repository is an executable prototype of the typed graph compiler and
federated native-plugin runtime specified in
`pyquokka_graph_compiler_prototype_plan.md`.

The reference environment is managed by Pixi:

```bash
PIXI_CACHE_DIR=/private/tmp/pyquokka-pixi-cache pixi install
PIXI_CACHE_DIR=/private/tmp/pyquokka-pixi-cache pixi run test
PIXI_CACHE_DIR=/private/tmp/pyquokka-pixi-cache pixi run run-example
PIXI_CACHE_DIR=/private/tmp/pyquokka-pixi-cache pixi run run-vortex-2d
```

The core SDK, upwind operator, Forward Euler integrator, and conserved-mass
diagnostic are separate Python distributions. The 2D task additionally installs
the vortex-Godunov operator. Each plugin builds an
independent native DSO and advertises it through the `pyquokka.plugins` entry
point group.

The optional reference harness runs the 2D case to `t=0.1` beside a built
AMReX `Advection_AmrCore` executable, compares the conserved sum, and uses
AMReX `fcompare` on the common coarse level:

```bash
pixi run python tools/compare_vortex_reference.py \
  /path/to/Advection_AmrCore/main2d.ex \
  /path/to/Advection_AmrCore/inputs \
  /path/to/amrex/Tools/Plotfile/fcompare.ex
```

The current local lock targets macOS arm64 because conda-forge's AMReX 26.08
Linux build requires an x86-64-v3 host.  Linux CI is the intended target for
the ELF-note compatibility test.
