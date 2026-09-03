# PyQuokka: a vibe-coded prototype of a next-generation multiphysics code

This repository is an executable prototype of a typed graph compiler and
native AMR runtime. Physics operators, integrators, and diagnostics use a
versioned source-plugin interface and are compiled into the PyQuokka native
extension.

The reference environment is managed by Pixi:

```bash
PIXI_CACHE_DIR=/private/tmp/pyquokka-pixi-cache pixi install
PIXI_CACHE_DIR=/private/tmp/pyquokka-pixi-cache pixi run test
PIXI_CACHE_DIR=/private/tmp/pyquokka-pixi-cache pixi run run-example
PIXI_CACHE_DIR=/private/tmp/pyquokka-pixi-cache pixi run run-hydro
PIXI_CACHE_DIR=/private/tmp/pyquokka-pixi-cache pixi run run-vortex-2d
```

One `pip install pyquokka` includes the upwind and ideal-gas Euler/HLLC
operators, Forward Euler integrator, and conserved-mass diagnostic. A 2D build
also includes the vortex-Godunov operator. External plugins are source
extensions: including one requires rebuilding the PyQuokka wheel rather than
installing a separate binary package. See `docs/plugin-authoring.md`.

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

## Documentation

The documentation is built with mdBook from the Markdown files in `docs/`:

```bash
pixi run docs
pixi run docs-serve
```

The generated book is written to `book/`.
