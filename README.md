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
```

One `pip install pyquokka` includes the upwind and ideal-gas Euler/HLLC
Method-of-Lines operators, Forward Euler and SSP-RK2 integrators, and the
conserved-mass diagnostic. External plugins are source
extensions: including one requires rebuilding the PyQuokka wheel rather than
installing a separate binary package. See `docs/plugin-authoring.md`.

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
