# PyQuokka: a vibe-coded prototype of a next-generation multiphysics code

This repository is an executable prototype of a typed graph compiler and
native AMR runtime. Physics operators, integrators, and diagnostics use a
versioned source-plugin interface and are compiled into the PyQuokka native
extension.

The reference environment is managed by Pixi:

```bash
pixi install
pixi run test
pixi run run-example
pixi run run-hydro
```

One `pip install pyquokka` includes the upwind and ideal-gas Euler/HLLC
Method-of-Lines operators, Forward Euler and SSP-RK2 integrators, and the
conserved-mass diagnostic. External plugins are source
extensions: including one requires rebuilding the PyQuokka wheel rather than
installing a separate binary package. See `docs/plugin-authoring.md`.

## Documentation

The documentation is built with mdBook from the Markdown files in `docs/`:

```bash
pixi run docs
pixi run docs-serve
```

The generated book is written to `book/`.
