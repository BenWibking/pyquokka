# Introduction

PyQuokka is an experimental next-generation prototype of
[Quokka](https://quokka-astro.github.io/quokka/) built on
[AMReX](https://amrex-codes.github.io/amrex/). It combines a Python simulation
interface with a native C++ physics-graph compiler and adaptive-mesh-refinement
(AMR) runtime:

- **Python describes the problem.** One Python script selects the spatial
  dimension, domain, AMR settings, compiled C++ physics components, time
  integrator, diagnostics, initial conditions, refinement criteria, and live
  steering callbacks.
- **C++ compiles and runs the simulation.** The native compiler validates every
  contract and lowers the case into a deterministic, inspectable **Execution
  Plan**. The C++ runtime then owns all distributed AMReX mesh state, time
  integration, AMR subcycling and synchronization, diagnostics, plotfiles, and
  checkpoints.

> **Prototype status:** PyQuokka is an active experimental prototype exploring
> whether explicit semantic `Field` declarations, typed resource effects, and a
> constrained native execution program make multiphysics AMR composition safer
> without moving performance-critical work into Python. It is **not yet a
> production replacement for Quokka**.

## Choose your path

This documentation is split into three parts:

| Audience | Start here | What it covers |
| --- | --- | --- |
| **Simulation users** | [User Guide — Quick start](user/quickstart.md) | Installing locally with Nix/Lix or running on HPC via Apptainer, writing Python simulation cases, built-in physics components, CLI commands, plotfiles, and checkpoint/restart. |
| **Contributors & plugin authors** | [Developer Guide — Architecture](architecture.md) | Compiler stages, runtime ownership boundaries, [domain vocabulary](developer/glossary.md), comparison with Quokka/Uintah/Parthenon, building & testing, authoring C++ source plugins, and accepted ADRs. |
| **Architecture reviewers** | [Design Proposals](developer/proposals.md) | Proposals for future capabilities (heterogeneous execution, Local Updates, CuPy/DLPack GPU callbacks, and remaining physics-contract vertical slices beyond [ADR 0003](adr/0003-stronger-physics-contracts.md)). Unaccepted proposals are **not** specifications and do not describe current behavior. |

## Current prototype scope

### Implemented today

- **Backends:** 1D and 2D double-precision CPU builds with MPI-distributed AMReX
  state; both dimensions ship in one installation and are selected at runtime by
  the Python case file.
- **Mesh and AMR:** Periodic Cartesian domains and bounded ratio-2 AMR
  subcycling (`max_level` 0–20) with static or dynamic regridding.
- **Built-in components:**
  - Operators: scalar upwind advection (`org.pyquokka.advection:upwind`) and
    Quokka-derived ideal-gas Euler/HLLC hydrodynamics
    (`org.pyquokka.hydro:euler_hllc`, PLM with Sweby limiter).
  - Integrators: subcycled Forward Euler
    (`org.pyquokka.integrator:subcycled_forward_euler`) and SSP-RK2
    (`org.pyquokka.integrator:ssprk2`).
  - Diagnostics: composite conserved-mass reduction
    (`org.pyquokka.diagnostic:conserved_mass`).
- **Workflows:** Compiler stage inspection (`pyquokka inspect`), offline
  interactive Execution Plan flowcharts (`pyquokka flowchart`), synchronized
  AMReX plotfiles, live steering at safe points, and exact-provenance
  checkpoint/restart.

### Deferred (not yet implemented)

3D builds, non-periodic physical boundary conditions, production GPU execution,
implicit solvers, non-subcycled AMR schedules, PPM reconstruction, dual energy,
first-order flux correction and timestep retry, passive scalars, MHD, dust,
radiation, particles, and checkpoint migration.
