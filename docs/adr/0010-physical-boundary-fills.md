# ADR 0010: Fill physical boundaries by kind, with one tagged loop per phase

## Status

Proposed for maintainer review. Implemented for 1D and 2D CPU, with the three
hydro operators as consumers.

## Context

Shock tubes, a hydrostatic column and an isolated collision all need domains that
do not wrap around. Until now every axis had to be periodic: hydro operators
stopped otherwise, and other operators would have read unset ghost cells.

A fill has to happen on every path that produces ghost cells: same-level fills,
time-interpolated fine fills, new fine levels and regrids. It also has to know
which component of a Field a wall flips.

## Decision

1. **The case file names a kind for each side of each axis.**
   `qk.Domain(boundaries=...)` takes `qk.Boundary.OUTFLOW` or
   `qk.Boundary.REFLECTING`. A non-periodic axis without a pair is an error.
   - Outflow copies the nearest interior cell (zero gradient).
   - Reflecting mirrors the interior and flips the normal vector component.
2. **A Field declares that it is a vector** with `spatial_vector()`. The runtime
   does not infer it from the component count: a mixture of three materials also
   has three components. With a wall, a Field that has several components and is
   neither a vector nor a family is a contract error.
3. **The runtime owns the fill.** `PhysicalBoundary` lists the regions beyond the
   domain for all boxes, grouped by how many faces they lie beyond, and fills each
   group with one `amrex::ParallelFor` over tagged regions. This follows Quokka's
   `TagPhysBCFunct` (quokka-astro/quokka pull request 2452). The rule for each
   cell is AMReX's `FilccCell`. The same object serves every path.
4. **The Execution Plan records boundaries** only if an axis is not periodic, so
   plans of periodic cases do not change.

## Consequences

- One launch per phase instead of one per box and side, which matters on GPUs.
  GPU execution is still deferred and has not been tested.
- Operators need no boundary code.
- Zero-gradient outflow lets gas flow back in if the velocity at the boundary
  points inward, and partly reflects subsonic waves.
- `conserved_mass` counts gas that leaves the domain as drift. A ledger of
  boundary fluxes is separate work.

## Difference from Quokka

Quokka gives each problem a host function that launches its own per-cell lambda
after the built-in fill. PyQuokka has no such hook yet, because no operator needs
one: both kinds here are built-in AMReX rules. A prescribed inflow or a
hydrostatic boundary would be the first consumer, and the tagged regions are what
it would receive.

## Alternatives considered

- **`amrex::PhysBCFunct` with `GpuBndryFuncFab`:** the same values, but one launch
  per box and region.
- **Prescribing wall fluxes instead of ghost cells:** exact for a wall, but every
  operator would need its own code, and reconstruction still needs ghost cells.
- **Inferring vectors from shape:** wrong for families, as above.

## Verification

- Bit-for-bit agreement with `GpuBndryFuncFab` for every mix of periodic, outflow
  and wall axes (`test_physical_boundary_matches_amrex`).
- A wall agrees to roundoff with the same flow beside its mirror image on a
  periodic domain, on one and two levels.
- Shocks leaving through outflow and reflecting from a wall converge to exact
  Riemann solutions.
