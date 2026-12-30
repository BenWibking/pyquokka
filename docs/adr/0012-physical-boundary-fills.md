# ADR 0012: Fill physical boundaries by kind, with one tagged loop per phase

## Status

Proposed for maintainer review. Implemented for 1D and 2D CPU, with both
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
   - Reflecting mirrors the interior and flips the normal vector component.
   - Outflow copies the nearest interior cell if its normal momentum points out of
     the domain. Otherwise it fills as a wall, so nothing flows in. This is the
     rule of Quokka's `setDiodeBCLo` and `setDiodeBCHi`.
2. **A Field declares that it is a vector** with `spatial_vector()`. The runtime
   does not infer it from the component count: a mixture of three materials also
   has three components. With a physical boundary, a Field that has several
   components and is neither a vector nor a family is a contract error. Outflow
   takes the flow direction from the one vector with dimensions of momentum
   density, and it is a contract error if there is not exactly one.
3. **The runtime owns the fill.** `PhysicalBoundary` lists the regions beyond the
   domain for all boxes, grouped by how many faces they lie beyond, and fills each
   group with one `amrex::ParallelFor` over tagged regions. This follows Quokka's
   `TagPhysBCFunct` (quokka-astro/quokka pull request 2452). The rule for each
   cell is AMReX's `FilccCell`. The same object serves every path.
4. **Boundary mass fluxes are exact, and the runtime enforces them.** After the
   operators run, and before the stage update or a flux register sees the result,
   `limit_fluxes` changes the summed fluxes on domain faces:
   - At a wall, or an outflow face that gas is not leaving, every flux that mirror
     symmetry makes zero is set to exactly zero: mass, energy and tangential
     momentum. The normal momentum flux, which is the pressure, is kept.
   - At an outflow face that gas is leaving, a mass flux that points inward is set
     to exactly zero.

   Ghost cells alone do not give this. The mirrored state cancels in exact
   arithmetic, but whether it does so in floating point depends on each solver.
5. **The Execution Plan records boundaries** only if an axis is not periodic, so
   plans of periodic cases do not change.

## Consequences

- One launch per phase instead of one per box and side, which matters on GPUs.
  GPU execution is still deferred and has not been tested.
- Operators need no boundary code, and none can let mass in, whatever it computes.
- Outflow partly reflects subsonic waves. Gas near the boundary that moves inward
  leaves a rarefaction, because nothing replaces it.
- Outflow needs a momentum, so scalar advection cannot use it.
- Zeroing fluxes at a wall assumes no transport through it. Viscous stress or heat
  conduction at a wall would need a rule of its own.
- `limit_fluxes` preserves non-finite (`NaN` and `±Inf`) fluxes instead of
  masking them with `0.0`.
  Clamping an inward mass flux on an open outflow face leaves energy and
  momentum fluxes untouched; this is consistent for TVD-limited PLM with
  zero-gradient ghosts (where consistent Riemann solvers already produce outward
  mass flux), but a non-TVD or diffusive operator that pushes a single material
  inward on an open face would need coupled flux handling.
- `conserved_mass` counts gas that leaves the domain as drift. A ledger of
  boundary fluxes is separate work.

## Difference from Quokka

Quokka gives each problem a host function that launches its own per-cell lambda
after the built-in fill. PyQuokka has no such hook yet, because no operator needs
one. Quokka's diode acts on ghost cells only; PyQuokka also fixes the boundary
fluxes, as in decision 4. A prescribed inflow or a
hydrostatic boundary would be the first consumer, and the tagged regions are what
it would receive.

## Alternatives considered

- **`amrex::PhysBCFunct` with `GpuBndryFuncFab`:** the same values, but one launch
  per box and region.
- **Zero-gradient outflow:** lets gas flow back in.
- **Setting the ghost normal momentum to zero:** does not block inflow, because the
  interior state still carries mass inward in the numerical flux.
- **Relying on ghost cells alone:** blocks inflow only to rounding.
- **Inferring vectors from shape:** wrong for families, as above.

## Verification

- Bit-for-bit agreement with `GpuBndryFuncFab` for walls and for outflow with all
  gas leaving, and with its walls for outflow with all gas moving in. Mixed
  directions match an independent recursion (`test_physical_boundary_fill`).
- Arbitrary fluxes come out exactly zero where required and are otherwise
  untouched (`test_boundary_fluxes_are_exact`). A step with an operator that always
  pushes mass inward lets none in (`test_step_blocks_inflow_from_any_operator`).
- The mass of each material never rises in random flows open on every side.
- A wall agrees to roundoff with the same flow beside its mirror image on a
  periodic domain, on one and two levels.
- Shocks leaving through outflow, shocks reflecting from a wall, and gas moving
  away from a closed side converge to exact Riemann solutions.
