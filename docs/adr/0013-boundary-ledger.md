# ADR 0013: Record what leaves through each side of the domain

## Status

Proposed for maintainer review. Implemented, with the `conserved_mass` diagnostic
and the run result as consumers.

## Context

With outflow boundaries ([ADR 0012](0012-physical-boundary-fills.md)), the mass in
the domain falls, so a conservation check could not tell escaping gas from an
error. An isolated collision also needs the amount of material that escaped.

## Decision

1. The runtime keeps a **Boundary Ledger**: for each state component, axis and
   side, the time integral of the outward flux over that side since the start of
   the run.
2. It sums the same time-weighted face fluxes that the stage updates applied and
   the flux registers receive, after boundary limits. A face counts only if its
   cell is not covered by a finer level, because averaging down replaces covered
   cells with that level's result.
3. Ranks add up locally. One reduction per coarse step, before diagnostics, makes
   the totals global. Periodic domains do nothing.
4. The ledger is part of the evolved state. Checkpoints store it in
   `BoundaryOutflow.json`, and the checkpoint schema becomes version 6.
5. Consumers:
   - `conserved_mass` reports `outflow` and measures drift of `mass + outflow`
     via scalar-only `invocation.boundary_outflow(field)`.
   - `RunResult.boundary_outflow[field]` returns a read-only
     `FieldBoundaryOutflow` accessed by named axis (`"x"`, `"y"`), side
     (`"lower"`, `"upper"`), `.total`, and `.member(name)` for Field Families
     (ADR 0008, ADR 0009).

This is not the conservation ledger proposed in
[stronger physics contracts](../stronger-physics-contracts-design.md), which
describes exchanges between gas and particles.

## Consequences

- Volume integral plus outflow is constant to roundoff for every component, on any
  number of levels and across regrids, if there are no Local Sources. Sources are
  not recorded, so a run with gravity needs its own accounting for momentum and
  energy. Mass still closes.
- Closed sides record exactly zero mass and energy, and the impulse on the side.
- Version 5 checkpoints cannot be restarted.
- Results of a restarted run match bit for bit on the same number of ranks. Totals
  can differ in the last bits between rank counts, like any reduction.
- Each sum is one launch per box, side and component. That is fine on CPUs and
  should be revisited when GPU execution is supported.

## Alternatives considered

- **Difference of volume integrals:** gives no split by side, and cannot detect a
  conservation error, because the error would be counted as outflow.
- **Accumulate in each diagnostic:** diagnostics see states, not fluxes, and may
  run less often than every step.
- **Sum coarse fluxes only:** wrong wherever a fine level touches the boundary.

## Verification

`tests/test_boundary_ledger.py`: budgets for three operators, four mixes of sides
and up to three levels with moving grids; exact fluxes through one side; the
impulse on a wall; and a bitwise restart. `tests/mpi_smoke.py` repeats the budget
and restart on two ranks, which is the only check that sees a missing reduction. A
native test compares the ledger with a direct sum over uncovered faces.
