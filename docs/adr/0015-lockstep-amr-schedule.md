# ADR 0015: Advance all AMR levels with one timestep

## Status

Proposed for maintainer review. Not implemented. Would amend
[ADR 0014](0014-split-sources-and-gravity.md) for this schedule only.
[ADR 0002](0002-bounded-amr-subcycles.md) stays in force for subcycled runs.

## Context

The giant-impact plan runs Quokka with `do_subcycle = 0`: every level takes the same
timestep. Two later slices need this:

- **Self-gravity** is one Poisson solve over the whole hierarchy, so every level must be
  at the same time. Quokka refuses to solve with subcycling on.
- **Retry** is simpler if a failed step is rejected for the whole hierarchy.

`qk.AMR(subcycling=False)` exists, but both integrators reject it.

Constant gravity is the first consumer. With subcycling, a coarse level finishes its
step before its finer level starts, so the levels cannot be kicked together. ADR 0014
therefore corrects the coarse data before every fine ghost fill, sometimes with a
negative timestep, which only a reversible source allows.

This ADR calls the new schedule **lockstep**. "Synchronized" already means a hierarchy
that has been refluxed and averaged down.

## Decision

1. `ScheduleBuilder::lockstep_amr(method)` describes the schedule. Both stock integrators
   use it when `subcycling=False`, and `subcycled_amr` otherwise. Their component names do
   not change. Subcycled plans, and so their hashes, do not change.

2. One step, for levels 0 to L:

   ```text
   BeginCoarseStep
   MaybeRegrid(0)
   SelectTimestep                                  new operation
   ApplySplitSources(l, start)                     every level
   for l = 0 .. L:    ZeroFluxRegister(l), fill ghosts(l), all stages of l
   for l = L-1 .. 0:  CommitFineSubstep(l+1), Reflux(l), AverageDown(l)
   ApplySplitSources(l, end)                       every level
   for l = L-1 .. 0:  AverageDown(l)
   Diagnostics, SteeringSafePoint, OptionalCheckpoint, CommitCoarseStep
   ```

   Level L has no flux register. The split-source lines and the second pass of averaging
   appear only if the plan has split sources. The list is flat, without loops, and grows
   linearly with L.

3. **Levels advance one after another, coarse first,** as in Quokka. A stage at fraction
   `c` of the step fills fine ghosts from the coarse start and end states, interpolated to
   `c`. The stock methods only have stages at `c = 0` and `c = 1`, so they use one state
   or the other and never interpolate in time.

4. **The timestep is chosen after regridding.** It is the smallest limit of any level, with
   no factor for depth. Today it is chosen before the step, and the step then regrids. A
   level created there never limits the step. Subcycling hides most of this, because the
   new level takes half the step of the level below. In lockstep it would take the full
   coarse step, up to twice its limit for each new level. `SelectTimestep` puts the order
   in the plan. Quokka also regrids first when `do_subcycle = 0`.

5. **Only level 0 starts a regrid,** which rebuilds every finer level. All levels have
   taken the same number of steps, so checks on finer levels would do nothing. A restart
   must restore that common count; it now multiplies by two per level.

6. **Split sources act on the whole hierarchy at once.** This replaces item 4 of ADR 0014
   in lockstep. Between the halves every level is ahead by the same half step of source,
   so fine and coarse data agree without any correction. The saved start state, the
   shifted coarse copy and the negative timestep are not used.

7. **The second half acts after reflux and averaging.** It is followed by another pass of
   averaging, because the change in kinetic energy is not linear in the state: a kicked
   average differs from the average of kicked cells if gravity varies in space. The
   lifecycle rules record this debt: in lockstep, the end half sets
   `AverageDownPending`, and diagnostics already forbid that.

8. The compiler checks the complete shape above, as it does for subcycled steps, and
   rejects a plan whose schedule disagrees with `subcycling`.

## Consequences

- **Cost:** coarse levels take up to `2^L` times as many steps as with subcycling. That is
  cheap if most cells are on the finest level and expensive otherwise. Measure it in
  slice 11.
- **"Coarse step" covers less time.** `plot_interval`, `log_interval`, diagnostic intervals
  and `regrid_interval` count steps, so each spans up to `2^L` times less simulated time
  than with subcycling. The user documentation must say so.
- **Self-gravity can use one solve per step.** Density is final after the first averaging
  pass, and kicks do not change it. A solve there serves the end half of this step and the
  start half of the next, unless a regrid comes between them; then it must be repeated.
- **Irreversible split sources become possible,** in lockstep only. ADR 0014's requirement
  stays for a source that must also run with subcycling.
- **Retry (slice 6)** can discard a whole step: nothing leaves the hierarchy before
  diagnostics. It must save every level's state before the start half, and handle regrids
  and the timestep already chosen. This ADR does not add retry.
- **Changing `subcycling` changes the plan,** so a checkpoint cannot be restarted under the
  other schedule. The new operation also changes build identity.

## Differences from Quokka

Compared with `src/simulation.hpp` and `src/QuokkaSimulation.hpp`, commit `70e72a0a2`:

- Quokka applies gravity once, as a full step after hydro. That is first order in time.
  PyQuokka applies two halves.
- Quokka repairs unphysical states after reflux (`FixupState`). PyQuokka stops the run
  until slice 6 adds failure handling.
- The recursion over levels, reflux, averaging and regridding before the timestep follow
  Quokka.

## Alternatives considered

- **Subcycle loops with a count of one:** almost no new code, and correct without split
  sources. But each level would kick itself inside its own step, so the correction of
  ADR 0014 would stay, and the levels would never be ready for one gravity solve.
- **Advance all levels stage by stage:** fine ghosts could use the coarse state of the same
  stage. It needs the flux and averaging bookkeeping at every stage and differs from
  Quokka. It has no consumer.
- **Keep the timestep first and limit it for levels that do not exist yet:** needs the
  signal speed of cells not yet created, or a factor of `2^L` at all times.
- **Remove subcycling:** simpler, but much more expensive when few cells are refined.

## Verification

To be written with the implementation. Each test names a mistake it must catch.

| Test | Mistake it catches |
| --- | --- |
| A uniform gas falls through fixed and moving refinement edges with roundoff error. With subcycling the error is only second order. | Kicking each level inside its own step |
| A flow that first triggers refinement during a run keeps every level within its own timestep limit. | Choosing the timestep before regridding |
| Covered coarse cells equal the average of the fine cells, with a test source that varies in space. Constant gravity cannot show this, because its kick commutes with averaging. | Leaving out the second averaging pass |
| Smooth waves converge at second order across a refinement edge, with and without gravity. | Filling second-stage ghosts from the coarse start state |
| Mass, momentum, energy and the Boundary Ledger close to roundoff over three levels. | Wrong flux-register weights or order |
| With only level 0 active, both schedules give the same bits. | Changing the single-level method |
| A restarted run matches bit for bit, including a restart on a regrid step. | Restoring subcycled step counts |
| The compiler rejects each misplaced, missing or repeated operation. | Incomplete validation |

The AMR tests of slices 2-4 also run under both schedules. One refined shock tube is run in
Quokka with `do_subcycle = 0` and compared. Report the dimensions, ranks and levels tested.

## Questions for review

1. Is `qk.AMR(subcycling=False)` the right switch, with "lockstep" as the name in the plan
   and documentation?
2. The Forward Euler integrator is called `subcycled_forward_euler`. Keep the name, although
   it would also run in lockstep?
3. Should subcycled runs also choose the timestep after regridding? This ADR leaves them
   alone, because it would change their results and plans.
