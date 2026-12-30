# ADR 0014: Apply gravity as a split source

## Status

Proposed for maintainer review. Implemented for constant gravity. Amends
[ADR 0001](0001-separate-transport-fluxes-and-local-sources.md). Items 2 and 4 are
amended for runs without subcycling by [ADR 0015](0015-lockstep-amr-schedule.md).

## Context

The giant-impact plan needs gravity. Constant gravity comes first, because a
hydrostatic column has an exact solution.

Gravity changes kinetic energy, and the total energy must gain exactly that change.
If it does not, the difference appears as heat, which matters where the gas is cold
and fast. Inside Runge-Kutta stages this cannot be done exactly. SSPRK2 averages two
states that move at different speeds, and averaging turns part of their kinetic energy
into heat. For a uniform gas, with g, T and e all equal to 1:

| Method | Error in internal energy after 10, 20, 40 steps |
| --- | --- |
| Exact change in kinetic energy, inside the stages | 5.0e-2, 2.5e-2, 1.25e-2 |
| `(rho u) . g` inside the stages | roundoff after a step, but `(g dt)^2 / 2` too low after its first stage |
| Exact change in kinetic energy, outside the stages | roundoff at all times |

The second method stopped runs in which `(g dt)^2 / 2` exceeded the internal energy.
Quokka uses the third.

## Decision

1. An operator Task declares either `method_of_lines()` or `split_source()`. A split
   source contributes Local Sources only and must be autonomous (independent of
   `context.time`, which is `t` at `Start` and `t + dt` at `End`). Its callback
   returns a rate, given how long the rate acts as `context.dt`.
2. If a plan has split sources, `ApplySplitSources` nodes surround the stages of every
   level's step, each acting for half of it. The compiler rejects a schedule that omits
   or misplaces one. Other plans do not change.
3. Several split sources act one after another, in component order before the stages and
   in reverse order after them. The whole step is then symmetric in time.
4. Between the halves, a level is not at a physical state. At fraction `c` of its step it
   is `(1/2 - c) dt` of source ahead of one. Before a finer level's ghosts are
   interpolated, the coarse data receive that much source. The amount is negative in the
   second half of the step. The coarse level's own start state, which finer levels
   interpolate from, is saved before the first half and restored after the second.
5. Gravity is its own operator with one component per representation of mass:
   `gravity:constant` and `gravity:constant_material`. It requires the hydro
   Fields and does not own them. Pairing the wrong one with a hydro operator is a
   contract error.
6. Each half adds `rho g dt / 2` to the momentum, and the resulting change in kinetic
   energy to the total energy, which excludes gravitational energy.
7. Gravity limits the step so that the velocity gained crosses at most a tenth of a cell.
   Hydro's own limit sees only the velocity before the step.
8. The scheme is not well balanced.

The energy treatment follows `applyPoissonGravityAtLevel` in
`src/QuokkaSimulation.hpp`, Quokka commit `70e72a0a2`. Differences: Quokka applies one
full step after hydro, which is first order in time; PyQuokka applies two halves. Quokka
applies self-gravity to all levels at once after the coarse step; PyQuokka applies this
source on each level's own step. The Poisson solve is not ported.

## Consequences

- Gravity cannot heat, cool or take gas out of the EOS domain, whatever `g dt` is.
- Without item 4's correction of the ghosts, the largest error of a falling uniform gas
  is first order at refinement edges. With it the error is second order.
- What remains comes from interpolating energy linearly in time. If a refined region
  moves at the speed of sound, the sound wave this makes keeps pace with its edge and
  grows, and the largest error falls to about first order.
- A split source must be meaningful for a negative `dt`. Gravity is exactly reversible.
  A stiff or irreversible source is not, and would need another treatment at refinement
  edges.
- Each fine ghost fill copies the coarse level when split sources are present.
- The first half overwrites the state a level's step started from. Repeating a failed
  step will need that state saved first.
- A column at rest between walls has a first-order peak velocity. PLM flattens the
  pressure beside the wall, so the cell there first feels half the pressure gradient
  and gains about `g dx / (2 c)`. Planets do not touch a wall, so the plan does not
  depend on this.
- Kinetic plus gravitational energy is conserved only to truncation error, and the
  Boundary Ledger does not record what gravity adds.
- Because `ApplySplitSources(End)` on a coarse level runs before child substeps (so
  coarse end-of-step data are physical for fine ghost fills), `AverageDown` overwrites
  covered coarse cells with fully kicked fine cells (no double kick), while uncovered
  coarse cells adjacent to a refinement edge receive `Reflux` after their second half
  kick. Mass still closes to roundoff.
- Self-gravity can use the same nodes with an acceleration Field in place of the
  parameter. A split source leaves density unchanged, but reflux and regridding do not,
  so whether one solve per step is enough must be decided then.
- Adding gravity changes the canonical Execution Plan and so restart identity.

## Alternatives considered

- **Keep `(rho u) . g` in the stages:** needs no framework change, but loses internal
  energy in the first stage.
- **One full step after hydro, as in Quokka:** simpler, but first order in time.
- **Add gravity to each hydro operator:** repeats it in every operator and flux
  variant.
- **Well-balanced reconstruction:** keeps a column at rest exactly, but needs a
  hydrostatic profile for a general EOS. Decide from measurements of a planet at rest.
- **Take the energy source from the mass flux:** conserves energy better, but a Local
  Source cannot read fluxes. Revisit with self-gravity.

## Verification

`tests/test_gravity.py`: exact free fall with both integrators; second-order largest
error of a falling gas with two and three levels, fixed and moving; second-order convergence of a
nonlinear wave in a falling frame, with and without AMR; isothermal columns of one gas
and of two materials for both fluxes; cold gas in strong gravity; bit-identical
restart between regrids; the timestep limit; and the order of nodes in the plan. Native tests cover each schedule the compiler
must reject, the lifecycle rule, and the order of two sources that do not commute.
