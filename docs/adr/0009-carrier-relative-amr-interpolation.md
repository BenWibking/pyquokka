# ADR 0009: Interpolate Fields relative to a carrier Field across AMR levels

## Status

Proposed for maintainer review. Implemented with its consumers, the two
stiffened-gas hydro operators.

## Context

Fine ghost cells, new fine levels and regridded cells are filled by
cell-conservative linear interpolation, which limits every conserved component
separately. For an equation of state with a specific-energy offset `q`,

```text
E = thermal + kinetic + sum_k rho_k q_k
```

and `q` is arbitrary: changing it must change nothing but the label on `E`.
Separate limiters break that. The interpolated `E` and `rho_k` use different
slopes, so `E - sum_k rho_k q_k` is not bounded by the coarse values, and the
error grows with `q`. In random 2D flows at Mach 0.1, 28 of 60 two-level runs
with `q = -5` left the EOS domain and stopped. With `q = 0`, none did. Runs that
did not stop were silently different. Tabulated materials have arbitrary offsets,
so this blocks them.

## Decision

1. A Field may declare
   `total_energy.interpolate_relative_to(carrier, coefficient)`. The coefficient
   is a parameter with one value per carrier component, and cannot be steered.
2. Every coarse-to-fine transfer subtracts `sum_k coefficient_k * carrier_k` from
   the coarse data, applies the existing limited interpolation, and adds the same
   combination of *interpolated* carriers back.
3. The relation is resolved during plan compilation, checked, and recorded in the
   Execution Plan. Fields without a declaration are interpolated exactly as
   before, and their plans do not change.

Restriction and refluxing are linear in the state, so they need no change.

## Consequences

- Interpolation stays conservative, because the transform is linear and the same
  on both levels.
- Runs with any offset agree with runs at zero offset to roundoff.
- Each fill copies the coarse patch once for operators that use this.
- **Not covered:** nonlinear parts. Kinetic energy is still limited separately,
  so strong velocity jumps at a refinement boundary can still leave the EOS
  domain, as for an ideal gas. That needs an admissibility check, planned with
  failure handling.
- Adding the declaration changes the Execution Plan of the two stiffened-gas
  operators, so their earlier checkpoints cannot be restarted.

## Alternatives considered

- **Interpolate internal energy, as Quokka does** (`PreInterpState` and
  `PostInterpState`): also bounds the kinetic part, but does not conserve total
  energy when a level is created or regridded.
- **Scale all slopes in a coarse cell until every fine value is admissible:**
  conservative and covers kinetic energy, but results would still depend on `q`,
  and it needs a pointwise admissibility callback. It could be added on top.
- **Subtract the offset energy from the evolved Field:** the operator could evolve
  `E - sum_k rho_k q_k`. This changes what the Field and plotfiles mean, and does
  not help other Fields with a carried part.

## Verification

- `test_energy_offset_does_not_change_an_amr_run` and
  `test_energy_offsets_only_relabel_energy_with_amr` compare whole two-level runs
  at different offsets. Both failed before this change.
- `test_regrid_interpolates_relative_to_carriers` covers new and moved levels,
  bounds and conservation, and checks that the stock interpolater fails on the
  same data.
