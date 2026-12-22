# ADR 0012: Use HLLE as the default flux for material hydro

## Status

Proposed for maintainer review. Implemented for the single-material and mixture
stiffened-gas operators.

## Context

Both operators used only the LLF flux, which spreads every wave at the largest
signal speed. The giant-impact plan asks for HLLE as a robust two-wave flux.
Quokka has no HLLE to port.

## Decision

1. HLLE is the default. The component names without a suffix,
   `org.pyquokka.hydro.material:stiffened_gas` and
   `org.pyquokka.hydro.material_mixture:stiffened_gas`, use it. LLF keeps its
   existing `_llf` names.
2. Both fluxes are weighted averages of the two physical fluxes and share one
   kernel. Only the weights differ.
3. The wave speeds are the outer ones of each state's own signal and the Roe
   average's. The averaged sound speed uses the EOS's `dP/d(rho e)` instead of
   Einfeldt's constant 1/2 in the velocity-jump term. That constant is too small
   for gamma > 2, as in water. With the derivative, the average is exact for one
   stiffened gas.
4. Where the two sides differ in `dP/d(rho e)`, as at a material interface, the
   larger one is used, which gives the wider fan.

## Consequences

- An isolated shock at rest in one stiffened gas is kept exactly. LLF smears it.
- Contacts and shear are still smeared, even at rest. That needs HLLC.
- An EOS must supply `dP/d(rho e)`. Tables will need that derivative too.
- The proof that a first-order update stays in the EOS domain covers one
  stiffened gas. It bounds the waves entering a cell from both faces. The
  timestep uses `|u| + c` in cells, which can be smaller than the Roe signal in
  strong collisions, and PLM is not covered at all. An invalid state still stops
  the run.

## Alternatives considered

- **A `riemann_solver` parameter:** plugins have no text parameters, and two
  components need no new framework feature. The component name is also part of
  the plan, so it already identifies the flux on restart.
- **Davis speeds (`u - c`, `u + c` of either side):** need no EOS derivative, but
  smear an isolated shock.

## Verification

`tests/test_material_properties.py`: consistency, reflection, energy offset,
admissibility, upwinding, and exact stationary shocks from the Rankine-Hugoniot
relations. `tests/test_boundaries.py`: lower error than LLF against an exact shock
tube. The run-level hydro tests cover both fluxes.
