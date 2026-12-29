# ADR 0011: Use general-EOS HLLC as the default flux for material hydro

## Status

Proposed for maintainer review. Implemented for the N-material stiffened-gas
operator (`org.pyquokka.hydro.material:stiffened_gas`), with LLF kept as a
diffusive fallback (`_llf`).

## Context

LLF smears shocks and material interfaces even at rest. The giant-impact plan
needs a flux that keeps contacts sharp for any EOS without assuming the
fixed-pressure derivatives in Quokka's HLLC. Published ANEOS tables hold
pressure, energy, sound speed and entropy, but no pressure derivatives.

## Decision

1. Standard HLLC (Toro et al. 1994; Batten et al. 1997) with Einfeldt/Roe outer
   wave speeds (`c_roe^2 = <c^2> + (gruneisen / 2) w_l w_r |u_r - u_l|^2`,
   `w ~ sqrt(rho)`), bounded on each side by the Rankine-Hugoniot pressure-jump
   shock speed (`c_shock^2 = c^2 + (1 + gruneisen / 2) max(P_other - P, 0) / rho`).
   The pressure-jump bound keeps `S_*` inside `[S_L, S_R]` across materials with
   different stiffening pressures (such as condensed matter in tension beside
   gas), vanishes for equal pressures, and matches the exact shock speed on a
   stationary stiffened-gas shock. Besides pressure and sound speed it needs
   only `gruneisen = dP/d(rho e)` at fixed density, which a density-temperature
   table gives by differencing along one density.
2. Every material's mass moves with the one velocity of the interface state. A
   contact at rest therefore gets no mass flux of any material.
3. HLLC is the default flux under `org.pyquokka.hydro.material:stiffened_gas`.
   LLF remains available under `org.pyquokka.hydro.material:stiffened_gas_llf`
   as a more diffusive fallback until first-order fallback and retry exist.
4. Quokka's extra wave speed in compressions, low-Mach pressure correction and
   shock sensor are left out. The first needs the fundamental derivative `G`,
   which ANEOS does not return. The others change the solution and need their
   own tests.

## Consequences

- With equal binary64 pressures, a contact at rest does not change by one bit on
  one grid. With AMR, momentum of order 1e-16 appears at the edges of the fine
  grid. It comes from refluxing and, probably, from interpolating coarse data in
  time, not from the flux.
- Moving contacts still smear, through reconstruction and advection.
- HLLC adds less dissipation than LLF, so strong shocks and rarefactions into
  near-vacuum are more likely to leave the EOS domain until failure handling
  exists; `_llf` provides a fallback in the meantime.
- Strong shocks along the grid can grow carbuncles in 2D.
- At low Mach number the dissipation is that of standard HLLC.

## Alternatives considered

- **Port Quokka's HLLC:** needs four EOS derivatives and `G`.
- **Keep HLLE as an intermediate default:** still smears contacts at rest and
  adds a third flux variant to maintain alongside HLLC and LLF.

## Verification

`tests/test_material_properties.py`: consistency, reflection symmetry,
energy-shift invariance, stationary shocks, exact contacts and shear (bit for
bit at rest), supersonic upwinding, and first-order admissibility for HLLC and
LLF. `tests/test_mixture_hydro.py`: a contact at rest between two materials at
different temperatures, which LLF smears and HLLC preserves bit for bit.
