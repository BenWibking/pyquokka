# ADR 0013: Add an HLLC flux that needs one EOS derivative

## Status

Proposed for maintainer review. Implemented for the single-material and mixture
stiffened-gas operators.

## Context

HLLE and LLF smear a material interface even at rest. The giant-impact plan needs
a flux that does not, for any EOS, and asks that it not assume the fixed-pressure
derivatives in Quokka's HLLC. Published ANEOS tables hold pressure, energy, sound
speed and entropy, but no pressure derivatives.

## Decision

1. Standard HLLC (Toro et al. 1994; Batten et al. 1997) with the outer wave speeds
   of HLLE ([ADR 0012](0012-hlle-default-flux.md)). Besides pressure and sound
   speed it needs only `dP/d(rho e)`, which a density-temperature table gives by
   differencing along one density.
2. Every material's mass moves with the one velocity of the interface state. A
   contact at rest therefore gets no mass flux of any material.
3. The components are `stiffened_gas_hllc`. HLLE stays the default until invalid
   states can be repaired or retried, because HLLC adds less dissipation.
4. Quokka's extra wave speed in compressions, low-Mach pressure correction and
   shock sensor are left out. The first needs the fundamental derivative `G`, which
   ANEOS does not return. The others change the solution and need their own tests.

## Consequences

- With equal binary64 pressures, a contact at rest does not change by one bit on
  one grid. With AMR, momentum of order 1e-16 appears at the edges of the fine
  grid. It comes from refluxing and, probably, from interpolating coarse data in
  time, not from the flux.
- Moving contacts still smear, through reconstruction and advection.
- Strong shocks along the grid can grow carbuncles in 2D.
- At low Mach number the dissipation is that of standard HLLC.

## Alternatives considered

- **Port Quokka's HLLC:** needs four EOS derivatives and `G`.
- **Make HLLC the default now:** a state outside the EOS domain stops the run.

## Verification

`tests/test_material_properties.py`: the HLLE properties, and exact contacts and
shear, bit for bit at rest. `tests/test_mixture_hydro.py`: a contact at rest between
two materials at different temperatures, which HLLE and LLF smear.
`tests/test_boundaries.py`: lower error than HLLE against an exact shock tube.
