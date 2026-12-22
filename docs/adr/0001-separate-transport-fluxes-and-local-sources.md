# ADR 0001: Separate Transport Fluxes and Local Sources

## Status

Accepted. Amended by [ADR 0014](0014-split-sources-and-gravity.md) (proposed).

## Context

Multiple physics components must contribute to one conserved Field without
coupling their kernels to a particular integrator. A single generic rate
Resource would allow naturally conservative transport operators to bypass AMR
flux-register accounting by expressing a flux divergence as a cell-centered
rate. That silently breaks conservation at coarse-fine interfaces.

## Decision

PyQuokka represents two distinct contribution kinds:

- A Transport Flux is face-centered transfer between control volumes and must
  participate in flux-register accumulation and reflux.
- A Local Source is cell-centered creation, destruction, or exchange. It is
  applied by the stage update and never participates in reflux.

Operator Tasks do not create next state. Each invocation writes private,
zeroed contribution scratch; the runtime reduces contributions and the stage
update creates the next Resource. A Local Source Task must have zero spatial
footprint, must hold explicit physical-source authority, and cannot also
contribute a Transport Flux for the same Field.

The v1 Local Source callback cannot perform nonlocal preparation. A later
source-interface revision may represent that work as a separate Task producing
an auxiliary Field for the zero-footprint Local Source Task to read.

### Amendment: split sources

[ADR 0014](0014-split-sources-and-gravity.md) lets a Local Source act outside the
Runge-Kutta stages. For such a source, an `ApplySplitSources` node changes the state
before and after the stages, so the stage update is no longer the only creator of next
state. The rest of this decision stands: the Task still only contributes a rate, the
runtime applies it, it has zero footprint and explicit authority, and it never enters a
flux register.

## Consequences

Finite-volume transport cannot accidentally opt out of coarse-fine flux
correction through the normal authoring API. Physical source terms remain
independently composable and additive. The Execution Plan exposes which terms
are refluxed and which are not.

The contract cannot prove the physical meaning of arbitrary kernel code. The
zero-footprint rule, separate callback views, explicit authority, and visible
plan representation make misuse difficult and reviewable.
