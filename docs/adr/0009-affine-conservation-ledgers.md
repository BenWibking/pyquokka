# ADR 0009: Affine conservation ledgers for coupled gas–particle exchanges

## Status

Draft — design record only; implementation deferred to co-landing with the first
coupled gas–particle exchange consumer (sink creation, accretion, or feedback)
and `Evolution::carried` / particle runtime support, per
[ADR 0003](0003-stronger-physics-contracts.md) and `AGENTS.md`.

## Context

Coupled finite-time exchanges between mesh `Field`s and particle populations—
such as sink-particle creation, Bondi–Hoyle accretion, and supernova or
stellar-wind feedback—transfer mass, momentum, thermal energy, and carried
scalars simultaneously.

When kernels mutate gas and particle arrays imperatively, conservation bugs
recur reliably across physics combinations
([Quokka historical bug classification](../quokka-bug-classification.md)):

- **Destroying magnetic energy during gas rescaling (`#2157`, `#2158`):**
  rescaling conserved total energy `E *= (1 - f)` during particle creation or
  accretion while holding `B` fixed silently destroys a fraction `f` of cell
  magnetic energy `E_mag`.
- **Unbalanced momentum / energy deposition (`#2158`):** writing `E_int + E_mag`
  into the dual-energy internal-energy slot, or updating gas state without
  matching the particle delta.
- **Omitting carried passive scalars or particle birth slots:** adding a new
  carried `Field` (metals, dust mass, chemical species) leaves existing
  particle-exchange kernels silently violating species conservation.
- **Frame confusion (`#1635`):** computing relative accretion speed using
  `GridVelocity` where `ParticleVelocity` (or an explicit frame difference) is
  required.

In **Quantitative Type Theory (QTT)** and linear/affine type systems, exact
conservation is modeled by **single-use resource tokens** that must be moved
from donor to recipient (or explicitly disposed of), so a conserved delta cannot
be duplicated, silently dropped, or applied asymmetrically.

## Decision

When the first coupled gas–particle exchange consumer lands, introduce
**affine conservation ledgers** (`ExchangeEffect` / `ConservationLedger`) so
exchange callbacks return balanced, schema-complete transfer descriptors rather
than mutating mesh or particle state directly:

1. **No direct mutation of committed gas or particle state.**
   Consistent with [ADR 0001](0001-separate-transport-fluxes-and-local-sources.md),
   exchange Tasks never mutate authoritative gas or particle state. They
   receive read-only `CellReadView`s and particle views bound to a single
   `HierarchyEpoch` and return a value-level exchange ledger.
2. **Typed, non-default-constructible exchange dispositions per schema member.**
   Every member of the selected `EnergyFamily` (density, momentum, total
   energy, optional magnetic field, optional dual-energy internal energy) and
   every `Evolution::carried` `Field` must receive an explicit disposition in
   the Task's `ExchangeEffect` declaration:
   - `Transfer<Q>` — balanced transfer `Δq` deducted from gas and credited to
     the particle side (or vice versa) through one shared quantity value, so
     the two sides cannot drift;
   - `RemainWithGas<Q>` — explicitly preserves a non-transferred component
     (for example, `RemainWithGas<mhd::MagneticEnergy>`), ensuring total energy
     is recomposed algebraically without scaling `E_mag`;
   - `FollowCarrier<FamilyTag>` — applies the declared `CarryPolicy` (for
     example, proportional to transferred mass) across every runtime-selected
     member of a carried scalar family (combining with
     [ADR 0007](0007-runtime-cardinality-effect-completeness.md));
   - `PhysicalSource<Q>` — explicitly records non-conservative physical
     injection or loss (such as radiative cooling or supernova thermal energy)
     separately from conservative transfers, requiring explicit
     `Capability::physical_source(...)` authority.
3. **Move-only / affine ledger construction in C++.**
   `ConservationLedger` and `Transfer<Q>` are move-only and
   non-default-constructible (`= delete` default and copy constructors). A
   `Transfer<Q>` token carries a single signed delta applied symmetrically by
   the runtime (`gas -= delta; particle += delta`), eliminating double-apply
   and asymmetric-update bugs at compile time.

   ```cpp
   // Conceptual API sketch (co-lands with first particle creation / accretion consumer)
   using SinkAccretionExchange = pyquokka::ExchangeEffect<
       pyquokka::Transfer<pyquokka::hydro::Density>,
       pyquokka::Transfer<pyquokka::hydro::Momentum>,
       pyquokka::Transfer<pyquokka::hydro::InternalEnergy>,
       pyquokka::RemainWithGas<pyquokka::mhd::MagneticEnergy>,
       pyquokka::FollowCarrier<AdvectedScalars>>;
   ```

4. **Atomic runtime application and residual verification.**
   The runtime validates admissibility (positivity of remaining gas density and
   internal energy) and checks configurable conservation-ledger residuals
   (`Δ_gas + Δ_particle - Δ_explicit_source == 0` within tolerance) **before**
   committing both gas and particle updates atomically. Newly created particle
   attributes are NaN-poisoned under `PYQUOKKA_AUDIT_CONTRACTS=1` and verified
   finite before publication.
5. **Plan-time completeness validation.**
   During plan compilation, the native compiler verifies that every active
   `EnergyFamily` member and every `Evolution::carried` `Field` has an explicit
   disposition in each registered `ExchangeEffect`, rejecting plans with
   unhandled species or missing `physical_source` authority before execution.

## Consequences

- Rescaling `mhd::TotalEnergy` without preserving `E_mag`, forgetting to update
  a carried passive scalar during accretion, or applying mismatched mass/energy
  deltas between gas and particles becomes a compile error or plan-validation
  error rather than a silent conservation violation.
- C++ move semantics provide *affine* (at-most-once) rather than strictly
  *linear* (exactly-once) enforcement at the language level; non-default
  construction of the returned `ExchangeEffect` bundle supplies the
  "at-least-once" half so every declared disposition must be populated.
- Implementing this ADR requires particle collection storage with
  `HierarchyEpoch` attachment validation, `EnergyFamily` metadata, and
  `ExchangeEffect` plan nodes, which change both the build identity and the
  canonical `Execution Plan` (restart identity).

## Verification plan (when implemented)

- **Concrete consumer:** co-land with a sink-particle accretion or creation
  operator (and at least one carried passive scalar) in 1D and 2D, serial and
  2-rank MPI, with AMR regridding (`HierarchyEpoch` attachment checks).
- **Compile-fail tests:** verify rejecting default-constructed `Transfer<Q>` /
  `ExchangeEffect`, copying a `Transfer<Q>` token, omitting a required
  `EnergyFamily` disposition, or mixing `GridVelocity` and `ParticleVelocity`
  without explicit frame conversion.
- **Compiler contract tests:** verify plan compilation rejects an
  `ExchangeEffect` that omits an installed `Evolution::carried` `Field` or
  declares `PhysicalSource<Q>` without `Capability::physical_source(Q)`.
- **Property tests:** Hypothesis tests verifying exact mass, momentum, total
  energy, magnetic-energy preservation (`ΔE_mag == 0`), carried-scalar
  conservation to roundoff, Galilean invariance of accretion rates, and
  `PYQUOKKA_AUDIT_CONTRACTS=1` particle birth-slot NaN auditing.

## Alternatives considered

- **Allow exchange Tasks to mutate gas `MultiFab`s and particle arrays
  directly:** cannot prevent asymmetric updates, omitted carried scalars, or
  partial state corruption on admissibility failure.
- **Model particle exchanges as ordinary `Local Source` Tasks:** `Local Source`
  Tasks represent explicit Method-of-Lines rates (`dU/dt`) without a coupled
  particle-state ledger or atomic gas–particle conservation check.
