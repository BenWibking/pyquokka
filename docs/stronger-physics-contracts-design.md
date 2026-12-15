# Proposal: Stronger physics contracts

> **Status: Proposal for review (not implemented).** This document is **not** an
> accepted specification and does not describe the current source interface. It
> extends the direction proposed in
> [Proposal: Heterogeneous physics execution](physics-execution-design.md),
> retains [ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md)'s
> distinction between a Transport Flux and a Local Source, and retains the
> ownership boundaries in [Architecture](architecture.md).

This document proposes three related additions to PyQuokka's source interface
and native execution model:

1. canonical physical quantities;
2. schema-complete update effects; and
3. lifecycle and spatial typestates.

The objective is to make common cross-physics correctness errors impossible to
express through the normal authoring interface. In particular, the design
targets inconsistent energy decomposition, incomplete coupled updates, stale
or incorrectly staged state, insufficient ghost regions, and confusion between
cell-, face-, and edge-centered data.

## Decision summary

PyQuokka should use a hybrid contract system rather than relying on either C++
types or runtime validation alone:

- **Nominal C++ types at callback boundaries** prevent kernels from confusing
  physical quantities that share the same scalar representation.
- **Task effect signatures and plan validation** prove that each scheduled
  operation supplies the complete set of declared effects.
- **Lifecycle and spatial typestates** restrict callbacks to state at the
  correct version, time, hierarchy epoch, centering, and valid region.
- **Runtime numerical checks** establish value-dependent refinements such as
  finiteness, positivity, conservation residuals, and admissibility.

The underlying AMReX storage remains ordinary `MultiFab` data. These types
govern construction and access; they do not wrap every scalar stored in a
`MultiFab` and do not add per-cell dispatch.

## Goals

- Make the semantic meaning required by a kernel part of its callable
  interface.
- Provide one authoritative route for conversions such as conserved total
  energy to physical internal energy.
- Make omitted conserved-field effects and incompatible fallback effects plan
  errors.
- Make state ordering, time binding, and hierarchy attachment explicit and
  mechanically checked.
- Derive allocation and iteration regions from per-resource spatial
  requirements.
- Preserve deterministic, inspectable, canonically serialized Execution Plans.
- Preserve callback-scoped AMReX views and C++ ownership of distributed state.
- Keep numerical kernels device-callable and avoid runtime polymorphism in
  inner loops.

## Non-goals

- Prove that an arbitrary numerical formula implements the intended physical
  model.
- Prevent wrong coefficients, inaccurate approximations, or an incorrect
  Riemann solver derivation.
- Introduce a public field store or expose packed state to plugins.
- Represent every kernel-private intermediate as a Resource.
- Encode all possible runtime values in C++ template parameters.
- Replace focused algorithm, convergence, symmetry, and conservation tests.
- Add MHD, particles, physical boundaries, or retry as part of this proposal.
  The contracts define prerequisites for implementing those features safely.

## Existing foundation

The current source interface already declares `SemanticType`, `Field`,
`Resource`, `Task`, centering, dimensions, persistence, conservation role,
access effects, and a spatial footprint. The native compiler validates
authority, separates Transport Fluxes from Local Sources, infers ghost width,
and binds callback-scoped `ResolvedView`s.

The limitation is that several important properties are unstructured strings,
the resolved views are typed primarily by storage and access mode, and a Task's
effect list does not state whether it is a complete implementation of a
coupled update. The proposal strengthens those existing seams rather than
adding a parallel representation.

## Proposed terminology

The following terms are provisional. If this proposal is accepted, they should
be added to [`CONTEXT.md`](https://github.com/BenWibking/pyquokka/blob/main/CONTEXT.md)
and used consistently in the implementation.

**Canonical Physical Quantity**:
A nominally identified physical value whose dimensions, frame, and measure are
part of its contract. Equal scalar representations do not make two Canonical
Physical Quantities interchangeable.

**Effect Signature**:
The complete declared set of state effects implemented by one Task, including
the applicable Transport Fluxes, Local Sources, constrained updates, or
finite-time exchanges.

**Lifecycle Predicate**:
A plan-visible fact that must hold before an operation may execute or that an
operation establishes, such as valid ghosts, admissible state, synchronized
hierarchy, or attachment to the current hierarchy epoch.

**Hierarchy Epoch**:
The identity of one hierarchy layout and ownership generation. Regridding
creates a new Hierarchy Epoch and invalidates views and attachments from the
previous one.

## Addition 1: canonical physical quantities

### Nominal quantity identity

A physical quantity has a stable nominal identity independent of its scalar
representation and storage. The identity includes structured properties where
they affect valid use:

```cpp
template <typename Meaning, typename Dimensions, typename Frame = NoFrame>
class Quantity;

using TotalEnergyDensity =
    Quantity<TotalGasEnergy, EnergyPerVolume>;
using InternalEnergyDensity =
    Quantity<GasInternalEnergy, EnergyPerVolume>;
using MagneticEnergyDensity =
    Quantity<MagneticEnergy, EnergyPerVolume>;
using GridVelocity = Quantity<Velocity, LengthPerTime, GridFrame>;
using ParticleVelocity = Quantity<Velocity, LengthPerTime, ParticleFrame>;
using AbsoluteTime = Quantity<TimePoint, Time>;
using Duration = Quantity<TimeInterval, Time>;
```

Quantities with the same dimensions are not implicitly interchangeable.
`AbsoluteTime` and `Duration`, for example, have compatible units but different
meaning. Frame conversion and the addition of a duration to an absolute time
are explicit named operations.

Dimensions should be a structured value in the Semantic Graph and Execution
Plan, not a free-form string. Canonical serialization records normalized base
dimension exponents and any frame or measure tag. Unit scales belong to typed
parameters and input adaptation; native kernels operate in the plan's selected
unit system.

### Typed kernel access

Each callback receives a task-specific invocation type exposing only its
declared quantities:

```cpp
struct CoolingInputs {
  ReadField<Density> density;
  ReadField<InternalEnergyDensity> internal_energy;
};

struct CoolingEffects {
  LocalSourceField<InternalEnergyDensity> internal_energy;
};

int evaluate(CoolingInvocation const &call);
```

`ReadField<T>` is a zero-overhead typed accessor over a resolved AMReX view.
It is not a per-element wrapper stored in the `MultiFab`. Access produces or
accepts tagged scalar values that are expected to inline away in device code.
The plugin cannot request another Field by string or component offset from
inside the callback.

Task-specific invocation types may be generated from the component definition
or assembled with typed builders. The generated form is preferred if it keeps
error messages short and ensures the C++ callback signature and serialized
contract have one source of truth.

### Authoritative constitutive conversions

Quantities that are routinely reconstructed from conserved state must have one
authoritative constructor. For MHD, an EOS never accepts total energy:

```cpp
AMREX_GPU_HOST_DEVICE auto recover_internal_energy(
    TotalEnergyDensity total, MomentumDensity momentum, Density density,
    MagneticFluxDensity magnetic_field) -> Checked<InternalEnergyDensity>;

AMREX_GPU_HOST_DEVICE auto pressure(
    Density density, InternalEnergyDensity internal_energy) -> Pressure;
```

The return is `Checked<T>` when construction can fail because of floating-point
values. A caller must explicitly propagate failure, apply an authorized floor,
or invoke a declared repair policy before obtaining `T`.

There must be no public constructor that relabels an arbitrary `amrex::Real` as
`InternalEnergyDensity`. Unsafe construction is private to the adapter that
loads a correctly identified Field component. This makes it impossible for an
EOS caller to silently pass `total - kinetic` in an MHD configuration.

A canonical conversion remains a device-callable constitutive adapter when
its result is consumed within one Task. It becomes a transient Resource only
when the value crosses a Task boundary, following the seam test in
[Proposal: Heterogeneous physics execution](physics-execution-design.md).

### Semantic compatibility

Two components may connect Resources only when their nominal identity,
dimensions, frame, measure, shape, and layout agree. Compatibility is based on
structured properties plus the versioned semantic type ID; matching scalar
type and component count is insufficient.

The plan validator rejects:

- an EOS requirement for internal energy bound to total energy;
- an absolute time bound to a lifetime or timestep duration;
- a particle-frame velocity bound to a grid-frame velocity;
- a quantity with incompatible dimensions, frame, or measure; and
- two definitions of one semantic type ID with different structured
  properties.

## Addition 2: schema-complete update effects

### Effect signatures

Every physics callback has an exact effect signature. It states not only which
Resources are writable, but what complete operation the callback implements:

```cpp
using HydroTransport = TransportEffectSet<
    Density, MomentumDensity, TotalEnergyDensity, AdvectedScalars>;

Task("EulerFlux")
    .method_of_lines()
    .implements(HydroTransport{})
    .reads(HydroTransport::state())
    .contributes(HydroTransport::fluxes());
```

The effect set expands against the selected Field schema. If three passive
scalar Fields are installed, `AdvectedScalars` expands to all three. The
callback receives a corresponding typed flux bundle, so silently omitting one
scalar is not a valid implementation.

This completeness rule applies within a declared operation, not across every
Field in the simulation. A cooling Task may legitimately contribute only an
energy Local Source. It must not be forced to mention density or momentum.
Components therefore declare explicit evolution families and operation
signatures rather than relying on names or global inference.

### Structured evolution and carry policies

`conservation_role` becomes a structured `Evolution` value. The initial set
should distinguish:

- `conserved`: updated through Transport Fluxes and authorized Local Sources;
- `constrained`: evolved by a specialized runtime update, such as constrained
  transport;
- `derived`: reconstructed from authoritative Resources and never advanced;
- `carried`: follows another conserved quantity under declared exchange
  operations; and
- `diagnostic`: cannot affect evolved state.

A carried Field declares its carrier and policy explicitly:

```cpp
Field metal_mass = Field::carried_density<MetalMass>(
    carrier = density, CarryPolicy::proportional_with_mass);
```

The runtime does not assume that every scalar follows gas mass. A Field whose
physics differs must select a different policy or provide its own effect.

### Coupled exchanges and conservation ledgers

Future particle creation, accretion, and feedback Tasks should return a
transactional exchange rather than mutate gas state directly:

```cpp
using SinkFormationExchange = ExchangeEffect<
    GasState, SinkParticles,
    Transfer<Mass>,
    Transfer<Momentum>,
    Transfer<InternalEnergy>,
    RemainWithGas<MagneticEnergy>,
    FollowCarrier<AdvectedScalars>>;
```

The exchange builder requires a disposition for every member selected by its
schema. Its conservation ledger records gas deltas, particle deltas, and any
explicit physical source or sink. The runtime applies the exchange atomically
after validating configurable residual tolerances.

Conservation checks are value-dependent and therefore runtime checks. Debug
and validation builds should check every exchange. Production builds may use
configurable sampling or aggregate residual diagnostics, but may not change
the declared ledger.

### Substitutability

A primary method and every fallback or repair method must implement the same
effect signature. For example, a first-order fallback for resistive MHD cannot
provide a magnetic-field effect while omitting the corresponding resistive
energy Transport Flux.

The plan validator compares expanded effect sets before execution. A fallback
may use a different footprint, numerical order, or temporary storage, but it
cannot weaken the operation's effects. An explicitly documented degraded
model is a different component with a different capability, not a fallback.

### Effect validation rules

The native validator must reject a plan when:

- a callback signature and its serialized Task contract disagree;
- a required member of an expanded effect set has no output slot;
- a callback has write access outside its effect signature;
- a fallback's effect signature differs from its primary method;
- a carried Field has no disposition in a coupled exchange;
- a derived or diagnostic Field is advanced; or
- a conservation ledger omits a declared transfer participant.

[ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md) remains in
force. A Transport Flux, Local Source, constrained update, and finite-time
exchange are distinct effects with different authorities and runtime treatment.

## Addition 3: lifecycle and spatial typestates

### State identity

A state view is identified by more than its allocation:

```cpp
template <typename Version, typename Time, typename Epoch,
          typename Validity, AccessMode Access>
class StateView;
```

The relevant properties are:

- `Version`: accepted, step-start, stage input, private candidate, or next;
- `Time`: a bound stage time identity, not an independently supplied raw
  floating-point value;
- `Epoch`: the hierarchy generation in which layouts and ownership are valid;
- `Validity`: which ghost regions and numerical refinements are established;
  and
- `Access`: read, contribute, create, or runtime-only mutation.

These properties need not all become template arguments in the implementation.
A small number of nominal C++ view types plus plan-visible predicate tokens may
produce clearer code and shorter build times. The requirement is that an
invocation cannot obtain a view unless its preconditions are established.

### Lifecycle predicates

Plan operations establish and consume explicit predicates:

```text
AcceptedState(epoch, time)
  -> FillPatch
GhostsValid(epoch, time, resource, region)
  -> EnforceAdmissibility
AdmissibleStageInput(epoch, stage_time)
  -> EvaluateEffects
PrivateCandidate(epoch, stage_time)
  -> ValidateCandidate
AcceptedState(epoch, next_time)
```

Examples of predicates include:

- `GhostsValid(resource, per-axis-width, boundary-policy, time)`;
- `Admissible(resource-family, repair-policy)`;
- `HierarchySynchronized(epoch)`;
- `Attached(particle-collection, hierarchy-id, epoch)`; and
- `CandidateValidated(effect-set)`.

A particle operation that requires admissible gas state cannot be scheduled
before the operation establishing `Admissible`. A checkpoint requires accepted
state at a synchronized hierarchy node. A regrid creates a new epoch and
invalidates every view or attachment token from the old epoch.

### Atomic publication

Physics callbacks never mutate accepted state. They fill private candidates,
Transport Fluxes, Local Sources, or exchanges. The runtime publishes a
candidate and updates flux registers or particle state only after validation
and acceptance.

If forward-progress retry is later added, every attempt receives a fresh
candidate identity. Rejection destroys that candidate and its private effects;
it does not roll back accepted state. This extends the existing private
contribution rule to all retry-visible state.

### Structured spatial layout

Centering becomes a structured layout:

```cpp
Layout::cell()
Layout::face(Axis::x)
Layout::edge(Axis::x, Axis::y)
```

Vector Fields may expose a family of directional views, but each selected view
retains its axis in the type. A kernel cannot pass `Face<Axis::x>` where
`Face<Axis::y>` or `Edge<Axis::x, Axis::z>` is required without an explicit,
reviewable permutation.

The current single lower/upper Task footprint becomes a per-read, per-axis
region requirement:

```cpp
task.reads(density, Stencil::cells({{-2, 2}, {-1, 1}}));
task.reads(bx, Stencil::faces<Axis::x>({{-1, 1}, {-2, 2}}));
```

The exact syntax is provisional. The contract must distinguish:

- the valid output region;
- the initialized input region;
- scratch regions used only inside the callback;
- directional staggering; and
- periodic or physical-boundary completion.

The runtime derives allocation ghost widths and the callback's iteration boxes
from these requirements. A callback receives the derived region and cannot
arbitrarily grow it. Plugin-private reconstruction scratch remains private,
but its initialized and readable regions should use the same typed region
vocabulary inside stock components.

### Index and ownership types

Hierarchy utilities should distinguish local box indices, level-global cell
indices, and physical coordinates. Conversion requires an owning box or
geometry:

```cpp
LocalCellIndex local = box.to_local(global);
PhysicalPoint point = geometry.cell_center(global);
```

Distributed diagnostic APIs should return typed reductions such as
`HierarchyReduction<Value, Sum>` or `IoProcessorResult<Value>`. The runtime
owns the required MPI collective and consensus. A diagnostic should not return
a rank-local value under a hierarchy-global semantic type.

### Lifecycle and spatial validation rules

The runtime or plan validator must reject:

- reads from a state version or stage time different from the invocation;
- independently time-bound cell- and face-centered views in one operation;
- a read whose required region is not initialized;
- iteration outside the Task's derived output region;
- use of a view or particle attachment from an earlier hierarchy epoch;
- checkpoint or hierarchy-wide diagnostics at an unsynchronized node;
- publication of a candidate before all required effects and numerical checks
  succeed; and
- use of a rank-local result where a hierarchy result is required.

## Enforcement phases

No single phase can enforce all of these contracts:

| Phase | Responsibility |
| --- | --- |
| C++ source checking | Nominal quantities, callback signatures, access modes, layouts, axes, frames, and explicit conversions. |
| Component construction | Internally consistent Field, operation, fallback, and exchange declarations. |
| Plan validation | Provider compatibility, complete expanded effect sets, ordering predicates, ghost requirements, time binding, and restart compatibility. |
| Callback invocation | Epoch validity, region bounds, and correspondence between the bound invocation and its typed view. |
| Numerical validation | Finiteness, positivity, admissibility, divergence, and conservation residuals. |

Errors should name the component instance, Task, Resource, required property,
actual property, and the plan node that attempted the invalid binding.

## Representation and performance

- Quantity wrappers must be standard-layout, trivially copyable, and usable in
  `AMREX_GPU_HOST_DEVICE` code.
- Tagged scalar operations must inline to the same device instructions as the
  corresponding raw scalar operations.
- Resolved field accessors contain the existing AMReX view plus compile-time or
  plan-bound metadata; they do not perform string lookup per cell.
- Effect-set expansion and compatibility checking occur before execution.
- Lifecycle predicates are plan state, not per-cell state.
- Expensive numerical refinements are configurable runtime validation, not
  hidden inside every accessor load.

CI should include assembly or GPU-code-generation checks for a small canonical
kernel to guard the zero-overhead claim.

## Migration

### Phase 1: structure existing metadata

- Replace free-form dimensions, conservation role, centering sampling, and
  transfer-policy strings with structured values.
- Preserve their canonical serialized form and add negative compatibility
  tests.
- Introduce strong IDs for stage time, hierarchy identity, and hierarchy epoch.

This phase should not change numerical behavior.

### Phase 2: typed invocation boundary

- Add nominal quantity tags and typed resolved accessors.
- Generate or build task-specific callback signatures from one declaration.
- Migrate the stock Euler/HLLC component first.
- Remove string/component-offset lookup from source-plugin callbacks.

### Phase 3: effect completeness

- Introduce evolution families and exact effect signatures.
- Require primary and fallback substitutability.
- Add carry policies and conservation ledgers before adding passive scalars or
  particle exchanges.

### Phase 4: lifecycle and spatial predicates

- Replace the scalar Task footprint with per-resource, per-axis requirements.
- Add plan-visible validity predicates and transactional candidate publication.
- Make regridding advance a hierarchy epoch and reject stale bindings.
- Route hierarchy-global diagnostic results through typed runtime reductions.

### Phase 5: use the contracts as feature gates

- Add MHD only after canonical energy recovery, directional face/edge layouts,
  constrained evolution effects, and divergence-preserving AMR policies exist.
- Add physical boundary callbacks only after schema-complete Field-family and
  spatial-region contracts exist.
- Add particles only after exchanges, conservation ledgers, attachment epochs,
  and synchronized restart contracts exist.
- Add retry only after all attempt-visible effects are transactional.

PyQuokka's source interface is currently unreleased and its in-tree plugins
migrate together. These changes should therefore replace source interface v1
in place without a compatibility facade. If v1 is released before this work
lands, the changes require a v2 source interface.

## Testing strategy

Each historical bug family should become a negative contract test:

- binding total energy to an EOS internal-energy input does not type-check;
- omitting magnetic energy from the canonical MHD recovery dependency fails
  component construction or plan validation;
- a transport or fallback missing one selected Field effect is rejected;
- a gas-particle exchange omitting a carried scalar is rejected;
- a Task requiring admissible state cannot precede the repair operation;
- cell- and face-centered inputs cannot bind different stage times;
- a two-cell read footprint produces at least two allocated ghost cells;
- a face or edge axis mismatch does not type-check;
- a pre-regrid view fails epoch validation after regridding;
- a rejected candidate leaves accepted state and AMR accounting unchanged;
- an unsynchronized checkpoint or hierarchy reduction is rejected; and
- restart rejects a changed semantic schema, effect signature, or lifecycle
  program before reading Field data.

Positive tests must cover 1D and 2D, serial and MPI execution, subcycled AMR,
regridding, checkpoint/restart, and both CPU and available GPU compilation.
Hardware-specific execution remains a separate validation boundary.

## Acceptance criteria

The proposal is successful when:

1. stock physics callbacks cannot access undeclared packed state;
2. an EOS that requests internal energy cannot be called with total energy;
3. every selected member of a declared coupled update has a mechanically
   checked effect;
4. fallback and primary implementations have identical effect signatures;
5. every callback view is bound to one stage time and hierarchy epoch;
6. allocation and iteration regions are derived from structured spatial
   requirements;
7. rejected candidates cannot modify accepted state or AMR accounting;
8. restart validates the strengthened contracts before Field I/O; and
9. representative CPU and GPU kernels show no material overhead from quantity
   or view typing.

## Rejected alternatives

### Metadata-only semantic labels

Keeping semantic properties solely as strings in the plan improves inspection
but does not stop a kernel from using the wrong array component. The callback
boundary must carry the same distinctions.

### A wrapper object for every stored scalar

Changing the physical `MultiFab` representation would complicate AMReX
interoperability and risk device performance. Type safety belongs in views,
accessors, and constitutive operations.

### A fully template-encoded execution graph

The selected component graph, mesh hierarchy, and parameters are runtime
values. Encoding all of them in template types would increase build time and
produce poor diagnostics without eliminating runtime validation.

### Inferring policies from names

Names such as `scalar`, `energy`, or `magnetic` are not contracts. Evolution,
carry, frame, and transfer policies must be explicit structured declarations.

### Assertions inside individual kernels

Assertions are useful for value-dependent refinements but cannot establish
cross-Task completeness, ordering, ownership, or restart compatibility. Those
properties belong to component and plan validation.

## Open questions

- Should task-specific invocation types be generated from declarations or
  authored directly with a builder that emits both the type and contract?
- Which dimension basis and unit-system identifier should be canonical in
  serialized plans?
- Should `Checked<T>` use status returns, an invocation-local failure mask, or
  both for device execution?
- How should constrained evolution effect sets represent the coupled magnetic
  and total-energy update without exposing constrained-transport internals?
- Which conservation checks remain mandatory in production, and which may be
  sampled or reduced diagnostically?
- Can per-resource stencil declarations remain concise enough for ordinary
  finite-volume operators, or should stock components use a small stencil DSL?
