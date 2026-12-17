# Proposal: Stronger physics contracts

> **Status: Core framework accepted and implemented ([ADR 0003](adr/0003-stronger-physics-contracts.md)); future physics vertical slices remain proposed.**
> The core framework and Euler-hydro vertical slice (structured metadata,
> `HierarchyEpoch`/`StageTimeId`, minimal nominal quantities, typed task
> registration & views, per-resource per-axis stencils, plan-visible lifecycle
> predicates, runtime-owned diagnostic reductions, and debug NaN sentinel
> auditing) are accepted in [ADR 0003](adr/0003-stronger-physics-contracts.md)
> and implemented. Phase 3 and Phase 5 extensions (effect signatures,
> `EnergyFamily`, `CarryPolicy`, MHD, passive scalars, retry, particles, and
> cosmology) remain proposed for vertical-slice co-landing with their concrete
> physics consumers. This document extends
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
cell-, face-, and edge-centered data (see
[Quokka historical bug classification](quokka-bug-classification.md) for the
concrete 2025–2026 Quokka regressions motivating each class).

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

### Design constraint: minimal plugin-authoring surface

Contract safety fails in practice if physics authors must memorize a large
vocabulary of wrapper types and scheduler concepts. The contract surface is
therefore intentionally split by audience and minimized at the plugin seam:

- **Simulation users (Python)** see none of these C++ types; Python case
  scripts remain unchanged.
- **Core compiler and runtime code** owns `ResourceVersion`, `StageTimeId`,
  `HierarchyEpoch`, `Lifecycle Predicate`s, and `AllocationBinding`. Physics
  plugin authors never name or construct these lifecycle types.
- **Physics plugin authors** learn a small, concrete surface:
  - **2 Task forms:** `explicit_rhs` (returning `FluxOf<T>` or `RateOf<T>`) and
    `local_update` (cell-local finite-time solve).
  - **2 Read views:** `CellReadView<T>` and `FaceReadView<T, Axis>`.
  - **Minimal guarded-seam quantities:** wrap *only* the small set of
    confusion-prone quantities backed by historical bugs—energy decomposition
    (`qk::hydro::TotalEnergy` vs. `qk::mhd::TotalEnergy` vs.
    `qk::hydro::InternalEnergy`), time kinds (`AbsoluteTime` vs. `Duration`),
    reference frames (`GridVelocity` vs. `ParticleVelocity`), and state vs.
    effect (`T` vs. `FluxOf<T>` / `RateOf<T>`). Internal numerical
    intermediates (slopes, limiters, wave speeds, star states, `gamma`, `cfl`)
    remain plain `amrex::Real`.
  - **Short, namespace-scoped names + `auto`:** domain headers
    (`<pyquokka/physics/hydro.hpp>`, `<pyquokka/physics/mhd.hpp>`, etc.)
    provide short names (`qk::hydro::TotalEnergy` vs. `qk::mhd::TotalEnergy`)
    spelled once in small input/output structs, while kernel bodies rely on
    `auto`.
- Specialized contracts (`CarryPolicy`, `ExchangeEffect`, `EdgeView`,
  `EnergyFamily`) enter only when authoring passive-scalar exchanges, particle
  coupling, or MHD induction—never for ordinary hydro, cooling, or chemistry
  plugins.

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
- Keep the plugin-authoring vocabulary small so ordinary operators remain
  concise and easy to imitate without memorizing scheduler internals.

## Non-goals

- Prove that an arbitrary numerical formula implements the intended physical
  model.
- Build a general-purpose C++ dimensional-analysis library or wrap every
  internal Riemann-solver scalar intermediate in a nominal type.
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
template <typename Meaning, typename Measure = Proper>
class Quantity;

using HydroTotalEnergyDensity = Quantity<HydroTotalEnergy>;
using MhdTotalEnergyDensity   = Quantity<MhdTotalEnergy>;
using InternalEnergyDensity   = Quantity<GasInternalEnergy>;
using MagneticEnergyDensity   = Quantity<MagneticEnergy>;
using GridVelocity            = Quantity<Velocity, GridFrame>;
using ParticleVelocity        = Quantity<Velocity, ParticleFrame>;
using AbsoluteTime            = Quantity<TimePoint>;
using Duration                = Quantity<TimeInterval>;

// Orthogonal composition: future extensions add a tag, never an N x M matrix:
//   Quantity<mhd::BorisMomentum>          — Boris-corrected conserved momentum
//   Quantity<T, Comoving<Formulation>>    — cosmological comoving variables
```

Because `Meaning` already determines physical dimensions uniquely, structured
dimensions live on the `Field` / `SemanticType` metadata in the Semantic Graph
and Execution Plan rather than as a C++ template algebra parameter on
`Quantity`. Future physics extensions such as Boris-corrected MHD momentum
(`mhd::BorisMomentum`) or cosmological comoving variables (`Comoving<T>`)
compose orthogonally in $O(N + M)$ conversions without multiplying hand-written
types.

Quantities with the same dimensions are not implicitly interchangeable:

- `HydroTotalEnergyDensity` ($E_\mathrm{int} + E_\mathrm{kin}$) and
  `MhdTotalEnergyDensity` ($E_\mathrm{int} + E_\mathrm{kin} + E_\mathrm{mag}$)
  are **distinct nominal Semantic Types**. Because PyQuokka selects hydro
  versus MHD at runtime, separating their Semantic Types prevents a hydro-only
  consumer from binding to an MHD energy Field.
- Composite conserved energy types such as `MhdTotalEnergyDensity` do not
  permit dimensionless scalar rescaling (`*= scale_factor`), since magnetic
  energy does not scale proportionally with gas density during particle
  creation or accretion.
- `AbsoluteTime` and `Duration` have compatible units but different meaning.
  Frame conversion and adding a duration to an absolute time are explicit named
  operations.
- Transport Fluxes (`FluxOf<T>`) and Local Sources (`RateOf<T>`) are distinct
  from cell-averaged state quantities `T`.

Because internal solver arithmetic (slopes, wave speeds, star states) remains
plain `amrex::Real`, `Quantity` does not need a full compile-time
dimensional-analysis algebra. Only the minimal conversion seam between guarded
boundary quantities and internal solver structs (such as `PrimitiveState`),
along with GPU `Checked<T>` failure propagation, remains open; see
[Open questions](#open-questions).

In implementation headers, these nominal types should be exposed under short,
domain-scoped namespaces (for example `qk::hydro::TotalEnergy` vs.
`qk::mhd::TotalEnergy`, `qk::hydro::InternalEnergy`, `qk::hydro::Density`,
`qk::mhd::MagneticField`) rather than long compound identifiers, so plugin
authors do not have to memorize verbose names.

Dimensions should be a structured value in the Semantic Graph and Execution
Plan, not a free-form string. Canonical serialization records normalized base
dimension exponents and any frame or measure tag. Unit scales belong to typed
parameters and input adaptation; native kernels operate in the plan's selected
unit system.

### Typed kernel access

Each callback receives a task-specific invocation type exposing only its
declared quantities:

```cpp
struct CoolingViews {
  CellReadView<Density> density;
  CellReadView<MomentumDensity> momentum;
  CellReadView<HydroTotalEnergyDensity> total_energy;
};

struct CoolingResult {
  RateOf<HydroTotalEnergyDensity> total_energy_rate;
};

AMREX_GPU_HOST_DEVICE auto evaluate_cell(
    Density density, InternalEnergyDensity internal_energy) -> CoolingResult;
```

`CellReadView<T>` (and `FaceReadView<T, Axis>`) is a zero-overhead typed
accessor over a resolved AMReX view. It is not a per-element wrapper stored in
the `MultiFab`. Access produces or accepts tagged scalar values that are
expected to inline away in device code. The plugin cannot request another Field
by string or component offset from inside the callback. Local Sources carry
rate types (`RateOf<T>`) on conserved Fields per
[ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md).

Task-specific invocation structs are hand-authored with typed view fields and
bound through one typed registration builder so the C++ callback signature and
serialized contract stay in sync. Code generation is intentionally avoided
unless multiple real multiphysics operators demonstrate that hand-authored
typed view structs are too verbose.

### Authoritative constitutive conversions

Quantities that are routinely reconstructed from conserved state must have one
authoritative constructor per energy Semantic Type, and an EOS never accepts
either total-energy type directly:

```cpp
AMREX_GPU_HOST_DEVICE auto recover_internal_energy(
    HydroTotalEnergyDensity total, MomentumDensity momentum, Density density)
    -> Checked<InternalEnergyDensity>;

AMREX_GPU_HOST_DEVICE auto recover_internal_energy(
    MhdTotalEnergyDensity total, MomentumDensity momentum, Density density,
    MagneticFluxDensity magnetic_field) -> Checked<InternalEnergyDensity>;

AMREX_GPU_HOST_DEVICE auto pressure(
    Density density, InternalEnergyDensity internal_energy) -> Pressure;
```

Because `HydroTotalEnergyDensity` and `MhdTotalEnergyDensity` are distinct
Semantic Types, the 3-argument hydro overload cannot compile against an MHD
total-energy view, and plan validation rejects binding a hydro-only consumer to
an MHD total-energy Field.

The return is `Checked<T>` when construction can fail because of floating-point
values. A caller must explicitly propagate failure, apply an authorized floor,
or invoke a declared repair policy before obtaining `T`. (How `Checked<T>`
transports per-cell failures on GPU without encouraging silent flooring, and
how it interacts with post-candidate validation, remains open; see
[Open questions](#open-questions).)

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

- an EOS requirement for internal energy bound to either total-energy type;
- a `HydroTotalEnergyDensity` requirement bound to an `MhdTotalEnergyDensity`
  Field (or vice versa);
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
    Density, MomentumDensity, HydroTotalEnergyDensity, AdvectedScalars>;

Task("EulerFlux")
    .method_of_lines()
    .implements(HydroTransport{})
    .reads(HydroTransport::state())
    .contributes(HydroTransport::fluxes());
```

The effect set expands against the selected Field schema. If three passive
scalar Fields are installed, `AdvectedScalars` expands to all three.

Passing pre-zeroed write views alone does **not** guarantee completeness: a
kernel that omits a loop over a runtime-cardinality family (such as
`AdvectedScalars` or multi-group radiation) or skips writing a component still
compiles and leaves valid finite zeros in the output buffer. Completeness is
therefore enforced at two levels:

1. **Fixed-arity operations and exchanges** return **non-default-constructible**
   result structs by value rather than mutating pre-zeroed write views, so
   every required flux, source, or exchange disposition must be explicitly
   constructed at compile time.
2. **Runtime-cardinality families** (`AdvectedScalars`, multi-group radiation,
   and newly initialized particle components) use mandatory per-element
   combinators/iterators **and** debug-mode **NaN poisoning**: in debug and CI
   validation builds, the runtime initializes output contribution buffers,
   boundary ghost slots, and freshly allocated particle components to `NaN`
   before invoking the callback and asserts finiteness afterward, catching any
   unwritten slot immediately.

This completeness rule applies within a declared operation, not across every
Field in the simulation. A cooling Task may legitimately contribute only an
energy Local Source. It must not be forced to mention density or momentum.
Components therefore declare explicit evolution families (including an
`EnergyFamily` grouping conserved density, momentum, total energy, optional
magnetic field, and optional dual-energy internal energy so runtime intents
such as `ThermodynamicChange` can recompose energy algebraically without an
EOS) and operation signatures rather than relying on names or global inference.

### Structured evolution and carry policies

`conservation_role` becomes a structured `Evolution` value on `Field`. The
initial set distinguishes three evolved roles:

- `conserved`: updated through Transport Fluxes and authorized Local Sources;
- `constrained`: evolved by a specialized runtime update, such as constrained
  transport; and
- `carried`: a conserved passive Field that follows another conserved quantity
  under declared exchange operations.

Derived quantities (such as pressure, temperature, or sound speed) remain
constitutive adapters inside kernels rather than declared `Field`s unless a
concrete cross-Task producer–consumer seam exists (such as a gravitational
potential produced by a hierarchy solver), following the seam test in
[Proposal: Heterogeneous physics execution](physics-execution-design.md).
Diagnostics remain a component kind (`ComponentKind::diagnostic`) consuming
`SynchronizedHierarchyView` rather than a `Field` evolution role.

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
effect signature for cell-centered `Transport Flux` contributions. The plan
validator compares expanded effect sets before execution. A fallback may use a
different footprint, numerical order, or temporary storage, but it cannot
weaken the operation's effects. An explicitly documented degraded model is a
different component with a different capability, not a fallback.

**Deferred:** coupled constrained-transport and parabolic/resistive fallback
substitutability (for example, ensuring a resistive-MHD FOFC fallback pairs its
resistive EMF with the corresponding resistive energy `Transport Flux`) is
deferred until constrained transport and resistive operators are designed.

### Effect validation rules

The native validator must reject a plan when:

- a callback signature and its serialized Task contract disagree;
- a required member of an expanded effect set has no output slot;
- a callback has write access outside its effect signature;
- a fallback's effect signature differs from its primary method;
- a carried Field has no disposition in a coupled exchange;
- a diagnostic component attempts write access to evolved state; or
- a conservation ledger omits a declared transfer participant.

[ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md) remains in
force. A Transport Flux, Local Source, constrained update, and finite-time
exchange are distinct effects with different authorities and runtime treatment.

## Addition 3: lifecycle and spatial typestates

### State identity

A state view is governed by more than its raw storage allocation. Rather than
encoding every lifecycle dimension in a multi-parameter C++ `StateView<...>`
template, PyQuokka splits enforcement cleanly across compile-time concrete view
types and plan/runtime predicates:

```cpp
template <typename QuantityT> class CellReadView;
template <typename QuantityT, Axis A> class FaceReadView;
template <typename QuantityT, Axis A> class FaceFluxView;
template <typename QuantityT> class CellRateView;
```

- **Concrete C++ view types** statically enforce nominal quantity identity,
  access mode (`read`, `contribute`, `create`), centering, and axis.
- **Plan-level validation and runtime invocation binding** enforce lifecycle
  properties before a callback can obtain a view:
  - `Version`: `interval-start`, `step-start`, `working`, `stage-input`, or
    `candidate` (matching the five `ResourceVersion` roles in
    [Proposal: Heterogeneous physics execution](physics-execution-design.md));
  - `StageTimeId`: a bound stage-time identity shared across all views in one
    invocation, never an independently supplied raw floating-point value;
  - `HierarchyEpoch`: the hierarchy layout and ownership generation; and
  - `Validity`: established ghost regions and numerical admissibility
    predicates.

This keeps C++ build times short and diagnostics readable while guaranteeing an
invocation cannot obtain a view unless its preconditions hold.

### Lifecycle predicates

Plan operations establish and consume explicit predicates:

```text
CommittedStepStart(epoch, step_time)
  -> FillPatch
GhostsValid(epoch, stage_time, resource, region)
  -> EnforceAdmissibility
AdmissibleStageInput(epoch, stage_time)
  -> EvaluateEffects
PrivateCandidate(epoch, stage_time)
  -> ValidateCandidate
WorkingState(epoch, stage_time)
  -> CommitLevelStep
CommittedStepStart(epoch, next_step_time)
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

Physics callbacks never mutate committed state. They fill private candidates,
Transport Fluxes, Local Sources, or exchanges. The runtime publishes a
candidate and commits flux-register or particle updates only after validation
and acceptance.

When subdivided `Level Step` retry is enabled (as proposed in
[Proposal: Heterogeneous physics execution](physics-execution-design.md#subdivided-retry)),
each `Level Step` attempt executes against private candidate and
time-integrated flux buffers relative to the level's last committed
`step-start` state (while `interval-start` remains untouched for coarse–fine
child interpolation across the `Level Interval`). Rejection discards that
attempt's private candidate and flux buffer without mutating `step-start`,
`interval-start`, flux registers, or committed particle state. Previously
committed `Level Step`s within the `Level Interval` are never rolled back.

### Structured spatial layout

Spatial centering is structured cleanly across two layers:

- **Field and storage declarations** use whole-Field layouts matching
  [Proposal: Heterogeneous physics execution](physics-execution-design.md):

```cpp
Layout::cell()
Layout::face_vector()
Layout::edge_vector() // when constrained-transport EMFs are added
```

  so `AmrHierarchy` and `AmrPolicy::divergence_preserving()` manage a vector
  face Field (such as $\mathbf{B}$) as one coherent allocation.
- **Kernel view access** selects axis-tagged directional views
  (`FaceReadView<T, Axis::x>`, `FaceFluxView<FluxOf<T>, Axis::y>`,
  `EdgeView<T, Axis::x, Axis::y>`), so a kernel cannot pass an `x`-face view
  where a `y`-face or edge view is required without an explicit, reviewable
  permutation.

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
arbitrarily grow it.

**Enforcement boundary for spatial contracts:**

- **Static axis and centering types** (`FaceReadView<T, Axis::x>`,
  `FaceFluxView<FluxOf<T>, Axis::y>`, `EdgeView<T, Axis::x, Axis::y>`)
  prevent array, centering, and axis confusion at callback boundaries; they do
  **not** statically prevent out-of-footprint `Array4` indexing or wrong
  `(i, j, k)` offset signs inside a kernel.
- **Debug-mode NaN poisoning** audits kernel reads against declared regions: in
  debug and validation builds, the runtime poisons ghost cells outside each
  read's declared footprint (and stock components poison uninitialized
  plugin-private reconstruction scratch boxes) with `NaN` before invocation and
  checks that no `NaN` propagates into valid outputs (mitigating
  [`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md#4-declared-contracts-are-not-checked-against-what-kernels-do)).
- **Direction and sign mistakes** in stencil offsets inside a kernel (such as
  straddling the wrong transverse face in EMF averaging) remain outside static
  layout types and are caught by **Hypothesis transpose, reflection, and
  rotation symmetry tests**
  ([Testing physics operators](plugin-authoring.md#testing-physics-operators)).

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
| C++ source checking | Nominal quantities (including `HydroTotalEnergyDensity` vs. `MhdTotalEnergyDensity`), non-default-constructible fixed-arity return structs, callback signatures, access modes, layouts, axes, frames, and explicit conversions. |
| Component construction | Internally consistent Field, operation, fallback, and exchange declarations. |
| Plan validation | Provider compatibility, complete expanded effect sets, ordering predicates, ghost requirements, time binding, and restart compatibility. |
| Callback invocation | Epoch validity, region bounds, and correspondence between the bound invocation and its typed view. |
| Debug/CI sentinel auditing | NaN poisoning of out-of-footprint ghosts, plugin-private scratch, output contribution buffers, boundary ghost slots, and newly initialized particle slots, with post-kernel finiteness checks. |
| Numerical & property validation | Finiteness, positivity, admissibility, divergence, conservation residuals, and Hypothesis transpose/reflection/rotation symmetry tests. |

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

- Add nominal quantity tags (`HydroTotalEnergyDensity`, etc.) and concrete
  typed resolved accessors (`CellReadView<T>`, `FaceFluxView<FluxOf<T>, Axis>`).
- Bind hand-authored task-specific view structs through one typed registration
  builder (no code generation).
- Migrate the stock Euler/HLLC component first, returning fluxes by value via a
  non-default-constructible struct.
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

### Phase 5: vertical-slice co-landing with physics consumers

In accordance with
[`AGENTS.md`](https://github.com/BenWibking/pyquokka/blob/main/AGENTS.md), each
contract slice lands **together with its first concrete physics consumer and
tests** rather than speculatively ahead of physics:

- **Euler hydro (existing consumer):** structured metadata,
  `HydroTotalEnergyDensity` vs. `InternalEnergyDensity`, concrete typed views,
  non-default-constructible flux return structs, and debug NaN poisoning of
  out-of-footprint ghosts and outputs.
- **MHD vertical slice:** `MhdTotalEnergyDensity` (no dimensionless rescaling),
  `Layout::face_vector()` with axis-tagged `FaceReadView<T, Axis>`, single
  stage-time binding across cell and face views, and divergence-preserving
  fine-data retention on regrid.
- **Passive scalars and physical BCs:** `Evolution::carried`, `CarryPolicy`,
  and runtime-cardinality combinators + debug NaN-poisoned completeness checks.
- **Retry vertical slice:** transactional `Level Step` candidate/flux buffers
  with `interval-start` vs. `step-start` separation.
- **Particles vertical slice:** `AbsoluteTime` vs. `Duration`, `GridFrame` vs.
  `ParticleFrame` velocities, `Admissible` pre-particle ordering,
  `HierarchyEpoch` attachment validation, birth-slot NaN auditing, and
  transactional `ExchangeEffect` conservation ledgers.

PyQuokka's source interface is currently unreleased and its in-tree plugins
migrate together. These changes should therefore replace source interface v1
in place without a compatibility facade. If v1 is released before this work
lands, the changes require a v2 source interface.

## Testing strategy

Each historical bug family should become a negative contract test (or debug
sentinel / property test where static typing does not reach):

- binding either total-energy type to an EOS internal-energy input does not
  type-check;
- binding `MhdTotalEnergyDensity` to a `HydroTotalEnergyDensity` consumer or
  calling the 3-argument hydro recovery on MHD energy fails compilation or plan
  validation;
- rescaling `MhdTotalEnergyDensity` by a dimensionless scalar does not
  type-check;
- a fixed-arity transport or exchange kernel omitting a member does not
  compile, and a runtime-cardinality callback omitting a passive scalar,
  radiation group, or particle accumulator fails debug NaN-poisoned finiteness
  checks;
- a transport fallback missing a selected `Transport Flux` effect is rejected;
- a gas-particle exchange omitting a carried scalar is rejected;
- a Task requiring admissible state cannot precede the repair operation;
- cell- and face-centered inputs cannot bind different stage times;
- a two-cell read footprint produces at least two allocated ghost cells, and
  reading outside the declared footprint or from uninitialized scratch fails
  debug NaN-poisoned runs;
- a face or edge axis mismatch does not type-check, and wrong internal stencil
  offset signs fail Hypothesis symmetry/transpose tests;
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
2. an EOS that requests internal energy cannot be called with either
   total-energy type (`HydroTotalEnergyDensity` or `MhdTotalEnergyDensity`);
3. every selected member of a declared coupled update has a mechanically
   checked effect;
4. fallback and primary implementations have identical effect signatures for
   cell-centered `Transport Flux` contributions (coupled constrained-transport
   and resistive fallbacks deferred);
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

### A general-purpose dimensional-analysis library

Wrapping every scalar inside Riemann solvers, limiters, and iterative root
finders with compile-time SI-unit algebra would inflate the vocabulary plugin
authors must remember, hurt compiler diagnostics, and push authors to unwrap
`.raw()` at kernel entry. Wrapping only the small set of confusion-prone
boundary quantities captures the real historical bug classes while keeping
kernel internals plain `amrex::Real`.

### Assertions inside individual kernels

Assertions are useful for value-dependent refinements but cannot establish
cross-Task completeness, ordering, ownership, or restart compatibility. Those
properties belong to component and plan validation.

## Open questions

- What minimal conversion seam between guarded boundary `Quantity` types and
  plain-`Real` internal solver structs (such as `PrimitiveState` in HLLC/HLLD)
  preserves safety at the energy/frame/time seams without inviting arbitrary
  `.raw()` unwrapping?
- How should `Checked<T>` transport per-cell failures on GPU (status returns,
  invocation-local failure mask, or both) without inviting silent
  `.value_or(floor)` workarounds, and how should it compose with post-candidate
  validation in
  [Proposal: Heterogeneous physics execution](physics-execution-design.md)?
- Which dimension basis and unit-system identifier should be canonical in
  serialized plans?
- *(Deferred until constrained transport and resistive MHD design)* How should
  constrained evolution effect sets represent coupled magnetic and resistive
  total-energy updates and their FOFC fallbacks without exposing
  constrained-transport internals?
- Which conservation checks remain mandatory in production, and which may be
  sampled or reduced diagnostically?
- Can per-resource stencil declarations remain concise enough for ordinary
  finite-volume operators, or should stock components use a small stencil DSL?
