# Proposal: Heterogeneous physics execution

> **Status: Proposal for review (not implemented).** This document proposes a
> possible next architecture step for PyQuokka's native physics execution. It is
> **not** an accepted specification and does not describe the current source
> interface. Accepted behavior is documented in [Architecture](architecture.md),
> [ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md),
> [ADR 0002](adr/0002-bounded-amr-subcycles.md), and
> [ADR 0003](adr/0003-stronger-physics-contracts.md).

The proposal addresses three limitations of the prototype:

1. the native hierarchy supports only one packed, checkpointed, cell-centered
   state bundle;
2. every physics Task must be a level-local explicit Method-of-Lines Operator;
3. an integrator can express explicit Runge-Kutta stages but not operator
   splitting, independently clocked physics, or explicit-implicit methods.

The design deliberately does not introduce a public `FieldStore`, a scratch
allocator, or a general Prepare Task. AMReX remains responsible for memory
allocation. Plugins directly allocate implementation-private `MultiFab`s.
PyQuokka manages storage only when a Resource is authoritative or its identity
crosses a Task or runtime seam.

## Goals

- Preserve C++ ownership of distributed mesh state and execution policy.
- Preserve the distinction between a Transport Flux and a Local Source.
- Support checkpointed cell-centered and face-centered evolved Fields.
- Allow explicit physics and finite-time local physics updates to compose
  without either owning the simulation driver.
- Support explicit Runge-Kutta, symmetric operator splitting, nested
  subcycling, and explicit-implicit stage composition.
- Support optional per-stage first-order flux correction for Explicit RHS
  Tasks without transferring ownership of stage updates to plugins. Each
  repair is confined to the stage that evaluated the flux.
- Support forward-progress retry of a rejected Level Step by rolling the level
  back to its last committed state and continuing the Level Interval with
  smaller Level Steps, without changing any Task contract.
- Keep plans deterministic, inspectable, canonically serializable, hashable,
  and restart-verifiable.
- Keep the common explicit Method-of-Lines plugin nearly as simple as it is in
  source interface v1.
- Permit device-callable constitutive models, such as an EOS, opacity model,
  cooling law, or dust stopping-time model, to remain inside numerical
  kernels.

## Non-goals

- Python does not compile or execute physics graphs.
- Plugins do not receive unrestricted packed state or ownership of hierarchy
  lifecycle.
- Plugin-private temporary arrays are not declared as Fields or Resources.
- PyQuokka does not wrap or replace AMReX arenas.
- The initial implementation does not provide arbitrary plugin-defined
  execution opcodes.
- The initial implementation does not provide a generic Task that creates an
  auxiliary Field.
- Retry is limited to halving the Level Step at the failing level and
  continuing from that level's last committed Level Step, as Quokka does. The
  initial design does not shrink the global timestep for later coarse steps in
  response to a retry, does not retry at a level other than the one that
  rejected, and does not restore a larger Level Step within a Level Interval
  once it has been halved.
- Particle Collections and hierarchy-wide solvers require later, distinct
  execution forms.
- This proposal does not itself implement constrained transport, particle
  lifecycle, explicit thermal conduction, physical viscosity, physical
  boundary conditions, or checkpoint migration.
- Explicit thermal conduction is deferred until the temporal program can
  compose a refluxed conservative explicit advance as an operator-split
  half-step. It must not be represented as a Local Source or Local Update merely
  to fit the initial splitting interface.
- Physical viscosity is deferred until the timestep interface has a concrete
  contract for state-dependent parabolic stability constraints. A later
  viscosity Module must contribute both conservative Transport Fluxes and its
  own timestep constraint; the runtime must not consider only the hyperbolic
  hydrodynamic signal speed.

## Existing invariants retained

The following prototype invariants remain load-bearing:

- Python is a case-description layer. It selects compiled components and
  supplies parameters and leaf callbacks.
- The native compiler produces the Semantic Graph, Resolved Graph, and
  Execution Plan.
- `AmrHierarchy` owns authoritative distributed AMReX storage.
- `RunSession` owns plan traversal, timestep selection, AMR lifecycle,
  synchronization, diagnostics, steering, and persistence.
- An explicit physics Task evaluates a Method-of-Lines right-hand side from a
  supplied stage state.
- A Transport Flux represents transfer between control volumes and
  participates in flux-register accounting and reflux.
- A Local Source represents creation, destruction, or exchange within a
  control volume and never enters a flux register.
- Each explicit invocation receives private, zeroed contribution storage. The
  runtime reduces contributions before applying the stage update.
- Physics kernels receive only callback-scoped views of declared Fields.
- Checkpoints are written only at synchronized coarse-step nodes.

## Proposed terminology

Four terms in this document are provisional. If this design is accepted, they
should be added to [`CONTEXT.md`](https://github.com/BenWibking/pyquokka/blob/main/CONTEXT.md)
and used consistently in the implementation.

**Local Update**:
A finite-time, cell-local transformation of a declared set of evolved Fields.
A Local Update may use a closed-form or iterative method and may fail. It is
not an explicit rate and is not a Local Source.

**Evolution Partition**:
A declared set of evolved Fields and physics Tasks that share a clock and a
temporal method. A partition is a scheduling concept, not a physical storage
bundle.

**Level Interval**:
The time interval the AMR schedule assigns to one level within a coarse step:
the coarse timestep at level 0 and one ratio-two substep at each finer level.
The level's time, step counter, and slot swap advance once per Level
Interval, and children interpolate between its start and end states.

**Level Step**:
The sequence of plan instructions that advances one level from its last
committed state to its next committed state over one sub-interval of a Level
Interval. A Level Step is the unit of rollback and commit: every explicit
stage, Local Update, and nested subcycle loop executed for that level between
two commits either succeeds together or is discarded together. A committed
Level Step is never rolled back. A Level Interval is covered by one Level
Step unless a rejection halves the Level Step, after which the remainder of
the Level Interval is covered by smaller Level Steps.

This document uses **constitutive adapter** for a compiled, device-callable
implementation of material behavior such as an EOS or opacity model. A
constitutive adapter is called from inside a numerical kernel and is not a
scheduled Task.

## Ownership and storage categories

Storage is classified by semantic ownership rather than by allocation
mechanism:

| Data | Owner | Plan-visible | Checkpointed |
| --- | --- | --- | --- |
| Accepted evolved Field | `AmrHierarchy` | yes | according to Field policy |
| Runtime working, stage, or candidate version | `AmrHierarchy` | yes | no |
| Primary or fallback Transport Flux contribution | current runtime invocation | yes | no |
| Local Source contribution | current runtime invocation | yes | no |
| First-order repair mask | current runtime stage | yes | no |
| Level Step time-integrated Transport Flux | current Level Step | yes | no |
| Level Step start version, distinct from the Level Interval start once a Level Step has committed | `AmrHierarchy` | yes | no |
| Temporary used entirely inside one callback | plugin | no | no |
| Constitutive tables or handles | constitutive adapter | identity only | by provenance policy |

AMReX arenas allocate the underlying memory in every category. Ownership in
this table describes who controls lifetime, publication, and access, not who
implements raw allocation.

### The seam test for a Resource

A temporary becomes a declared Resource only if another Task or the generic
runtime must identify it. If deleting or fusing the Task seam would eliminate
the temporary, it remains a plugin implementation detail.

Examples that remain plugin-private include:

- primitive variables and reconstructed interface states;
- slopes and shock-flattening coefficients;
- Riemann-solver wave speeds;
- Newton iterates, residuals, and Jacobian work arrays;
- reconstruction intermediates used to construct a first-order fallback flux;
- radiation source buffers assembled and consumed inside one coupled update.

The gravitational potential may eventually become a Resource produced by a
hierarchy solver and consumed by distinct mesh and particle updates. That case
would justify a producer-consumer seam, but it does not justify a general
Prepare Task in the initial interface.

## Field and allocation model

### Field declarations

A Field continues to combine semantic identity and storage schema. Storage
properties become typed values rather than unconstrained strings.

Illustrative authoring syntax:

```cpp
auto density =
    Field("org.pyquokka.hydro.density.cell_average@1")
        .value_type(ValueType::real64)
        .layout(Layout::cell())
        .persistence(Persistence::checkpointed)
        .evolution(Evolution::conserved())
        .amr(AmrPolicy::conservative_cell_average());

auto magnetic_field =
    Field("org.pyquokka.mhd.magnetic_flux_density.face_average@1")
        .value_type(ValueType::real64)
        .layout(Layout::face_vector())
        .persistence(Persistence::checkpointed)
        .evolution(Evolution::constrained())
        .amr(AmrPolicy::divergence_preserving());
```

The initial implementation needs these concepts:

- `ValueType`: governs `Field` and `Resource` allocations bound through
  `AllocationBinding` (initially `real64`; integer `Field` storage should be
  added only with a concrete physics consumer; FOFC repair masks are a distinct
  runtime stage artifact, not a `Field` or `Resource`);
- `Layout`: cell and directional face (`Layout::cell()`,
  `Layout::face_vector()`, and later `Layout::edge_vector()` for EMFs);
- `Persistence`: checkpointed or runtime-only;
- `Evolution`: `conserved`, `constrained`, or `carried` (passive scalars with
  an explicit carry policy);
- `AmrPolicy`: conservative cell average or divergence-preserving face-field
  transfer.

Directional edge storage is required for MHD EMF contributions, but an EMF is
not necessarily a persistent Field. It can be introduced as a distinct
contribution allocation when the constrained-transport update is designed.

### Logical Resources and physical allocations

Plugins refer to logical Resources. They do not refer to packed bundles,
component offsets, or AMReX objects by storage identity.

The compiler binds logical Resources to physical allocations:

```cpp
struct AllocationBinding {
  AllocationId id;
  Layout layout;
  ValueType value_type;
  Persistence persistence;
  int components;
  int ghost_cells;
  AmrPolicy amr_policy;
};

struct ResourceBinding {
  SemanticTypeId semantic_type;
  ResourceVersion version;
  AllocationId allocation;
  int component_offset;
  int components;
};
```

`ResourceVersion` initially distinguishes:

- `interval-start`: the level's state at the start of the current Level
  Interval, which children read for coarse-fine interpolation and which the
  Level Interval commit swaps;
- `step-start`: the level's last committed state and the start of the current
  Level Step, which coincides with `interval-start` until a Level Step commits
  within the Level Interval;
- `working`: a partition's latest published state within the current Level Step
  (after an explicit advance or Local Update, before Level Step commit), which
  sequentially split cross-partition consumers may read;
- `stage-input`: the bound input version of an explicit stage;
- `candidate`: a private provisional state written by an explicit stage or
  Local Update before validation and publication.

The compiler may pack compatible Fields into one allocation. Compatibility
includes layout, value type, persistence, AMR policy, ghost requirements, and
required version lifetime. Semantic identity never depends on packing.

### `AmrHierarchy` remains the owner

No public `FieldStore` is introduced. `AmrHierarchy` replaces its fixed
`state_old_`, `state_new_`, and related members with plan-driven level
allocations. This can be implemented as a private allocation table:

```cpp
class AmrHierarchy final : public amrex::AmrCore {
  LevelAllocation &allocation(AllocationId id, int level);
  LevelAllocation const &allocation(AllocationId id, int level) const;
};
```

`LevelAllocation` contains the AMReX object appropriate to the bound layout:

- a cell-centered `MultiFab`; or
- an array of directional face-centered `MultiFab`s.

The hierarchy owns allocation, initialization, clearing, time-version swaps,
regridding, interpolation, restriction, and checkpoint enumeration. The
runtime requests logical versions through bound plan instructions rather than
assuming one universal old/new state bundle.

### Plugin-private `MultiFab`s

Plugins allocate private scratch directly with AMReX. A level-scoped
invocation may expose read-only layout metadata without exposing unrelated
state:

```cpp
struct LevelLayout {
  amrex::BoxArray const &boxes() const;
  amrex::DistributionMapping const &distribution() const;
  amrex::Geometry const &geometry() const;
};
```

A plugin may then construct ordinary AMReX objects:

```cpp
amrex::MultiFab primitive(invocation.layout().boxes(),
                          invocation.layout().distribution(),
                          primitive_components, ghost_cells);
```

The source interface does not prescribe allocation caching. A plugin may
organize and reuse scratch within one invocation. Retaining layout-dependent
scratch across invocations requires a future lifecycle design and is outside
this proposal.

## Constitutive adapters

Material behavior that depends on the current value of a nonlinear iterate
must remain inside that iteration. It must not be precomputed into a mesh
Field merely to fit the scheduler.

An opacity interface should therefore be a compile-time device-callable
contract:

```cpp
template <class Model>
concept OpacityModel = requires(Model model, Real rho, Real temperature,
                                int group) {
  { model.planck(rho, temperature, group) } -> std::same_as<Real>;
  { model.energy_mean(rho, temperature, group) } -> std::same_as<Real>;
  { model.flux_mean(rho, temperature, group) } -> std::same_as<Real>;
};

template <OpacityModel Opacity, class EquationOfState>
struct RadiationMatterCoupling {
  Opacity opacity;
  EquationOfState eos;

  AMREX_GPU_DEVICE
  auto solve_cell(CellState const &state, Real dt) const -> CellResult;
};
```

The solve evaluates opacity at every iterate for which the residual or
Jacobian requires it. The adapter may hold trivially copyable device table
views. Host-side table loading and device transfer occur during compiled
component initialization, not as a mesh Task.

The same pattern applies to:

- EOS backends;
- cooling and chemistry rate functions used inside local integration;
- dust stopping-time and charge models;
- resistivity models.

The concrete adapter type is compiled into the native extension and therefore
covered by build identity. External table contents require a stable digest in
simulation metadata and checkpoints when they affect restart equivalence.

## Physics Task forms

The initial interface supports two physics execution forms. It does not expose
a general operator `creates()` facility.

### Explicit RHS Task

An Explicit RHS Task is the existing Method-of-Lines Operator:

```cpp
component.task(
    Task::explicit_rhs("HydroTransport")
        .reads({density, momentum, total_energy})
        .contributes_flux({density.flux(), momentum.flux(),
                           total_energy.flux()})
        .footprint(-2, 2)
        .timestep(hydro_timestep)
        .evaluate_rhs(hydro_rhs)
        .first_order_flux(hydro_first_order_flux)
        .validate_candidate(hydro_candidate_is_admissible));
```

Its interface retains these rules:

- reads are taken from one bound stage version;
- Transport Flux and Local Source outputs are separate;
- each invocation writes private, zeroed contribution storage;
- multiple contributions are additive;
- only the runtime applies the affine finite-volume stage update;
- a Task cannot contribute both a Transport Flux and Local Source for the same
  Field;
- a Local Source requires zero spatial footprint and physical-source
  authority;
- first-order flux correction is optional, applies only to Transport Flux
  contributions, and is confined to the stage that evaluated them.

Reconstruction, constitutive calls, and intermediates used to construct both
primary and fallback fluxes remain inside the adapter implementation.

#### First-order flux correction

An Explicit RHS Task opts into first-order flux correction by providing both a
first-order flux callback and a candidate validator. These callbacks extend the
existing Explicit RHS Task Interface; they are not separate Tasks and do not
introduce a general recovery framework.

The compiler requires a repair-capable Task to provide a complete fallback for
every Transport Flux it contributes. The primary and fallback contributions
must have identical Field sets, component shapes, units, orientations, and AMR
accounting. A partial fallback is rejected because it could silently omit an
advected quantity during repair.

Completeness is enforced across additive Tasks as well as within one Task. The
compiler derives a repair closure from Explicit RHS Tasks whose Transport Flux
target Fields overlap. If any Task in that closure enables correction, every
Task in the closure must provide a complete compatible fallback. A cell flagged
by any validator in the closure causes all flux contributions in that closure
to use their fallback values on adjacent faces. This prevents a nominally
first-order repair from retaining an unrelated high-order contribution to the
same coupled Field set.

The runtime owns the repair algorithm. Every step operates on one explicit
stage and reads only that stage's bound input version:

1. evaluate the primary Transport Flux contributions from the stage input;
2. construct a private provisional stage candidate in storage distinct from
   the stage input, so the inputs remain intact for reconstruction;
3. invoke each repair-capable Task's validator with read-only access to its
   declared candidate Fields;
4. form one integer cell-centered mask per compiler-derived repair closure,
   allocated with one ghost cell, and their union for stage admissibility;
5. reduce the union across ranks; if no rank flags a cell, publish the
   candidate and skip the remaining steps;
6. synchronize every closure mask by filling its ghost cell from neighboring
   boxes, including periodic and rank boundaries, so that the two boxes
   sharing a face see the same flag for each cell adjacent to it;
7. invoke each member Task's first-order flux callback from the same stage
   input that produced the primary flux;
8. for each closure, replace every member Task's primary flux on every face
   adjacent to a flagged cell, including faces whose flagged neighbor lies in
   the synchronized ghost cell, with its corresponding first-order flux;
9. reconstruct the candidate from the unchanged stage inputs using the same
   affine stage form and the repaired stage flux, rather than incrementally
   modifying the invalid candidate;
10. invoke the validators again, reduce the result across ranks, and publish
    only if every rank reports an admissible repaired candidate.

The repair replaces only the flux evaluated by the current stage. It never
modifies a flux from an earlier stage, the weighted flux already accumulated
for flux registers, or the stage inputs. The step's accumulated weighted flux
receives the current stage's tableau weight times the repaired stage flux.

Repair flags are synchronized rather than fluxes. A face on a box boundary is
stored by both adjacent boxes. After mask synchronization, both boxes apply
the same replacement decision to that face and evaluate the same fallback flux
from identically filled ghost cells, so the duplicated copies agree without a
separate flux exchange. Validation builds may assert this agreement. Because
the fallback is evaluated only after the reduction in step 5 finds a flagged
cell, a stage that needs no repair never pays for fallback evaluation.

A validator reports admissibility; it does not modify the candidate or select
faces itself. Repair masks and fallback Transport Flux contributions are
runtime-owned, plan-visible stage artifacts because the generic runtime must
identify them for replacement and flux-register accounting. They are not
`Field`s, never cross a Task seam, are never bound through `AllocationBinding`
or governed by `ValueType`, and are never checkpointed.

If the repaired candidate remains invalid on any rank—including when
inadmissibility is induced by a `Local Source` (which flux correction cannot
fix) or when a one-pass neighbor cascade creates new invalid cells (as in
Quokka)—the stage is rejected and the Level Step rolls back to the last
committed state. The level's retry policy, not the repair pass, then decides
whether to continue the Level Interval with a halved Level Step.

### Local Update Task

A Local Update Task is a cell-local, finite-time transformation, not an
explicit rate:

```cpp
component.task(
    Task::local_update("DustDrag")
        .reads({gas_momentum, dust_momentum, magnetic_field})
        .updates({gas_momentum, dust_momentum, total_energy})
        .attempt(dust_drag_update));
```

Because a Local Update is cell-local by construction, it always has zero ghost
width (no explicit `.footprint(0, 0)` declaration is needed). A cell-local read
of a `Layout::face_vector()` Field (such as `magnetic_field` above) accesses
the $2 \times \text{AMREX\_SPACEDIM}$ bounding faces of each cell, which
likewise requires zero ghost cells.

Local Update Tasks **cannot constrain `dt`** (they do not register a
`.timestep()` callback). Stiff cooling, chemistry, and local coupling solvers
rely on internal adaptive substepping and return `UpdateStatus::rejected` when
a step cannot converge, delegating timestep subdivision to the Level Step retry
policy.

Expected adapters include:

- optically thin cooling integration;
- chemistry integration;
- implicit dust drag and charged-dust Lorentz coupling;
- implicit radiation-matter coupling.

The runtime executes a Local Update transactionally:

1. bind the declared input version;
2. create a private candidate version for the declared updated Fields;
3. initialize the candidate from the input;
4. invoke the adapter with read access to declared inputs and write access only
   to the candidate slices;
5. perform rank consensus on the result;
6. on success, publish the candidate as the Level Step's working version of
   the updated Fields, which the next instruction in the Level Step reads; on
   failure, discard it and roll back the Level Step.

Publication never writes the level's accepted version. Accepted state changes
only when the Level Step commits.

The adapter owns its cell solve, convergence test, constitutive calls, and
private scratch. The runtime owns publication and failure handling.

The initial result contract should distinguish at least:

```cpp
enum class UpdateStatus {
  success,
  rejected,
  fatal
};
```

Iteration counts and failure summaries may be returned as structured
diagnostic data, but must not affect authority over state publication.
`rejected` rolls the level back to its last committed state; the level's retry
policy then decides whether to continue with a halved Level Step. A Local
Update cannot request a specific retry or timestep. `fatal` aborts
immediately without rollback.

### Semantic update intent

An unrestricted `updates()` list can permit physically inconsistent changes,
especially to momentum and total/internal energy. Before implementing Local
Updates, the design selects a small set of named update intents that constrain
runtime commit behavior without putting an EOS or material model into the
closed generic runtime:

- `CoupledStateReplacement` *(ships first in Stage 3)*: atomically replaces a
  declared coupled write set with no runtime physics knowledge, matching
  Quokka's current semantics and unblocking stiff solves, dust drag, and
  radiation–matter coupling.
- `ThermodynamicChange` *(gated on `EnergyFamily`)*: routes internal-energy
  updates through a declared algebraic `EnergyFamily` decomposition
  ($E_\mathrm{tot} = E_\mathrm{int} + E_\mathrm{kin} + E_\mathrm{mag}$, plus
  any dual-energy auxiliary Field) rather than calling an EOS in the runtime.
  The plugin writes only the internal-energy change, and the runtime recomposes
  total energy and the auxiliary internal-energy Field while holding momentum
  and magnetic field fixed.
- later, `MechanicalSourceUpdate`, which couples momentum change to work.

These intents constrain the runtime commit implementation; they do not
prescribe the nonlinear algorithm inside the plugin.

## Evolution Partitions

An Evolution Partition groups Fields and Tasks by clock and temporal method.
It does not determine physical packing.

A coupled radiation-hydrodynamics simulation might declare:

- a `matter` partition containing hydro, passive scalars, dust transport, and
  matter-side Local Updates;
- a `radiation` partition containing radiation moments and radiation-matter
  coupling.

Every evolved Field belongs to exactly one partition. A Task declares its own
partition and, when it reads Fields owned by another partition, explicitly
declares a sequential-splitting cross-partition read rule (matching Quokka):

- a Task may read another partition's Fields only as that partition's
  `step-start` version **or** as its published `working` version after that
  partition's advance completes in the same `Level Step` (this choice is
  explicit plan data; gas state is never time-interpolated across child
  substeps);
- a coupled Local Update spanning partitions is admitted only within a temporal
  method that explicitly couples those partitions, and writes the other
  partition's `working` version, which becomes committed state at `Level Step`
  commit.

Because coupled partitions execute within one `Level Step`, a rejection inside a
child partition's subcycle loop (for example, a radiation–matter coupling
failure) rolls back the entire `Level Step`—including the already-completed
parent/matter advance—and retries at a halved `Level Step`. This differs from
Quokka, which counts radiation coupling failures and aborts rather than
retrying hydro; the extra rollback cost is accepted to keep partition states
consistent on every retry.

The compiler enforces:

- each evolved Field has exactly one temporal owner;
- each explicit Task, including its fallback flux callback, has exactly one
  stage-state binding per stage;
- when a Task selects another partition's `working` version, the producing
  partition's advance is sequenced strictly before the consuming loop in the
  same `Level Step`;
- a partition cannot advance past a synchronization point required by a
  coupled partition;
- an update spanning partitions is scheduled only in a declared coupled
  stage.

## Temporal program

An integrator constructs a structured temporal program. The native compiler
lowers it into the authoritative Execution Plan. Integrators select partitions
and Task forms; they do not inspect packed offsets or call physics adapters
directly.

The initial composition algebra is:

```cpp
sequence(...)
explicit_advance(partition, explicit_method)
apply_local_updates(partition, duration, order)
symmetric_split(partition, local_updates, inner)
subcycle(partition, parent_interval, timestep_policy, body)
retry(retry_policy, level_program)
```

### Explicit advance

`explicit_advance` expands an explicit tableau into stage instructions. Each
stage:

1. binds the step-start and stage-input versions;
2. fills required ghosts of the stage input;
3. invokes every Explicit RHS Task in the partition, writing private primary
   contributions;
4. reduces the primary contributions;
5. applies the affine stage update to a private provisional candidate;
6. validates and, when any rank flags a cell, performs one stage-local
   first-order flux-correction pass that evaluates fallback fluxes from the
   same stage input, synchronizes repair flags, and reconstructs the
   candidate from the unchanged stage inputs;
7. optionally performs a **post-update CFL check** before publication by
   re-evaluating each Explicit RHS Task's *same* `.timestep()` callback on the
   provisional candidate (rejecting the stage if
   `dt_used > cfl_tolerance * dt_candidate`, where `cfl_tolerance` is typed
   plan data—providing Quokka's `isCflViolated` generically with no duplicate
   signal-speed code);
8. accumulates the tableau-weighted, possibly repaired, stage Transport Flux
   into the step's weighted flux;
9. publishes the admissible stage candidate.

Forward Euler and SSP-RK2 remain expressible through the current coefficient
model.

Fallback flux provenance is the same for every explicit method: the
first-order flux is evaluated from the input of the stage being repaired and
enters the candidate through that stage's affine weights. For Forward Euler
this is the step-start state. For SSP-RK2 stage 1 it is also the step-start
state, and for SSP-RK2 stage 2 it is the stage-1 result. A repaired final
SSP-RK2 candidate therefore combines the unchanged stage-1 weighted flux with a
first-order stage-2 flux on repaired faces. It is not a full-step first-order
update evaluated from the step-start state. That alternative would replace a
flux already accumulated from an earlier stage and require a second
reconstruction form outside the stage algebra, so the design rejects it. Some
candidates that a full-step replacement could have repaired will instead
reject the stage. This trade is accepted to keep repair stage-local, keep one
stage-state binding per Task, and keep flux-register accounting incremental.
The stage-input binding of each fallback invocation is explicit Execution Plan
data.

### Symmetric splitting

For an ordered Local Update sequence `C` and inner evolution `H`,
`symmetric_split` expands to:

```text
C(dt / 2), forward order
H(dt)
C(dt / 2), reverse order
```

The update order is explicit plan data. It must not depend on catalog or
component registration order. Python case description or a compiled temporal
component supplies the ordered selection of Local Update capabilities.

### Nested subcycling

`subcycle` advances one partition through an interval owned by another
partition. The runtime:

1. at the start of each parent `Level Step`, evaluates all `.timestep()`
   constraints attached to the child partition's `Explicit RHS` Tasks on the
   child partition's current working state (`Local Update` Tasks do not
   constrain `dt`);
2. performs the required MPI reduction across ranks;
3. chooses a deterministic positive integer number of substeps and compares it
   against a typed plan cap (`max_substeps`); if the cap is exceeded, the
   subcycle instruction returns `rejected` so the parent `Level Step` rolls
   back and retries at a halved step rather than hard-aborting;
4. adjusts the child timestep to land exactly on the parent endpoint;
5. executes the child body for that number of substeps;
6. verifies synchronization before leaving the loop.

The loop definition and `max_substeps` cap are part of the plan hash. The
selected iteration count is per-step execution state. Because checkpoints
remain restricted to synchronized coarse-step nodes, partial-loop restart is
not initially required.

### Subdivided retry

`retry` wraps one level's complete Level Step program: every partition's
explicit advances, Local Updates, and nested subcycle loops, up to and
including the Level Step commit. The AMR schedule builder applies it to each
level's Level Interval. The retry policy is typed plan data:

```cpp
struct RetryPolicy {
  int max_retries; // maximum number of halvings within one Level Interval;
                   // 0 disables retry
};
```

The model follows Quokka's current `advanceHydroAtLevelWithRetries`. The Level
Interval is measured in `2^max_retries` progress units. The runtime keeps a
retry level `r`, initially zero, and a count of completed units, initially
zero. While units remain:

1. set the Level Step duration to the Level Interval divided by `2^r`; the
   completed units are always a whole number of such steps because every
   earlier step was at least this long;
2. execute the Level Step program from the last committed state at the time
   `interval_start + completed_units * unit_duration`, computed from the unit
   count rather than by accumulating durations;
3. fill ghosts of the Level Step start at that time, by periodic exchange at
   level 0 or by coarse-fine FillPatch from the parent's interval-start and
   interval-end versions at finer levels;
4. accumulate each explicit stage's tableau-weighted flux times the Level Step
   duration into the Level Step's time-integrated flux buffer;
5. on success, commit the Level Step: add the buffer to the conservation
   registers where this level is coarse and where it is fine, make the
   working version the level's committed state, and advance the completed
   units;
6. on rejection anywhere in the Level Step, after rank consensus, roll the
   level back to the last committed state, zero the buffer, and, if
   `r < max_retries`, increment `r` and continue from step 1; otherwise fail.

A committed Level Step is never rolled back or re-executed, and its register
contribution persists through later rejections. The retry level never
decreases within a Level Interval, so once a Level Step is halved every
remaining Level Step in that Level Interval is at least as small. The first
Level Step of every Level Interval starts at retry level zero.

Level Step commits are commits of the level's accepted state, not of the
Level Interval. The level's time, step counter, and slot swap still advance
once per Level Interval, and children interpolate between the interval-start
and interval-end versions exactly as after an unretried interval. A level
that halved its Level Step therefore still provides linear-in-time
coarse-fine interpolation across its whole Level Interval.

Because the commit instruction multiplies a time-integrated buffer by face
area rather than by the Level Interval duration, `n` committed Level Steps
contribute the same register quantity as `n` separate steps would.

The retry policy is part of the plan hash. The sequence of Level Step
durations used in a Level Interval is per-step execution state and is
reported through diagnostics. Checkpoints remain restricted to synchronized
coarse-step nodes, so no Level Step ever spans a checkpoint. Once a Level Step
has committed inside a Level Interval, the committed state differs from the
interval-start state that children and the Level Interval commit require, so
the compiler allocates one additional level-wide version for the Level Step
start when `max_retries > 0`. Until the first such commit, the Level Step start
is bound to the interval-start version without a copy.

When a Level Step is rejected at retry level `max_retries`, the runtime
performs a final rollback, writes a diagnostic single-level plotfile of the
level's last committed state and the rejected candidate, reports the level,
retry level, and rejecting Task, and terminates. No checkpoint is written,
because a level with a committed partial Level Interval is not synchronized
with the rest of the hierarchy.

### Explicit-implicit stage composition

An explicit-implicit method lowers to the same small runtime instruction set:

- affine-combine Resource versions;
- evaluate Explicit RHS Tasks;
- apply an explicit finite-volume update;
- invoke a Local Update with the stage coefficient times `dt`;
- publish or reject the candidate.

The temporal method owns coefficients and ordering. The Local Update adapter
owns the cell-local nonlinear solve. This supports radiation IMEX integration
without moving opacity or EOS evaluation into the scheduler.

## Compiler forms and lowering

The existing three native forms remain:

```text
Semantic Graph
  Fields, capabilities, Tasks, constitutive identities, partitions
          |
          v
Resolved Graph
  temporal instructions, concrete Resource versions, ordering
          |
          v
Execution Plan
  allocations, component slices, invocations, times, coefficients
```

The Semantic Graph records what is selected and which authority each
component holds. It does not contain plugin-private temporary storage.

The Resolved Graph expands temporal composition and establishes version flow.
It should make each publication and each synchronization dependency visible.

The Execution Plan binds logical Resources to allocations and callback-scoped
views. The runtime does not re-derive temporal structure or parse symbolic
Resources.

### Proposed plan instructions

The exact names are provisional, but the required behavior is:

- begin coarse step;
- maybe regrid;
- initialize conservation registers for selected Fields;
- fill stage inputs;
- evaluate an explicit partition stage, including validation, repair-flag
  synchronization, and rank consensus when repair is enabled;
- apply a Local Update transaction;
- begin/end a deterministic subcycle loop;
- begin/end a Level Interval retry loop and begin/end a Level Step within it;
- commit a Level Step: after every Task of the Level Step has succeeded, add
  its time-integrated Transport Flux to the conservation registers where this
  level is coarse and where it is fine, and make its working version the
  level's committed state;
- commit a fine substep;
- reflux selected conserved Fields;
- synchronize constrained Fields using their AMR policy;
- average down selected Fields;
- diagnostics, steering, optional checkpoint, and coarse-step commit.

The runtime instruction set should remain closed and generic. A plugin cannot
register an arbitrary instruction implementation.

Register accumulation moves from the final explicit stage, where the current
runtime performs it, to the Level Step commit instruction. Explicit stages
accumulate their tableau-weighted flux into the Level Step's time-integrated
flux buffer only. Every Level Step of a Level Interval commits before any
child substeps begin, so reflux still finds both coarse and fine
contributions in the register.

## AMR behavior

AMR operations are driven by Field policy rather than by a universal state
bundle:

- cell-centered conserved Fields use conservative interpolation, restriction,
  FluxRegister accumulation, and reflux;
- face-centered constrained Fields use their own interpolation, restriction,
  and synchronization policy;
- runtime stage versions follow the policy of their underlying Field;
- plugin-private scratch is recreated by the plugin and has no AMR lifecycle;
- Local Updates execute at the level and temporal location selected by the
  plan and do not independently synchronize levels.

Constrained transport requires a later extension that introduces
edge-centered EMF contributions and reflux-curl synchronization. The Field and
allocation model must accommodate that extension, but this proposal does not
define its complete interface.

## Failure and publication

No physics callback writes accepted state directly.

Explicit RHS Tasks write primary and optional fallback contribution scratch.
The runtime publishes only an admissible result of the stage update. A repaired
stage contributes its repaired, rather than provisional, weighted Transport
Flux to flux registers. Flux accumulated from previously published stages is
never modified by a later repair.

Local Update Tasks write a private candidate. The runtime publishes it only
after local completion, device synchronization required for status, and MPI
consensus.

### Level Step rollback

A rejected Local Update or Explicit RHS stage rolls its level back to the
level's last committed state, as Quokka does today. Rollback rests on one
plan invariant that the compiler enforces from instruction effect
declarations:

> No instruction between two commits of a level writes the valid cells of that
> level's committed version or, within a Level Interval, its interval-start
> version.

Ghost-cell fills of these versions are permitted, because ghost cells are not
part of the committed state. Stage updates, Local Update publication, reflux,
and average-down write only working, stage, or candidate versions. The
committed version therefore needs no restore copy. Quokka restores from an
explicit accepted-state copy because its forward Strang half-step mutates the
sub-step start state in place; this design forbids that write, so the Level
Step start version is itself the rollback target.

On rejection, after rank consensus, every rank performs the same rollback:

1. discard the level's working version, stage and candidate versions,
   contribution scratch, and repair masks;
2. zero the level's time-integrated Transport Flux buffer. Registers are
   untouched because the Level Step had not reached its commit instruction,
   and contributions from earlier committed Level Steps remain;
3. leave the level's time, step counter, completed-unit count, and
   pending-timestep bookkeeping at their committed values, which no
   instruction before commit modifies;
4. leave every other level unchanged. A parent level's versions and registers
   are unaffected because every parent Level Step committed before its
   children began; a child level has not started.

Rollback is level-wide, not partition-wide. A rejection inside one partition's
nested subcycle loop rolls back every partition of that level, because
partition-local rollback would leave the level's partitions at inconsistent
times.

After rollback, the level's retry policy decides what follows. If the retry
level can still be raised, the runtime halves the Level Step and continues the
Level Interval from the last committed state, as described under subdivided
retry. If the policy is exhausted, the runtime writes a diagnostic plotfile of
the failing level, reports the failure, and terminates without a checkpoint.

First-order flux correction is not a timestep retry. It is one bounded repair
pass inside an Explicit RHS stage, using fallback fluxes evaluated from that
stage's own input and repair flags synchronized across box, rank, and periodic
boundaries. If the repaired candidate fails validation on any rank, the stage
is rejected without another repair pass. Timestep subdivision belongs to the
Level Step retry policy, which runs after rollback and outside the stage.

## Checkpoint and provenance

At a synchronized checkpoint node, the runtime writes every Field whose policy
requires persistence, independent of physical packing. Checkpoint metadata
records:

- semantic type and storage schema;
- physical allocation and slice binding;
- Field AMR and persistence policies;
- selected component and constitutive-adapter identities;
- digests for external tables that affect the solution;
- canonical temporal program and bound Execution Plan;
- existing build, extension, script, diagnostic, and steering provenance.

Runtime stage candidates, contribution scratch, and plugin-private
`MultiFab`s are not checkpointed. Restart reconstructs them from accepted
state when execution resumes at the next coarse-step boundary.

## Source-interface compatibility

The source interface is currently an unreleased, build-time interface. Unless
a stable public release occurs first, this design should update source
interface v1 in place and remove superseded declarations rather than carry a
compatibility layer.

In particular, operator-facing `creates()` should be removed if the initial
implementation has no concrete Task-created Resource. Internal graph nodes may
continue to declare the state versions they create.

The Explicit RHS Task builder gains optional paired first-order-flux and
candidate-validation callbacks. Because the fallback contribution set and its
stage-input binding affect correctness, they are part of canonical source
declarations and plan hashing rather than opaque callback behavior.

## Mapping to Quokka physics

| Quokka physics | Proposed execution form |
| --- | --- |
| Hydro, passive-scalar, and dust transport | Explicit RHS Task with optional per-stage first-order flux correction |
| Cooling and chemistry | Local Update with thermodynamic intent |
| Dust drag and charged-dust Lorentz coupling | coupled Local Update |
| Radiation transport | explicitly advanced radiation partition |
| Radiation-matter coupling | Local Update inside an IMEX radiation stage |
| Opacity, EOS, and rate laws | templated constitutive adapters inside kernels |
| Explicit thermal conduction | deferred until refluxed explicit advances can participate in operator splitting |
| Physical viscosity | deferred until state-dependent parabolic timestep constraints have a concrete interface |
| MHD induction | later constrained Field update using edge EMFs |
| Self-gravity | later hierarchy-solver Task |
| Particle drift, deposition, creation, and feedback | later Particle Collection lifecycle |

## Migration plan

### Stage 0: accept terminology and invariants

- Review this proposal.
- Decide whether `Local Update`, `Evolution Partition`, `Level Interval`, and
  `Level Step` are the final terms.
- Amend [`CONTEXT.md`](https://github.com/BenWibking/pyquokka/blob/main/CONTEXT.md),
  [Architecture](architecture.md), and
  [ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md) only after
  acceptance.
- Decide the initial named semantic update intents.

### Stage 1: generalize bindings over current storage

- Introduce typed Field layout, persistence, evolution, and AMR policy values.
- Add allocation identity and Resource version to native bindings.
- Map all current Fields back onto the existing packed cell-state allocation.
- Preserve current execution behavior and numerical results.

Acceptance criteria:

- current 1-D and 2-D hydro tests pass;
- canonical plans are deterministic;
- checkpoint/restart remains correct under the new build identity;
- plugins remain unaware of allocation IDs and packed offsets.

### Stage 2: make hierarchy storage plan-driven

- Allocate accepted and stage versions from plan allocation bindings.
- Retain compatible cell Field packing.
- Add checkpointed face-centered Field allocation.
- Generalize initialization, level creation, remake, clear, inspection, and
  checkpoint enumeration.
- Expose read-only `LevelLayout` metadata where whole-level plugin work needs
  private AMReX scratch.

Acceptance criteria:

- multiple allocations survive regridding and restart;
- a face-centered Field has correct directional layouts at every level;
- plugin-private scratch is absent from every compiler form and checkpoint;
- existing cell-only examples remain unchanged at the Python layer.

### Stage 3: add Local Updates

- Add the Local Update contract and callback views (cell-local by construction,
  no `.timestep()` hook).
- Add private candidate initialization, status reduction, and publication.
- Add `CoupledStateReplacement` as the first named semantic update intent
  (deferring `ThermodynamicChange` until `EnergyFamily` is specified).
- Add a post-`explicit_advance` `apply_local_updates` slot in
  `ScheduleBuilder::subcycled_amr` so Stage 3 can run Local Updates before
  symmetric splitting arrives in Stage 7.
- Add the Level Step commit instruction and Level Step rollback.
- Do not add retry policy beyond rollback in this stage.

Acceptance criteria:

- a stiff scalar local solve produces the expected solution;
- two coupled Fields publish atomically;
- injected failure rolls the level back to its last committed state on every
  rank, leaving accepted state, flux registers, level time, and step counters
  unchanged, including when the failing Local Update follows a successful
  explicit advance in the same Level Step;
- undeclared writes and incompatible Field sets fail compilation.

### Stage 4: add subdivided retry

- Add the typed retry policy to the temporal program and plan hash.
- Add the Level Interval retry loop, progress-unit accounting, Level Step
  commit, and the Level Step start version.
- Make flux accumulation time-integrated per Level Step.
- Report the Level Step durations used in each Level Interval through
  diagnostics, and write the diagnostic plotfile on exhaustion.

Acceptance criteria:

- on a single level, a rejection injected in the first Level Step yields the
  same result as two consecutive unretried steps of half the timestep;
- a rejection injected in the second of two half-length Level Steps leaves
  the first half committed and never re-executed, verified by invocation
  count, and completes the interval with two quarter-length Level Steps;
- register contributions from committed Level Steps persist through a later
  rejection, and reflux matches the equivalent sequence of separate steps;
- a fine level that halved its Level Step leaves its parent's versions,
  registers, and coarse-fine interpolation unchanged from an unretried
  interval;
- level time, step counter, and interval-start version are unchanged until
  the Level Interval commits;
- Level Step start times are computed from the unit count and land exactly on
  the Level Interval endpoint;
- an exhausted retry policy writes the diagnostic plotfile and terminates with
  the level, retry level, and rejecting Task reported;
- changing the retry policy changes the canonical plan hash, and a checkpoint
  written after a retried coarse step restarts identically.

### Stage 5: introduce Evolution Partitions

- Assign all existing Explicit RHS Tasks to one default partition.
- Make Forward Euler and SSP-RK2 advance a selected partition.
- Bind stage versions per partition rather than for the universal packed state.
- Reject evolved Fields without exactly one temporal owner.

Acceptance criteria:

- current explicit results remain equivalent;
- one partition can advance without modifying Fields owned by another;
- coupled Local Updates are rejected outside a declared coupled stage.

### Stage 6: add per-stage first-order flux correction

- Extend the Explicit RHS Task Interface with paired first-order flux and
  candidate-validation callbacks.
- Represent primary fluxes, fallback fluxes, repair masks, and their
  stage-input bindings in the Execution Plan without making them checkpointed
  Fields.
- Add one runtime-owned, stage-local repair pass before stage publication and
  flux-register accumulation.
- Bind every fallback flux invocation to the input of the stage it repairs,
  for every explicit method.
- Add integer repair masks with one ghost cell, their ghost synchronization,
  and rank consensus to the stage evaluation instruction.
- Keep the repair pass free of timestep subdivision; a rejected stage hands
  off to the Stage 4 retry loop through Level Step rollback.

Acceptance criteria:

- a Forward Euler stage replaces all faces adjacent to an invalid cell and
  publishes the repaired candidate;
- SSP-RK2 final-stage repair replaces only the stage-2 flux, evaluated from
  the stage-2 input, and leaves the accumulated stage-1 weighted flux
  unchanged;
- a cell flagged on one side of a box, rank, or periodic boundary produces
  identical repaired fluxes on the duplicated face in both boxes;
- a stage in which no rank flags a cell never invokes a fallback flux
  callback;
- a repaired stage contributes exactly its accepted weighted flux to AMR flux
  registers;
- incomplete or shape-incompatible fallback sets, including a repair closure
  containing an additive Task without fallback fluxes, fail compilation;
- a candidate that remains invalid after repair rejects the stage, rolls back
  the Level Step, and continues with a halved Level Step when the policy
  allows one.

### Stage 7: add symmetric splitting

- Add explicit ordered Local Update selections.
- Expand forward and reverse half-step order deterministically.
- Validate order through plan inspection.
- Port one real local operator, preferably optically thin cooling or dust drag.

Acceptance criteria:

- a split manufactured problem demonstrates second-order convergence;
- reversing component registration order does not change the plan;
- changing the declared split order does change the canonical plan hash.

### Stage 8: add nested subcycling and explicit-implicit stages

- Add deterministic runtime subcycle loops.
- Add a temporal method that interleaves explicit partition stages and Local
  Updates.
- Verify exact synchronization with the parent interval.
- Exercise the design first with a reduced radiation-matter model.

Acceptance criteria:

- child substeps land exactly on the parent endpoint;
- timestep selection is rank-consistent;
- explicit and implicit coefficients are visible in the Execution Plan;
- failure inside a nested subcycle loop rolls back the whole Level Step for
  every partition without exposing partial state;
- synchronized checkpoint behavior remains unchanged.

### Stage 9: physics vertical slices

After the architecture passes the reduced tests, add focused Quokka-derived
vertical slices:

1. hydro transport with per-stage first-order flux correction and subdivided
   retry on a strong-shock problem that rejects at the default timestep;
2. cooling or dust drag as a Local Update;
3. radiation transport with nested subcycling;
4. radiation-matter coupling with an opacity constitutive adapter;
5. face-centered magnetic Field storage before constrained-transport update;
6. later, hierarchy gravity and Particle Collection execution forms.

Each slice must test through the public source interface and Execution Plan,
not through private allocation details.

## Validation strategy

### Compiler contract tests

- conflicting Field schemas;
- invalid layouts or AMR policies;
- missing or duplicate temporal ownership;
- Local Update authority violations;
- cross-partition updates outside a coupled stage;
- nondeterministic or incomplete Local Update ordering;
- incomplete or incompatible first-order fallback flux declarations and
  additive repair closures;
- fallback invocations bound to any version other than the input of the stage
  they repair, checked by plan inspection;
- incompatible allocation packing;
- a retry policy with a negative retry count, and a Level Step start version
  allocated when retry is disabled;
- canonical round-trip and plan hashing.

### Runtime tests

- packed cell Fields and separate face Fields;
- stage-version isolation;
- candidate publication and rejection;
- repair-closure mask isolation and adjacent-face replacement;
- repair-mask ghost synchronization across box, rank, and periodic boundaries,
  with repaired fluxes agreeing on duplicated faces;
- repaired weighted-flux accumulation into AMR flux registers, with earlier
  stage contributions unchanged;
- MPI consensus when a candidate remains invalid after correction;
- MPI consensus on Local Update failure;
- Level Step rollback at a fine level after a committed first substep, leaving
  the parent's working version and registers intact;
- register accumulation deferred to Level Step commit, with reflux results
  unchanged from the current final-stage accumulation;
- retry after an injected rejection in the first, a middle, and the last Level
  Step of a Level Interval, each rolling back only the rejected Level Step and
  preserving committed Level Steps and their register contributions;
- rank-consistent retry levels when only one rank's cells reject;
- an exhausted retry policy terminating without partial publication;
- Field-specific regrid and checkpoint behavior;
- nested subcycle endpoint synchronization;
- contribution isolation and existing reflux behavior.

### Numerical tests

- existing advection and hydro convergence tests;
- Forward Euler and SSP-RK2 positivity tests that exercise first-order flux
  correction;
- a stiff scalar local solve;
- single-level equivalence of one Level Interval with halved Level Steps and
  the corresponding sequence of smaller unretried steps;
- a symmetric-split manufactured system;
- a two-clock explicit model;
- a reduced explicit-implicit radiation-matter system;
- dimension-specific 1-D and 2-D builds throughout migration.

Production GPU validation is separate from CPU/native correctness validation.
Constitutive adapters must receive focused device-compilation and GPU execution
tests when a suitable backend is available.

## Open review questions

1. Are `Local Update`, `Evolution Partition`, `Level Interval`, and
   `Level Step` the right domain terms?
2. Should ordered Local Updates be selected by the Python compile request or
   entirely by a compiled temporal component?
3. Is a read-only `LevelLayout` sufficient for all plugin-private whole-level
   scratch, or does a real operator need another piece of non-state metadata?
4. Should runtime-only authoritative Fields be supported initially, or deferred
   until the hierarchy-gravity design provides a concrete adapter?
5. Is source interface v1 still explicitly unreleased, allowing this migration
   to replace its current declarations in place?
