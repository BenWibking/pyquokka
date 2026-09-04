# Heterogeneous physics execution

Status: proposal for review

This document proposes the next architecture step for PyQuokka's native
physics execution. It is not an accepted contract and does not describe the
current source interface. Accepted behavior remains documented in
`architecture.md` and ADR 0001.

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
  Tasks without transferring ownership of stage updates to plugins.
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
- Forward-progress timestep retries, including subdivision of a failed advance
  into smaller substeps, are deferred. A failed first-order flux correction may
  reject the stage, but the initial runtime does not retry it with a smaller
  timestep.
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

Two terms in this document are provisional. If this design is accepted, they
should be added to `CONTEXT.md` and used consistently in the implementation.

**Local Update**:
A finite-time, cell-local transformation of a declared set of evolved Fields.
A Local Update may use a closed-form or iterative method and may fail. It is
not an explicit rate and is not a Local Source.

**Evolution Partition**:
A declared set of evolved Fields and physics Tasks that share a clock and a
temporal method. A partition is a scheduling concept, not a physical storage
bundle.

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
| Runtime stage or candidate version | `AmrHierarchy` | yes | no |
| Primary or fallback Transport Flux contribution | current runtime invocation | yes | no |
| Local Source contribution | current runtime invocation | yes | no |
| First-order repair mask | current runtime stage | yes | no |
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

- `ValueType`: initially `real64`; integer plan-visible storage should be added
  only with a concrete consumer;
- `Layout`: cell and directional face;
- `Persistence`: checkpointed or runtime-only;
- `Evolution`: conserved or constrained;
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

- accepted state;
- step-start state;
- stage input;
- private stage candidate.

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
- first-order flux correction is optional and applies only to Transport Flux
  contributions.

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

The runtime owns the repair algorithm:

1. evaluate the primary Transport Flux contributions;
2. construct a private provisional stage candidate;
3. invoke each repair-capable Task's validator with read-only access to its
   declared candidate Fields;
4. form one cell-centered mask per compiler-derived repair closure and their
   union for stage admissibility;
5. for each closure, replace every member Task's primary flux on every face
   adjacent to a cell in the closure mask with its corresponding first-order
   flux;
6. reconstruct the candidate from the original stage inputs using the repaired
   fluxes, rather than incrementally modifying the invalid candidate;
7. invoke the validators again and publish only if the repaired candidate is
   admissible.

A validator reports admissibility; it does not modify the candidate or select
faces itself. Repair masks and fallback Transport Flux contributions are
runtime-owned, plan-visible stage artifacts because the generic runtime must
identify them for replacement and flux-register accounting. They are not
Fields and are never checkpointed.

If the repaired candidate remains invalid, the stage fails. The initial design
does not subdivide the timestep or retry the advance.

### Local Update Task

A Local Update Task is a finite-time transformation, not an explicit rate:

```cpp
component.task(
    Task::local_update("DustDrag")
        .reads({gas_momentum, dust_momentum, magnetic_field})
        .updates({gas_momentum, dust_momentum, total_energy})
        .footprint(0, 0)
        .attempt(dust_drag_update));
```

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
6. publish the candidate on success or discard it on failure.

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
`rejected` leaves accepted state unchanged and terminates the current advance;
it does not request an automatic timestep retry in the initial design.

### Semantic update intent

An unrestricted `updates()` list can permit physically inconsistent changes,
especially to momentum and total/internal energy. Before implementing Local
Updates, the design should select the smallest set of named update intents
needed by real operators. Likely candidates are:

- `ThermodynamicChange`, which routes protected thermodynamic quantities
  through the selected EOS;
- `CoupledStateReplacement`, which atomically replaces a declared coupled set;
- later, `MechanicalSourceUpdate`, which couples momentum change to work.

These intents should constrain the runtime commit implementation. They should
not prescribe the nonlinear algorithm inside the plugin.

## Evolution Partitions

An Evolution Partition groups Fields and Tasks by clock and temporal method.
It does not determine physical packing.

A coupled radiation-hydrodynamics simulation might declare:

- a `matter` partition containing hydro, passive scalars, dust transport, and
  matter-side Local Updates;
- a `radiation` partition containing radiation moments and radiation-matter
  coupling.

Every evolved Field belongs to exactly one partition. A Task declares the
partition whose stage or candidate state it reads. A Task that updates Fields
from more than one partition is admitted only within a temporal method that
explicitly couples those partitions.

The compiler enforces:

- each evolved Field has exactly one temporal owner;
- each explicit Task has exactly one stage-state binding;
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
```

### Explicit advance

`explicit_advance` expands an explicit tableau into stage instructions. Each
stage:

1. binds the step-start and stage-input versions;
2. fills required ghosts;
3. invokes every Explicit RHS Task in the partition using private primary and,
   when declared, fallback contributions;
4. reduces the primary contributions;
5. applies the affine stage update to a private provisional candidate;
6. validates and, when necessary, performs one first-order flux-correction
   pass from the original stage inputs;
7. accumulates the accepted, possibly repaired, tableau-weighted Transport
   Flux;
8. publishes the admissible stage candidate.

Forward Euler and SSP-RK2 remain expressible through the current coefficient
model.

The explicit method, not the physics Task, specifies the provenance and affine
weights of the flux artifact to repair. For Forward Euler, the fallback flux is
evaluated from the stage input. For SSP-RK2 stage 1, it is evaluated from the
step-start state. For the final SSP-RK2 candidate, the high-order artifact is
the Runge-Kutta-weighted average of both stage fluxes, while the replacement is
a first-order full-step flux evaluated from the step-start state. It is not a
fallback flux evaluated from the stage-2 input. These source versions and
weights are explicit Execution Plan data.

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

1. evaluates all timestep constraints attached to the child partition;
2. performs the required MPI reduction;
3. chooses a deterministic positive integer number of substeps;
4. adjusts the child timestep to land exactly on the parent endpoint;
5. executes the child body for that number of substeps;
6. verifies synchronization before leaving the loop.

The loop definition is part of the plan hash. The selected iteration count is
per-step execution state. Because checkpoints remain restricted to
synchronized coarse-step nodes, partial-loop restart is not initially
required.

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
- evaluate an explicit partition stage;
- apply a Local Update transaction;
- begin/end a deterministic subcycle loop;
- commit a fine substep;
- reflux selected conserved Fields;
- synchronize constrained Fields using their AMR policy;
- average down selected Fields;
- diagnostics, steering, optional checkpoint, and coarse-step commit.

The runtime instruction set should remain closed and generic. A plugin cannot
register an arbitrary instruction implementation.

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
Flux to flux registers.

Local Update Tasks write a private candidate. The runtime publishes it only
after local completion, device synchronization required for status, and MPI
consensus.

On a rejected Local Update or Explicit RHS stage, the enclosing temporal
attempt discards all candidate versions and conservation-register contributions
produced since its accepted-state checkpoint. The initial runtime then reports
that the advance failed; choosing smaller substeps and making forward progress
are deferred to a later retry-policy design.

First-order flux correction is not a timestep retry. It is one bounded repair
pass inside an Explicit RHS stage, using fallback flux provenance fixed by the
explicit method. If the repaired candidate fails validation, the stage is
rejected without another repair pass or timestep subdivision.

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
provenance affect correctness, they are part of canonical source declarations
and plan hashing rather than opaque callback behavior.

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
- Decide whether `Local Update` and `Evolution Partition` are the final terms.
- Amend `CONTEXT.md`, `architecture.md`, and ADR 0001 only after acceptance.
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

- Add the Local Update contract and callback views.
- Add private candidate initialization, status reduction, and publication.
- Add the first named semantic update intent.
- Do not add retry policy beyond clean candidate rejection in this stage.

Acceptance criteria:

- a stiff scalar local solve produces the expected solution;
- two coupled Fields publish atomically;
- injected failure leaves accepted state unchanged on every rank;
- undeclared writes and incompatible Field sets fail compilation.

### Stage 4: introduce Evolution Partitions

- Assign all existing Explicit RHS Tasks to one default partition.
- Make Forward Euler and SSP-RK2 advance a selected partition.
- Bind stage versions per partition rather than for the universal packed state.
- Reject evolved Fields without exactly one temporal owner.

Acceptance criteria:

- current explicit results remain equivalent;
- one partition can advance without modifying Fields owned by another;
- coupled Local Updates are rejected outside a declared coupled stage.

### Stage 5: add per-stage first-order flux correction

- Extend the Explicit RHS Task Interface with paired first-order flux and
  candidate-validation callbacks.
- Represent primary fluxes, fallback fluxes, repair masks, and their provenance
  in the Execution Plan without making them checkpointed Fields.
- Add one runtime-owned repair pass before stage publication and flux-register
  accumulation.
- Encode Forward Euler and SSP-RK2 repair provenance in their explicit-method
  lowering.
- Do not add timestep subdivision or forward-progress retries.

Acceptance criteria:

- a Forward Euler stage replaces all faces adjacent to an invalid cell and
  publishes the repaired candidate;
- SSP-RK2 final-stage repair uses a first-order full-step flux evaluated from
  the step-start state, not from the stage-2 input;
- a repaired stage contributes exactly its accepted weighted flux to AMR flux
  registers;
- incomplete or shape-incompatible fallback sets, including a repair closure
  containing an additive Task without fallback fluxes, fail compilation;
- a candidate that remains invalid after repair fails without retrying at a
  smaller timestep.

### Stage 6: add symmetric splitting

- Add explicit ordered Local Update selections.
- Expand forward and reverse half-step order deterministically.
- Validate order through plan inspection.
- Port one real local operator, preferably optically thin cooling or dust drag.

Acceptance criteria:

- a split manufactured problem demonstrates second-order convergence;
- reversing component registration order does not change the plan;
- changing the declared split order does change the canonical plan hash.

### Stage 7: add nested subcycling and explicit-implicit stages

- Add deterministic runtime subcycle loops.
- Add a temporal method that interleaves explicit partition stages and Local
  Updates.
- Verify exact synchronization with the parent interval.
- Exercise the design first with a reduced radiation-matter model.

Acceptance criteria:

- child substeps land exactly on the parent endpoint;
- timestep selection is rank-consistent;
- explicit and implicit coefficients are visible in the Execution Plan;
- failure rejects the enclosing candidate without exposing partial state;
- synchronized checkpoint behavior remains unchanged.

### Stage 8: physics vertical slices

After the architecture passes the reduced tests, add focused Quokka-derived
vertical slices:

1. hydro transport with per-stage first-order flux correction;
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
- invalid fallback provenance for the selected explicit method;
- incompatible allocation packing;
- canonical round-trip and plan hashing.

### Runtime tests

- packed cell Fields and separate face Fields;
- stage-version isolation;
- candidate publication and rejection;
- repair-closure mask isolation and adjacent-face replacement;
- repaired weighted-flux accumulation into AMR flux registers;
- MPI consensus when a candidate remains invalid after correction;
- MPI consensus on Local Update failure;
- Field-specific regrid and checkpoint behavior;
- nested subcycle endpoint synchronization;
- contribution isolation and existing reflux behavior.

### Numerical tests

- existing advection and hydro convergence tests;
- Forward Euler and SSP-RK2 positivity tests that exercise first-order flux
  correction;
- a stiff scalar local solve;
- a symmetric-split manufactured system;
- a two-clock explicit model;
- a reduced explicit-implicit radiation-matter system;
- dimension-specific 1-D and 2-D builds throughout migration.

Production GPU validation is separate from CPU/native correctness validation.
Constitutive adapters must receive focused device-compilation and GPU execution
tests when a suitable backend is available.

## Open review questions

1. Are `Local Update` and `Evolution Partition` the right domain terms?
2. Which semantic update intent should be implemented first:
   `ThermodynamicChange` or `CoupledStateReplacement`?
3. Should ordered Local Updates be selected by the Python compile request or
   entirely by a compiled temporal component?
4. Is a read-only `LevelLayout` sufficient for all plugin-private whole-level
   scratch, or does a real operator need another piece of non-state metadata?
5. Should runtime-only authoritative Fields be supported initially, or deferred
   until the hierarchy-gravity design provides a concrete adapter?
6. Is source interface v1 still explicitly unreleased, allowing this migration
   to replace its current declarations in place?
