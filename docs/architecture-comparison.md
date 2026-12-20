# Comparison with Quokka, Uintah, and Parthenon

PyQuokka shares ideas and infrastructure with Quokka, Uintah, and Parthenon, but
its primary abstraction is different. It treats a simulation as a set of typed
physics declarations that a native compiler lowers into a deterministic AMR
**Execution Plan**. The C++ runtime then owns that plan, the distributed mesh
state, and the AMR lifecycle. Python selects a case and supplies leaf callbacks;
it is not the simulation driver.

This page compares high-level design rather than physics coverage, performance,
or production readiness. It describes the implemented PyQuokka architecture in
[Architecture](architecture.md), not the unaccepted
[Design Proposals](developer/proposals.md).

## At a glance

| Design question | PyQuokka | Quokka | Uintah | Parthenon |
| --- | --- | --- | --- | --- |
| What is it? | A typed physics-graph compiler and an opinionated AMReX runtime | An astrophysical radiation-(magneto)hydrodynamics application built on AMReX | A general component and task-scheduling framework for structured-grid and particle multiphysics | An AMR application framework built around packages, mesh data, Kokkos kernels, and application-defined drivers |
| How is an application assembled? | Python selects C++ source components from a catalog and submits one typed compile request | A C++ `problem_t` specializes traits and hooks, producing a problem-specific executable | Components register tasks and their data dependencies with a scheduler | Compiled packages register fields, parameters, and hooks; the downstream application supplies a driver and task collections |
| What describes data? | A `Field` combines stable Semantic Type identity with storage schema; `Resource`s identify versions and contribution kinds | Physics traits determine a compile-time packed component layout and indices in AMReX state arrays | A named `VarLabel` identifies a typed variable stored in a `DataWarehouse` | Named variables carry `Metadata` and are collected in `MeshBlockData` or `MeshData` |
| How is work ordered? | The compiler validates declared Resource effects and emits one authoritative Execution Plan | The order is expressed directly in the C++ simulation and integrator control flow | The scheduler derives a detailed distributed task graph from `requires`, `computes`, and `modifies` dependencies | The application explicitly connects tasks with `TaskID` dependencies inside ordered task regions |
| Who owns time integration and AMR policy? | The generic native runtime; integrators describe stage algebra without naming physics | Quokka's `AMRSimulation` and `QuokkaSimulation` control flow | Framework schedulers and simulation components cooperate through task graphs and data warehouses | The downstream driver chooses the timestep/stage program using framework-provided driver bases and AMR machinery |
| Extension boundary | Versioned C++ source interface compiled into the same native extension; no dynamic plugin ABI | C++ templates, traits, specializations, and problem hooks compiled into the executable | Framework components connected through Uintah ports and scheduler contracts | C++ packages and callbacks compiled into the downstream application |

The shortest summary is:

- **Quokka specializes a simulation class.**
- **Uintah schedules declared data dependencies.**
- **Parthenon supplies mechanisms from which an application builds a driver.**
- **PyQuokka compiles semantic physics declarations into a constrained runtime program.**

## PyQuokka and Quokka

Both codes use AMReX and keep distributed mesh data and numerical kernels in
C++. Their difference is primarily how physics becomes a runnable program.

Quokka is a concrete astrophysical application. A problem defines a
`problem_t`, specializes `Physics_Traits<problem_t>` and related traits, and
implements selected `QuokkaSimulation<problem_t>` hooks. Those compile-time
choices determine the packed state layout, enabled physics, and much of the
coupling logic. The timestep program is readable as direct control flow in
`AMRSimulation` and `QuokkaSimulation`: hydro, radiation, source updates,
particles, reflux, and other operations are called in an order encoded by the
application.

PyQuokka moves that composition one level earlier. A source component declares
Fields, Tasks, parameters, capabilities, and Resource effects. The native
compiler resolves those declarations into a Semantic Graph, a Resolved Graph,
and finally an Execution Plan. `RunSession` interprets the plan and owns stage
creation, timestep selection, subcycling, `FillPatch`, reflux, average-down,
regridding, diagnostics, and checkpoint ordering.

The declaration of PyQuokka's Euler operator makes that boundary concrete. The
component describes the meaning of its state and the effects of its Task, but
does not update authoritative state or call AMR operations itself (abridged
from [`plugins/hydro_euler.cpp`](https://github.com/BenWibking/pyquokka/blob/main/plugins/hydro_euler.cpp)):

```cpp
Field density("org.pyquokka.hydro.mass_density.cell_average@1");
density.dimensions(DimensionSpec::mass_density())
    .centering(Centering::cell, Sampling::cell_average)
    .persistence(Persistence::checkpointed)
    .evolution(Evolution::conserved);
Field momentum("org.pyquokka.hydro.momentum_density.cell_average@1");
Field total_energy("org.pyquokka.hydro.total_energy_density.cell_average@1");

constexpr Stencil hydro_stencil = isotropic_stencil(reconstruction_ghost_cells);
component.field(density)
    .field(momentum)
    .field(total_energy)
    .provides({Capability::dt_constraint(density),
               Capability::flux(density), Capability::flux(momentum),
               Capability::flux(total_energy)})
    .task(typed_task("EulerHllcFlux")
              .method_of_lines()
              .scope(Scope::level)
              .reads<HydroViews>(
                  read_field<Density, hydro_stencil>(density),
                  read_field<Momentum, hydro_stencil>(momentum),
                  read_field<TotalEnergy, hydro_stencil>(total_energy))
              .contributes_flux<HydroFluxes>(
                  flux_field<Density>(density), flux_field<Momentum>(momentum),
                  flux_field<TotalEnergy>(total_energy))
              .timestep([gamma, cfl](TaskContext const &context,
                                     ParameterLookup const &params,
                                     HydroViews const &views) {
                return dt_constraint(context, params, views, gamma, cfl);
              })
              .evaluate_rhs([gamma, cfl](TaskContext const &context,
                                         ParameterLookup const &params,
                                         HydroViews const &views,
                                         HydroFluxes const &fluxes) {
                return evaluate_rhs(context, params, views, fluxes, gamma, cfl);
              })
              .build());
```

Quokka instead specializes a problem type and expresses the AMR timestep as
ordinary application control flow (abridged from `testHydroContact.cpp` and
`simulation.hpp` in Quokka):

```cpp
struct ContactProblem {};

template <> struct Physics_Traits<ContactProblem> : DefaultPhysicsTraits {
  static constexpr bool is_hydro_enabled = true;
  static constexpr int numPassiveScalars = numMassScalars + 2;
};

template <typename problem_t>
void AMRSimulation<problem_t>::timeStepWithSubcycling(
    int lev, amrex::Real time, int iteration) {
  advanceSingleTimestepAtLevel(lev, time, dt_[lev], nsubsteps[lev]);
  if (lev < finest_level) {
    for (int i = 1; i <= nsubsteps[lev + 1]; ++i)
      timeStepWithSubcycling(lev + 1,
                             time + (i - 1) * dt_[lev + 1], i);
    flux_reg_[lev + 1]->Reflux(state_new_cc_[lev], /* ... */);
    AverageDownTo(lev);
  }
}
```

The first snippet is a declaration for a compiler to validate and bind. The
second is already the specialized program: its traits select physics and its
function body decides when advance, recursion, reflux, and average-down occur.

This has several consequences:

- In Quokka, adding a physics option commonly extends compile-time traits,
  packed indices, and the simulation's control flow. In PyQuokka, the intended
  extension point is a component declaration plus kernels, while the compiler
  and runtime retain control of storage and execution policy.
- Quokka's `problem_t` produces a strongly specialized executable. PyQuokka
  also compiles all executable physics, but a built wheel selects among its
  compiled components by stable component ID at case-description time.
- Quokka's state layout is an implementation-level packed array contract.
  PyQuokka gives each Field a stable Semantic Type independent of its eventual
  packed allocation and exposes only resolved, callback-scoped views to kernels.
- Quokka can encode sophisticated, physics-specific algorithms directly in
  its driver. PyQuokka intentionally accepts less freedom at that seam so it
  can validate composition, inspect the resulting Execution Plan, and verify
  restart compatibility.

PyQuokka is therefore not “Quokka controlled from Python.” It is an experiment
in replacing a template-specialized multiphysics driver with a typed compiler
boundary while retaining native AMReX execution.

## PyQuokka and Uintah

Uintah is the closest conceptual relative in its use of declarative task
effects. A Uintah task states which variables it `requires`, `computes`, or
`modifies`, including the relevant old or new `DataWarehouse`, patch/material
domain, and ghost-cell requirements. The scheduler expands those declarations
into detailed tasks, communication dependencies, and work assignments. This
lets separately developed components delegate much of parallel scheduling and
data movement to the framework.

A typical Uintah component registers a callback and annotates its data access
before handing the task to the scheduler (abridged from
`src/CCA/Components/Examples/Burger.cc`):

```cpp
Task *task = scinew Task("Burger::timeAdvance",
                         this, &Burger::timeAdvance);

task->requiresVar(Task::OldDW, u_label, Ghost::AroundNodes, 1);
task->requiresVar(Task::OldDW, getDelTLabel());
task->computesVar(u_label);

sched->addTask(task, level->eachPatch(),
               m_materialManager->allMaterials());
```

Here `OldDW` versus the computed value in `NewDW`, the one-node ghost region,
and the patch/material domain give the scheduler the information from which it
can derive dependencies and data movement. The declarations intentionally say
nothing about whether `u_label` represents conserved transport or a local
physical source.

PyQuokka borrows the principle that data access should be explicit, but narrows
and strengthens the vocabulary for finite-volume AMR:

- A PyQuokka `Field` couples storage schema to a stable Semantic Type; a Uintah
  `VarLabel` primarily couples a global name to a variable type description.
- PyQuokka `Resource`s distinguish accepted state, stage versions, Transport
  Fluxes, and Local Sources. Uintah commonly distinguishes versions through
  `OldDW` and `NewDW` plus separate labels for intermediate state.
- PyQuokka separates face-centered Transport Flux contributions from
  cell-centered Local Sources in the type of effect. This ensures only
  transport enters AMR flux registers. General `computes`/`modifies`
  declarations do not by themselves encode that physical distinction.
- PyQuokka's compiler emits explicit AMR lifecycle operations and the native
  runtime traverses them deterministically. Uintah's scheduler is a more
  general ready-task system that derives communication and execution from a
  distributed task graph.

The tradeoff is scope. Uintah is designed to schedule heterogeneous structured
grid and particle algorithms with flexible component coupling and runtime
resource decisions. PyQuokka's execution language is much smaller and more
opinionated. In return, it can make domain-specific statements such as “this
operator contributes a refluxed flux but cannot create next state” part of
plan validation.

## PyQuokka and Parthenon

Parthenon and PyQuokka both separate reusable physics declarations from mesh
infrastructure, but they place responsibility for composing execution on
opposite sides of the application/framework boundary.

A Parthenon package uses a `StateDescriptor` to register named fields,
`Metadata`, parameters, and callbacks. State is organized per mesh block and
across collections of blocks through `MeshBlockData` and `MeshData`. A
downstream application derives a driver and builds `TaskCollection`s. Within a
collection, ordered `TaskRegion`s provide synchronization boundaries, while
tasks inside each region are connected explicitly through `TaskID`
dependencies. This makes driver structure and task granularity application
choices.

The field registration idiom attaches storage and behavior flags to an
application-chosen name (abridged from Parthenon's advection example):

```cpp
Metadata m({Metadata::Cell, Metadata::Independent,
            Metadata::WithFluxes, Metadata::FillGhost},
           std::vector<int>{vec_size}, advected_labels);
pkg->AddField("advected", m);
```

The downstream driver then spells out the execution graph. Combining
`TaskID`s with `|` creates a join dependency; the surrounding `TaskRegion`
provides the synchronization structure (abridged from the particle-tracers
example):

```cpp
TaskRegion &region = tasks.AddRegion(num_partitions);
auto &list = region[partition];

auto calc_flux = list.AddTask(none, CalculateFluxes, u0.get());
auto recv_flux = list.AddTask(none, ReceiveFluxCorrections, u0);
auto set_flux = list.AddTask(calc_flux | recv_flux,
                             SetFluxCorrections, u0);
auto update = list.AddTask(calc_flux | set_flux,
                           UpdateWithFluxDivergence<MeshData<Real>>,
                           u0.get(), u1.get(), g0, g1, beta_dt);
```

The package declares what a field is to Parthenon's data system, while the
application driver chooses these particular task nodes and edges. PyQuokka's
corresponding outer edges are emitted by its compiler and are not available to
an operator component as an application-programming surface.

In PyQuokka, plugins do not construct the outer timestep driver. Components
declare what their Tasks consume or contribute, and an integrator declares
generic stage algebra. The compiler binds them, and `RunSession` inserts and
orders the AMR lifecycle operations. The component cannot independently choose
to update authoritative state, perform reflux, or checkpoint midway through an
unsynchronized subcycle.

The state models also emphasize different concerns:

- Parthenon `Metadata` is a rich set of storage and behavior flags used to
  select and organize variables, including sparse variables. PyQuokka starts
  from a stable Semantic Type identity and represents each version or effect as
  a Resource before binding it to AMReX storage.
- Parthenon exposes mesh-block and mesh-wide data containers as primary
  application interfaces. PyQuokka keeps `MultiFab`s authoritative inside
  `AmrHierarchy` and gives a kernel only the declared views valid for that
  invocation.
- Parthenon's task graph is explicitly assembled by application code and can
  contain iterative or cyclic sublists. PyQuokka's current plan language is
  deliberately constrained to its supported explicit Method-of-Lines and AMR
  program.

Parthenon offers more freedom to design an application-specific execution
model. PyQuokka spends that freedom on central validation, deterministic plan
serialization, provenance, and a uniform runtime ownership model.

## Why PyQuokka chooses the narrower design

The design is aimed at making composition errors visible before a long AMR
run. In particular, the compiler/runtime boundary provides one place to check
that:

- a component reads only declared state through typed views and stays within
  its per-axis ghost stencil (audited with NaN sentinels in debug runs);
- multiple contributions are accumulated rather than overwriting one another;
- only the runtime creates the next state for an explicit stage;
- conservative transport participates in reflux while physical sources do not;
- plan-visible Lifecycle Predicates hold before each operation, and diagnostics
  and checkpoints observe synchronized hierarchy state at a valid Hierarchy
  Epoch; and
- a restart matches the compiled components and canonical Execution Plan.

That comes with real costs. Every new execution pattern must be represented in
the source interface, compiler, Execution Plan, runtime, and checkpoint
contract. Direct driver customization is easier in Quokka or a Parthenon
application, and Uintah's general scheduler can express a broader class of
dynamically ready work. PyQuokka is betting that a smaller execution language
with stronger physics-aware contracts is the better foundation for composable
AMR physics.

## Further reading

- [Architecture](architecture.md)
- [Domain vocabulary](developer/glossary.md)
- [Quokka developer onboarding](https://quokka-astro.github.io/quokka/developer_onboarding.html)
- [Uintah project and documentation](https://uintah.utah.edu/)
- [Parthenon documentation](https://parthenon-hpc-lab.github.io/parthenon/)
