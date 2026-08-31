# Prototype Plan: PyQuokka Graph Compiler and Federated Plugin Runtime

> **Superseded architecture:** this historical prototype plan describes the
> removed binary-plugin system. The implemented architecture uses compiled
> source plugins with no binary ABI. See `docs/architecture.md` and
> `docs/plugin-authoring.md` for the current design.

## 1. Purpose

This document specifies a minimal but end-to-end prototype of **PyQuokka**, a Python-configured, AMReX-based runtime for composing physics operators, time integrators, diagnostics, and initial conditions through typed semantic contracts.

The prototype is intended to answer four questions with executable evidence:

1. **Can separately packaged native plugins be installed and discovered through standard Python packaging, then loaded safely at runtime?**
2. **Can a graph compiler validate semantic contracts, infer data dependencies and ghost requirements, and construct a correct AMR-subcycled execution plan?**
3. **Can a user define the entire simulation—including the mesh, initial conditions, refinement policy, physics, integrator, diagnostics, and steering—from a Python script using pyAMReX-backed objects?**
4. **Can checkpoints prove exactly which SDK build, runtime, simulation plan, and plugin binaries produced them, and refuse an inexact restart?**

The prototype is deliberately **not** a replacement for Quokka and is deliberately **not** a general PDE graph compiler. Its purpose is to validate the architecture with the smallest credible AMR PDE.

---

## 2. Non-negotiable architectural rules

The prototype must enforce the following rules from its first working version.

### 2.1 The graph stops at explicit operator boundaries

The graph compiler operates on coarse-grained operators such as:

- fill a field's ghost region;
- execute an advection operator;
- accumulate flux-register contributions;
- reflux and average down;
- execute a diagnostic;
- take a checkpoint;
- enter a steering safe point.

The compiler does **not** represent reconstruction, individual stencil points, Riemann-solver arithmetic, or other internal kernel operations as graph nodes. Numerical kernels remain ordinary explicit C++ operations over AMReX multidimensional arrays.

### 2.2 Every kernel has one implementation

A plugin provides one authoritative implementation of each operator. It may provide declarative metadata describing that implementation—read/write sets, ghost footprints, execution scope, and semantic effects—but it may not provide both an opaque kernel and a second compiler-source representation.

There is no automatic cross-plugin kernel fusion, no JIT source path, and no duplicate fallback implementation.

### 2.3 Semantic type resources are distinct from storage

A field's semantic identity, ownership, and access permissions are independent of:

- its `MultiFab` bundle;
- its component offset;
- its time slot;
- its ghost allocation;
- its physical buffer.

The graph compiler resolves semantic resources to packed storage only after all plugins and contracts have been validated.

### 2.4 State mutation is capability-controlled

Physics operators may read semantic quantities and produce typed effects or next-state values. They may not obtain unrestricted mutable access to the packed state bundle.

For the prototype PDE, the time integrator/state owner grants the advection operator permission to create the next version of the advected scalar and to contribute its conservative face fluxes. Diagnostics receive read-only capabilities.

### 2.5 Plugin compatibility is exact, not approximate

Every native plugin used in a simulation must have been compiled against the exact same PyQuokka SDK build and public header tree as the running runtime and every other plugin.

No version range, ABI override, or “probably compatible” mode is permitted.

### 2.6 Checkpoint identity is exact

Every checkpoint records:

- the SDK build identity;
- the runtime library hash;
- the exact SHA-256 hash of every loaded native plugin DSO;
- the resolved simulation-plan hash;
- the simulation script hash;
- the steering event log.

A normal restart requires an exact match. Migration across different binaries is outside the prototype.

### 2.7 No Fortran

The prototype uses Python, C++20, pybind11/pyAMReX, and the AMReX C++ APIs only. No Fortran source, wrappers, build steps, or runtime dependencies are introduced.

---

## 3. Minimal proof problem

### 3.1 PDE

Use the one-dimensional, constant-coefficient, periodic linear advection equation

\[
\frac{\partial u}{\partial t} + a\frac{\partial u}{\partial x}=0,
\qquad x\in[0,1),
\qquad a=1.
\]

The numerical method is a first-order conservative upwind finite-volume scheme:

\[
F_{i+1/2}=a\,u_i \quad (a>0),
\]

\[
u_i^{n+1}=u_i^n-\frac{\Delta t}{\Delta x}
\left(F_{i+1/2}-F_{i-1/2}\right).
\]

Use a smooth periodic initial condition defined entirely in Python:

\[
u(x,0)=1+0.1\sin(2\pi x).
\]

At `stop_time = 1`, the exact solution is equal to the initial condition.

### 3.2 AMR configuration

The required end-to-end test uses:

- `AMREX_SPACEDIM=1`;
- periodic domain `[0,1)`;
- base grid of 64 cells;
- one fine AMR level;
- refinement ratio 2;
- time subcycling ratio 2;
- a fixed refined region tagged from Python, e.g. `0.25 <= x < 0.75`;
- one ghost cell for the upwind operator;
- refluxing and average-down at the coarse/fine synchronization point;
- no regrid after initialization in the minimum viable prototype.

A fixed hierarchy is intentional. It exercises:

- Python `AmrCore` callbacks;
- field allocation and level initialization;
- coarse/fine FillPatch;
- temporal interpolation of coarse data for the second fine substep;
- subcycled scheduling;
- flux-register accumulation;
- reflux;
- average-down;
- composite AMR diagnostics;

without introducing mesh-epoch transitions into the first prototype.

A single coarse-step-boundary regrid is a post-MVP extension, not a prerequisite for validating the plugin and graph architecture.

### 3.3 Why advection rather than the heat equation

Linear advection is only slightly more work than explicit diffusion, but it tests a much more valuable part of the design:

- conservative face fluxes;
- coarse/fine flux registers;
- reflux ordering;
- subcycled time interpolation;
- composite mass conservation.

These are central to the eventual Quokka architecture and provide strong correctness checks with one scalar field.

---

## 4. Minimum separately installable plugin set

The prototype must use exactly three functional plugin distributions. They may initially live in a `pyquokka-plugins` monorepo, but each must build an independent wheel and be independently installable.

| Distribution | Component kind | Native DSO | Purpose |
|---|---:|---:|---|
| `pyquokka-advection-upwind` | physics/operator | yes | Owns the scalar state schema, computes the CFL limit, launches flux and update kernels, contributes AMR fluxes |
| `pyquokka-integrator-forward-euler` | time integrator/coordinator | yes | Builds the recursive two-level subcycled Forward Euler graph and owns temporal state progression |
| `pyquokka-diagnostic-conserved-mass` | diagnostic | yes | Computes a composite AMR volume integral without double-counting covered coarse cells |

All three are native in the prototype so that one run validates exact SDK/header identity across multiple independent DSOs.

### 4.1 What is core runtime infrastructure, not a plugin

The SDK/runtime owns only generic infrastructure:

- AMReX initialization/finalization;
- `AmrCore` integration;
- semantic and component registries;
- field packing and state allocation;
- FillPatch and boundary filling;
- flux-register allocation and generic reflux operations;
- average-down;
- task scheduling;
- scratch-pool allocation;
- checkpoint I/O and provenance;
- steering safe points;
- plugin discovery and loading;
- generic composite reductions.

The core contains no advection equation, no integrator-specific recursive schedule, and no diagnostic-specific physical quantity.

### 4.2 Initial conditions and refinement are not plugins in the prototype

They are Python callbacks in the simulation script. This directly verifies that a user can define all problem-specific setup without compiling a “problem” executable.

---

## 5. Repository and package topology

### 5.1 `pyquokka-sdk`

Suggested top-level layout:

```text
pyquokka-sdk/
├── pyproject.toml
├── CMakeLists.txt
├── cmake/
│   ├── PyQuokkaSDKConfig.cmake.in
│   ├── ComputeHeaderTreeHash.cmake
│   └── EmitSdkIdentity.cmake
├── include/pyquokka/
│   ├── semantic_type_id.hpp
│   ├── contracts.hpp
│   ├── fields.hpp
│   ├── operator.hpp
│   ├── integrator.hpp
│   ├── diagnostic.hpp
│   ├── plugin_abi.hpp
│   ├── plugin_manifest.hpp
│   ├── execution_context.hpp
│   └── generated/sdk_build_identity.hpp
├── src/runtime/
│   ├── plugin_loader.cpp
│   ├── semantic_type_registry.cpp
│   ├── component_registry.cpp
│   ├── field_registry.cpp
│   ├── storage_planner.cpp
│   ├── execution_runtime.cpp
│   ├── checkpoint.cpp
│   └── steering.cpp
├── src/python/
│   └── pyquokka_module.cpp
├── python/pyquokka/
│   ├── __init__.py
│   ├── simulation.py
│   ├── amr_driver.py
│   ├── graph/
│   │   ├── semantic_type_ir.py
│   │   ├── resolved_ir.py
│   │   ├── execution_ir.py
│   │   ├── compiler.py
│   │   └── inspect.py
│   ├── plugins.py
│   ├── steering.py
│   ├── checkpoint.py
│   ├── initial_conditions.py
│   └── cli.py
├── tests/
└── examples/
    └── advection_amr.py
```

The wheel should contain:

- the `pyquokka` Python package;
- a Python extension such as `pyquokka._native`;
- `libpyquokka_runtime.so`;
- installed SDK headers;
- an installed CMake package with imported targets such as `PyQuokka::PluginSDK` and `PyQuokka::RuntimeABI`.

### 5.2 `pyquokka-plugins`

Suggested monorepo layout for the prototype:

```text
pyquokka-plugins/
├── packages/
│   ├── advection-upwind/
│   │   ├── pyproject.toml
│   │   ├── CMakeLists.txt
│   │   ├── src/plugin.cpp
│   │   ├── src/upwind_advection.cpp
│   │   └── python/pyquokka_advection_upwind/plugin.py
│   ├── integrator-forward-euler/
│   │   ├── pyproject.toml
│   │   ├── CMakeLists.txt
│   │   ├── src/plugin.cpp
│   │   ├── src/subcycled_forward_euler.cpp
│   │   └── python/pyquokka_integrator_forward_euler/plugin.py
│   └── diagnostic-conserved-mass/
│       ├── pyproject.toml
│       ├── CMakeLists.txt
│       ├── src/plugin.cpp
│       ├── src/conserved_mass.cpp
│       └── python/pyquokka_diagnostic_conserved_mass/plugin.py
├── tests/
└── ci/
```

Each subdirectory creates a distinct distribution and wheel. Moving any one package to its own repository must require no changes to `pyquokka-sdk`.

### 5.3 `pyquokka-cases` or user repositories

Simulation scripts should be ordinary Python files in user-controlled repositories. A case repository contains no generated C++ “problem” executable.

---

## 6. pyAMReX integration strategy

pyAMReX already exposes dimension-specific Python modules, `AmrCore` callback subclassing, AMReX containers, and zero-copy NumPy/CuPy access to `MultiFab` storage. The prototype should use those interfaces rather than create duplicate Python bindings for AMReX objects.

### 6.1 Fixed dimensionality for one process

The prototype imports:

```python
import amrex.space1d as amr
```

and builds every runtime and plugin with `AMREX_SPACEDIM=1`. The SDK build identity includes the dimension, so a 1D plugin cannot load into a 2D or 3D runtime.

### 6.2 Python `AmrCore` subclass

Implement an internal Python class:

```python
class _PyQuokkaAmrCore(amr.AmrCore):
    def make_new_level_from_scratch(self, lev, time, ba, dm): ...
    def make_new_level_from_coarse(self, lev, time, ba, dm): ...
    def remake_level(self, lev, time, ba, dm): ...
    def clear_level(self, lev): ...
    def error_est(self, lev, tags, time, ngrow): ...
```

The callbacks delegate allocation and state transfer to `libpyquokka_runtime`, while Python initial-condition and tagging callbacks receive controlled pyAMReX-backed leases.

### 6.3 Cross-extension type interoperability spike

Before building the rest of the system, verify that a second pybind11 extension built against the same AMReX and pyAMReX installation can accept and return pyAMReX `MultiFab`, `Geometry`, `BoxArray`, and `DistributionMapping` objects.

Required spike:

```python
mf = amr.MultiFab(...)
pyquokka._native.round_trip_multifab(mf)
```

The C++ function must receive an `amrex::MultiFab&` without copying.

If pybind11's global type registry is insufficient, the fallback is a small upstream-quality pyAMReX addition that exposes an opaque capsule or public inter-extension caster API. The prototype must not depend on private pointer extraction or Python object layout.

### 6.4 Python data leases

Python setup code receives scoped leases rather than raw long-lived mutable runtime objects:

```python
with context.write(field) as lease:
    for block in lease.blocks():
        array = block.to_numpy()  # CPU prototype
        ...
```

A lease records:

- semantic field ID;
- mesh epoch;
- level;
- component slice;
- access mode;
- callback lifetime.

The runtime invalidates the lease after the callback. Holding its pyAMReX view after callback return is documented as illegal and should be detected where feasible with an epoch/generation check in wrapper methods.

### 6.5 CPU first

The required prototype backend is CPU + MPI. CUDA/HIP execution is a follow-on smoke test after the architecture is correct. The API should still select NumPy or CuPy through a helper so user scripts need not be redesigned later.

---

## 7. User-facing Python simulation script

The target user experience is approximately:

```python
import math
import pyquokka as qk

sim = qk.Simulation(
    dimension=1,
    domain=qk.Domain(
        cells=64,
        lower=(0.0,),
        upper=(1.0,),
        periodic=(True,),
    ),
    amr=qk.AMR(
        max_level=1,
        refinement_ratio=2,
        subcycling=True,
        max_grid_size=32,
        regrid_interval=None,
    ),
)

advection = sim.add(
    "org.pyquokka.advection:upwind",
    velocity=(1.0,),
    cfl=0.8,
)

integrator = sim.set_integrator(
    "org.pyquokka.integrator:subcycled_forward_euler"
)

mass = sim.add_diagnostic(
    "org.pyquokka.diagnostic:conserved_mass",
    field=advection.scalar,
    every=1,
)

@sim.initial_condition(advection.scalar)
def initialize_scalar(ctx):
    xp = ctx.xp
    for block in ctx.blocks(include_ghosts=False):
        x = block.cell_centers(0)
        block.array[...] = 1.0 + 0.1 * xp.sin(2.0 * math.pi * x)

@sim.refinement_policy
def fixed_refinement(ctx):
    x = ctx.cell_centers(0)
    ctx.tag_where((x >= 0.25) & (x < 0.75))

@sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
def steer(status):
    commands = []
    if status.coarse_step == 3:
        commands.append(qk.SetParameter(advection, "cfl", 0.4))
    if status.coarse_step == 4:
        commands.append(qk.SetDiagnosticInterval(mass, every=2))
    if status.coarse_step == 5:
        commands.append(qk.RequestCheckpoint())
    return commands

sim.run(stop_time=1.0)
```

The script contains the complete problem definition. No AMReX inputs file, generated C++ problem type, or SDK source modification is required.

### 7.1 MPI execution model

For the prototype, every MPI rank executes the same Python script so that rank-local Python initial-condition and tagging callbacks are available where local `MultiFab` blocks reside.

The declarative plan is hashed on every rank. The run aborts if ranks construct different plans.

Steering decisions execute only on the I/O rank. The resulting serializable commands are broadcast and applied at the same safe point on every rank.

---

## 8. Semantic type system

### 8.1 Core identities

Use stable versioned semantic IDs, not C++ type names or field strings:

```text
org.pyquokka.test.advected_scalar.cell_average@1
org.pyquokka.test.constant_advection_velocity@1
org.pyquokka.test.advected_scalar.face_flux@1
org.pyquokka.test.conserved_mass@1
```

A runtime `SemanticType` contains at least:

```cpp
struct SemanticType {
    SemanticTypeId id;
    SchemaVersion schema_version;
    ScalarType scalar_type;
    ValueShape shape;
    Dimensions dimensions;
    Centering centering;
    Sampling sampling;
    Persistence persistence;
    ConservationRole conservation_role;
};
```

For the prototype scalar:

```text
shape: scalar
scalar_type: float64
centering: cell
sampling: cell average
persistence: checkpointed state
conservation_role: conserved
```

The scalar may be dimensionless; the important test is semantic identity and conservation role rather than unit algebra.

### 8.2 Component-level contracts

The advection component declares:

```text
owns:
    AdvectedScalar

requires:
    ConstantAdvectionVelocity

provides:
    ExplicitAdvance<AdvectedScalar>
    DtConstraint<AdvectedScalar>
    ConservativeFaceFlux<AdvectedScalar>
```

The integrator declares:

```text
requires:
    ExplicitAdvance<AdvectedScalar>
    DtConstraint<AdvectedScalar>

owns authority to:
    create temporal versions of AdvectedScalar
    commit next state
    schedule reflux and average-down
```

The mass diagnostic declares:

```text
requires:
    AdvectedScalar
    SynchronizedAMRHierarchy

access:
    read only
```

### 8.3 Operator-level task contracts

The advection operator's runtime declaration includes:

```text
reads:
    AdvectedScalar[current]

read footprint:
    one cell in each direction

creates:
    AdvectedScalar[next]

contributes:
    ConservativeFaceFlux<AdvectedScalar>

scope:
    one AMR level

side effects:
    none outside declared outputs
```

The task contract is validated as a subset of component authority.

### 8.4 No unrestricted packed-state view

A kernel receives typed resolved views:

```cpp
ReadView<AdvectedScalar> old_state;
WriteView<Next<AdvectedScalar>> new_state;
FluxRegisterSink<AdvectedScalar> flux_sink;
```

It does not receive a mutable `Array4<double>` spanning all packed components.

### 8.5 Initialization capability

Python initial-condition callbacks receive:

```text
InitializeCapability<AdvectedScalar>
```

only during level creation at the initial time. They do not receive general simulation-state mutation authority.

---

## 9. Field registry and packed storage

Even though the proof PDE has one persistent field, implement the general mechanism.

### 9.1 Field declaration phase

Plugins register semantic fields before any `MultiFab` allocation.

A `FieldSchema` contains:

```cpp
struct FieldSchema {
    SemanticTypeId semantic_type_id;
    Centering centering;
    int components;
    ScalarType scalar_type;
    Persistence persistence;
    CheckpointPolicy checkpoint_policy;
    RegridTransferId transfer_policy;
};
```

### 9.2 Storage planning

Compatible fields are packed into bundles by:

- centering;
- scalar type;
- persistence/lifetime;
- required time slots;
- allocation arena/backend.

For the prototype:

```text
Bundle: cell_state
    component 0: AdvectedScalar

Per level:
    state_old: MultiFab(cell_state, ncomp=1, nghost=1)
    state_new: MultiFab(cell_state, ncomp=1, nghost=1)
```

The field registry resolves:

```text
AdvectedScalar -> bundle cell_state, component 0
```

exactly once during graph compilation.

### 9.3 Ghost allocation

The compiler derives one ghost cell from the advection operator's declared read footprint. The semantic field itself does not permanently mean “one ghost cell”; the materialized state bundle for this execution plan has that requirement.

### 9.4 Scratch

The advection implementation may explicitly request one face-centered flux scratch object for each active level:

```text
FaceFluxScratch<AdvectedScalar>
    centering: nodal/face in 1D
    components: 1
    lifetime: within one operator launch
```

The scratch pool can reuse this allocation between levels or stages when lifetimes do not overlap.

---

## 10. Native plugin ABI and package discovery

### 10.1 Standard Python entry points

Each plugin distribution advertises a descriptor through the entry-point group:

```toml
[project.entry-points."pyquokka.plugins"]
"org.pyquokka.advection" = "pyquokka_advection_upwind.plugin:descriptor"
```

The descriptor locates the native DSO and package-level metadata. It does not duplicate component contracts or numerical formulas.

```python
def descriptor():
    return PluginDistribution(
        distribution_name="pyquokka-advection-upwind",
        library=files("pyquokka_advection_upwind") / "_native" / "libpyquokka_advection_upwind.so",
    )
```

### 10.2 One registration symbol

Each DSO exports one C symbol:

```cpp
extern "C" PYQUOKKA_EXPORT
int pyquokka_register_plugin_v1(
    pyquokka::PluginRegistryV1* registry);
```

No registration through C++ static constructors is allowed.

### 10.3 Exact SDK build identity

The SDK build generates a canonical identity containing:

```text
sdk package version
SDK git commit or source identity
SHA-256 of canonical public SDK header tree
plugin API version
AMReX version/build identity
pyAMReX version/build identity
AMREX_SPACEDIM
Real precision
particle precision
CPU/GPU backend
compiler family and version
C++ standard-library ABI identity
ABI-affecting build definitions
```

Serialize this as canonical JSON and define:

```text
SdkBuildId = SHA256(canonical_json)
```

### 10.4 Verify installed headers during plugin configuration

`find_package(PyQuokkaSDK CONFIG REQUIRED)` must:

1. locate the installed public header list;
2. recompute the canonical header-tree hash;
3. compare it with the SDK's installed identity;
4. fail configuration if the installed headers were modified or are internally inconsistent.

The plugin cannot manually provide or override the build identity.

### 10.5 Pre-`dlopen` manifest

For the Linux prototype, the SDK macro used by every plugin emits a manifest into an ELF note or dedicated read-only section such as `.note.pyquokka`.

The note includes:

```text
manifest schema
plugin ID
plugin version
SdkBuildId
header-tree SHA-256
AMReX/pyAMReX identities
backend/dimension/precision
```

The loader reads the section with `pyelftools` or a small native ELF parser before `dlopen`.

Loading is permitted only when:

```text
plugin.SdkBuildId == runtime.SdkBuildId
```

There is no warning mode and no override.

### 10.6 DSO artifact hash

After compatibility validation, compute the SHA-256 of the exact DSO bytes that will be loaded.

Rank 0 broadcasts:

```text
plugin ID
canonical path or package resource identity
DSO SHA-256
SdkBuildId
```

Every rank hashes its local file and must agree before any plugin is loaded.

### 10.7 Wheel construction

Use `scikit-build-core` to build each CMake plugin and install the DSO beside its Python descriptor package. The DSO is not required to use the CPython ABI; the Python descriptor merely locates and loads it through the runtime.

Required developer workflows:

```bash
pip install -e ./packages/advection-upwind --no-build-isolation
pip install -e ./packages/integrator-forward-euler --no-build-isolation
pip install -e ./packages/diagnostic-conserved-mass --no-build-isolation
```

For ordinary users on a supported reference platform:

```bash
pip install pyquokka-sdk
pip install pyquokka-advection-upwind
pip install pyquokka-integrator-forward-euler
pip install pyquokka-diagnostic-conserved-mass
```

The prototype need only publish or locally build Linux CPU wheels. Broader binary distribution is deferred.

---

## 11. Graph representations

The prototype needs three small, printable graph forms.

### 11.1 Semantic graph

This graph records user composition and physical meaning:

```text
AdvectedScalar owner: UpwindAdvection
ConstantVelocity provider: UpwindAdvection instance
ExplicitAdvance provider: UpwindAdvection
Integrator: SubcycledForwardEuler
Diagnostic: ConservedMass(AdvectedScalar)
```

It contains no `MultiFab` offsets and no AMR boxes.

### 11.2 Resolved operator graph

This graph records:

- resolved component providers;
- typed task read/create/contribute sets;
- field IDs and time versions;
- required ghost footprints;
- synchronization requirements;
- integrator ordering;
- safe points;
- diagnostic schedules.

Example abstract fragment:

```text
FillGhosts(U[L1, old], time=t+dt/2, width=1)
    -> UpwindAdvance(U[L1, old] -> U[L1, new], dt/2)
    -> CommitLevelState(L1)
```

### 11.3 Execution plan

The execution plan binds the resolved graph to:

- `MeshEpoch`;
- level BoxArrays and DistributionMappings;
- packed bundle/component offsets;
- concrete `MultiFab` time slots;
- flux registers;
- scratch slots;
- MPI communication plans;
- native plugin function pointers.

The execution plan is the object run by the scheduler.

---

## 12. Graph compiler passes

Implement the compiler as explicit deterministic passes. Each pass must be separately inspectable and testable.

### Pass 1: plugin discovery

- enumerate `pyquokka.plugins` entry points;
- resolve requested plugin IDs to distributions;
- reject ambiguous component providers unless fully qualified;
- locate DSO resources.

### Pass 2: binary preflight

- read each DSO manifest without loading it;
- enforce exact `SdkBuildId` equality;
- compute DSO SHA-256;
- compare across MPI ranks;
- only then call `dlopen` and registration.

### Pass 3: semantic registration

- register semantic descriptors;
- register component factories;
- reject duplicate incompatible semantic descriptors for the same ID;
- instantiate the requested components with Python-supplied parameters.

### Pass 4: component contract resolution

- verify that every `requires` contract has exactly one compatible provider;
- verify unique owners;
- verify service and field representations;
- verify that diagnostic and integrator requirements are satisfiable;
- reject direct unauthorized state mutation.

### Pass 5: initial-condition completeness

- enumerate persistent state fields;
- require one initialization provider for each field at `t=0`;
- verify that the Python callback is granted only the corresponding initialization capability.

### Pass 6: field schema freeze and packing

- freeze semantic field registration;
- group fields into packed bundles;
- assign field IDs, component offsets, and required time slots;
- generate typed resolved accessors.

### Pass 7: integrator expansion

The Forward Euler plugin expands a coarse-step template into a recursive AMR operator graph. For two levels and ratio 2:

```text
BeginCoarseStep
  ZeroFluxRegister(L0/L1)
  FillGhosts(U0_old, t)
  Advance(L0, dt, U0_old -> U0_new)

  FineSubstep 1:
    FillPatch(U1_old, t)
    Advance(L1, dt/2, U1_old -> U1_new)
    CommitFineSubstep

  FineSubstep 2:
    FillPatch(U1_old, t+dt/2, coarse=(U0_old,U0_new))
    Advance(L1, dt/2, U1_old -> U1_new)
    CommitFineSubstep

  Reflux(L0 <- L1)
  AverageDown(L1 -> L0)
  Diagnostics
  SteeringSafePoint(AFTER_COARSE_STEP)
  OptionalCheckpoint
  CommitCoarseStep
```

The integrator specifies this ordering; the graph compiler validates and binds it.

### Pass 8: dependency and validity analysis

Track logical resources such as:

```text
U[level, time-version, mesh-epoch]
GhostValidity[U, level, time-version, width]
FluxDebt[L0/L1, current coarse interval]
HierarchySynchronization
```

Insert or validate FillPatch operations whenever a task requires stronger ghost validity than currently available.

### Pass 9: ghost inference

Take the maximum required read footprint over consumers of each materialized state bundle. For the advection operator:

```text
read footprint = [-1,+1] in cell index space
required state ghost width = 1
```

The compiler should explain the derivation in inspection output.

### Pass 10: storage and scratch planning

- allocate old/new state bundles;
- allocate one interface flux register;
- allocate or pool face-flux scratch;
- assign physical buffers to logical versions where liveness permits;
- do not alias old/new coarse state while fine time interpolation still requires both.

### Pass 11: diagnostic placement

The conserved-mass diagnostic requires a synchronized hierarchy, so it may run only after reflux and average-down. Attempting to schedule it between fine substeps must fail graph validation.

### Pass 12: safe-point and checkpoint insertion

Checkpoints are permitted only after a coarse synchronization point in the prototype. Consequently no live flux-register debt or unsynchronized fine substep needs to be serialized.

### Pass 13: plan hashing

Serialize the resolved plan canonically and compute:

```text
SimulationPlanHash = SHA256(canonical_resolved_plan)
```

The hash includes selected plugin/component IDs and parameters, but excludes ephemeral addresses and rank-local paths.

---

## 13. Operator execution API

A minimal C++ operator interface could be:

```cpp
class Operator {
public:
    virtual ~Operator() = default;
    virtual void declare(OperatorContractBuilder&) const = 0;
    virtual void launch(LevelExecutionContext&) = 0;
};
```

The advection operator's single authoritative implementation may internally launch two kernels:

1. compute face fluxes;
2. update cell averages and accumulate flux-register contributions.

That is still one operator implementation. The graph compiler does not reinterpret or duplicate the stencil.

### 13.1 Resolved execution context

`LevelExecutionContext` supplies only declared resources:

```cpp
struct LevelExecutionContext {
    ReadView<AdvectedScalar> old_state();
    WriteView<Next<AdvectedScalar>> new_state();
    ScratchView<AdvectionFaceFlux> face_flux();
    FluxRegisterSink<AdvectedScalar> flux_register();
    GeometryView geometry();
    double time;
    double dt;
    int level;
};
```

The operator cannot ask for arbitrary fields not declared in its contract.

### 13.2 Timestep constraint

The advection plugin also exposes:

```text
DtConstraint = cfl * dx[level] / abs(velocity)
```

The integrator queries all registered `DtConstraint` providers and selects the minimum. Changing `cfl` through steering changes a runtime parameter and does not rebuild kernels or repack state.

---

## 14. AMR runtime behavior

### 14.1 Level allocation

`make_new_level_from_scratch`:

1. allocates packed old/new bundles for the level;
2. creates a level initialization context;
3. invokes every required Python initial-condition callback;
4. fills periodic boundaries as needed;
5. marks valid-state and ghost certificates.

### 14.2 Initial fine level

For the initial hierarchy, call Python analytic initial conditions independently on each level. This directly verifies Python initialization on AMR levels and avoids conflating the first test with interpolation accuracy.

A separate unit test should exercise `make_new_level_from_coarse` using conservative interpolation.

### 14.3 Fine FillPatch

The first fine substep uses fine old data at the coarse-step start time. The second fine substep may require coarse temporal interpolation between coarse old and coarse new data. The graph explicitly retains both coarse versions until the fine level catches up.

### 14.4 Flux register

The runtime creates one generic flux register for the coarse/fine interface and the advected scalar's component range.

The integrator schedules:

- zero at coarse-step start;
- coarse contribution during the coarse advance;
- fine contribution during each fine substep;
- reflux after the fine level reaches the coarse new time.

### 14.5 Average-down

After reflux, average fine valid cells onto covered coarse valid cells. Only then mark the hierarchy synchronized and permit composite diagnostics/checkpointing.

### 14.6 No initial support for mid-step regrid

The prototype's graph types should already include a `MeshEpoch`, but no runtime regrid is required. This allows later regrid support without changing resource identity while keeping the first implementation bounded.

---

## 15. Python initial conditions and tagging

### 15.1 Initial-condition callback API

A callback receives a context with:

```python
ctx.level
ctx.time
ctx.geometry
ctx.xp
ctx.blocks(include_ghosts=False)
```

Each block exposes:

```python
block.array
block.valid_box
block.cell_centers(direction)
```

`block.array` is a zero-copy NumPy view in the CPU prototype. Later it may be a CuPy view.

### 15.2 Refinement policy

The fixed Python tagger is executed through pyAMReX's `error_est` callback and its callback-scoped `TagBoxArray`.

The prototype helper:

```python
ctx.tag_where(mask)
```

must translate a NumPy boolean mask over local valid cells into `TagBox.SET` values without exposing persistent mutable tag storage.

### 15.3 Determinism

The same setup script runs on every rank. The runtime verifies that:

- plugin selection;
- parameters;
- field schemas;
- callback registration order;
- mesh parameters;

produce the same plan hash on every rank.

Callbacks may operate on different rank-local blocks, but their registration metadata must be identical.

---

## 16. Python steering

The prototype steering system is in-process and safe-point based. Network attachment and an external steering server are deferred.

### 16.1 Safe points

Required safe points:

```text
BEFORE_COARSE_STEP
AFTER_COARSE_STEP
BEFORE_DIAGNOSTICS
BEFORE_CHECKPOINT
AFTER_CHECKPOINT
```

The MVP only allows user callbacks at `AFTER_COARSE_STEP`.

### 16.2 Commands

Required serializable commands:

```text
SetParameter(component, name, value)
SetDiagnosticInterval(diagnostic, every)
RequestCheckpoint()
RequestStop()
```

### 16.3 Mutation policies

Each mutable parameter declares a policy:

```text
advection.cfl              coarse-step boundary
mass_diagnostic.interval   coarse-step boundary
stop request               next safe point
checkpoint request         next checkpoint-safe point
velocity                   immutable in MVP
mesh/refinement ratio      immutable in MVP
```

The graph compiler rejects steering handlers that request mutation of immutable values.

### 16.4 MPI behavior

Only the I/O rank executes the steering callback. Commands are converted to canonical records, broadcast, and applied in identical order on every rank.

### 16.5 Steering log

Append every applied command to a monotonic event log:

```json
{
  "coarse_step": 3,
  "time": 0.123,
  "safe_point": "AFTER_COARSE_STEP",
  "command": "SetParameter",
  "component": "org.pyquokka.advection:upwind#0",
  "parameter": "cfl",
  "old": 0.8,
  "new": 0.4
}
```

The event log is embedded in every subsequent checkpoint.

---

## 17. Diagnostics

### 17.1 Conserved mass plugin

The diagnostic computes:

\[
M = \sum_{\text{AMR composite valid cells}} u_i\,\Delta x_i.
\]

It must exclude coarse cells covered by fine grids. The diagnostic plugin requests a core `CompositeReductionService` and supplies the semantic field and reduction operation.

### 17.2 Contract

```text
reads:
    AdvectedScalar[current]

requires:
    SynchronizedAMRHierarchy

produces:
    ScalarDiagnostic<ConservedMass>

mutates simulation state:
    never
```

### 17.3 Output

Write a small JSON Lines or CSV diagnostic file containing:

```text
coarse step
time
mass
relative mass error from initial value
```

The initial mass is recorded when the hierarchy first becomes synchronized.

---

## 18. Checkpoint and restart

### 18.1 Checkpoint timing

The prototype permits checkpoints only after:

- fine levels have caught up;
- reflux is complete;
- average-down is complete;
- no operator task is in flight;
- no flux debt remains.

This avoids serializing partially completed subcycles.

### 18.2 Checkpoint layout

```text
chk00005/
├── Header.json
├── SoftwareManifest.json
├── SimulationPlan.json
├── SteeringLog.jsonl
├── Level_0/
│   ├── CellState_old
│   └── metadata.json
└── Level_1/
    ├── CellState_old
    └── metadata.json
```

Use AMReX/pyAMReX-supported field I/O for the `MultiFab` data and ordinary JSON for metadata.

### 18.3 Software manifest

Record at least:

```json
{
  "sdk_build_id": "...",
  "sdk_header_sha256": "...",
  "runtime_dso_sha256": "...",
  "pyquokka_python_distribution": "...",
  "pyamrex_version": "...",
  "amrex_version": "...",
  "dimension": 1,
  "precision": "double",
  "backend": "CPU",
  "simulation_script_sha256": "...",
  "simulation_plan_sha256": "...",
  "plugins": [
    {
      "plugin_id": "org.pyquokka.advection",
      "plugin_version": "...",
      "distribution": "pyquokka-advection-upwind",
      "dso_sha256": "...",
      "sdk_build_id": "..."
    }
  ]
}
```

All three plugin DSOs appear in the manifest.

### 18.4 Restart validation

Before reading field data, restart must verify:

```text
current SdkBuildId == checkpoint SdkBuildId
current runtime DSO hash == checkpoint runtime DSO hash
current plugin set and DSO hashes == checkpoint plugin set and hashes
current resolved plan hash == checkpoint plan hash
current script hash == checkpoint script hash
```

Any mismatch aborts with a detailed report. There is no override in the prototype.

### 18.5 Restart correctness test

Compare:

- an uninterrupted run to `t=1`;
- a run checkpointed at a coarse safe point, terminated, and restarted to `t=1`.

For deterministic CPU execution with the same MPI decomposition, require bitwise-identical final state and diagnostics. If AMReX reductions make bitwise equality impractical across MPI counts, use exact equality for same-rank restart and tolerance-based equality across rank counts.

---

## 19. CLI surface

Required commands:

```text
pyquokka run case.py
pyquokka inspect case.py --stage semantic
pyquokka inspect case.py --stage resolved
pyquokka inspect case.py --stage execution
pyquokka inspect case.py --stage memory

pyquokka plugins list
pyquokka plugins inspect <plugin-id>
pyquokka plugins doctor
pyquokka plugins freeze

pyquokka checkpoint verify chk00005
```

### 19.1 `plugins doctor`

Report:

- discovered distribution;
- DSO path;
- plugin manifest;
- exact SDK identity match;
- DSO hash;
- loadability;
- registered components.

### 19.2 Graph inspection example

Expected output should explain decisions:

```text
Field AdvectedScalar
  owner: org.pyquokka.advection:upwind#0
  storage: cell_state component 0
  time slots: old, new
  allocated ghosts: 1
  reason: UpwindAdvance reads offsets [-1,+1]

Diagnostic ConservedMass
  scheduled: after Reflux and AverageDown
  reason: requires SynchronizedAMRHierarchy
```

---

## 20. Implementation sequence

The work should proceed as a sequence of independently testable milestones.

### Milestone 0: feasibility spikes

#### 0A. pyAMReX inter-extension types

- Build a tiny second pybind11 module.
- Accept a pyAMReX `MultiFab&` and mutate it.
- Verify zero-copy behavior from Python.

**Exit criterion:** a value written in C++ is immediately visible through the original pyAMReX object.

#### 0B. Plugin DSO wheel

- Build a trivial C++ DSO with scikit-build-core.
- Ship it beside a Python descriptor.
- Discover the descriptor through `importlib.metadata.entry_points()`.

**Exit criterion:** `pip install` followed by `pyquokka plugins list` locates the DSO without hard-coded paths.

#### 0C. Pre-`dlopen` ELF note

- Emit the SDK/plugin note.
- Read it without loading the DSO.
- Build one deliberately incompatible test DSO.

**Exit criterion:** the incompatible DSO is rejected before any plugin code or static initialization executes.

#### 0D. Bare pyAMReX AMR advection

- Implement the two-level scalar advection problem directly using pyAMReX and a minimal C++ kernel wrapper, before graph abstractions.

**Exit criterion:** mass is conserved with reflux and the final solution is plausible.

### Milestone 1: SDK identity and packaging foundation

- Generate the canonical SDK identity.
- Install headers and CMake imported targets.
- Verify installed header hashes during plugin configuration.
- Build `libpyquokka_runtime.so` and `pyquokka._native`.
- Establish exact AMReX and pyAMReX build identity reporting.

**Exit criterion:** two plugins built against the same SDK report an identical `SdkBuildId`; a plugin built after changing any public header is rejected.

### Milestone 2: semantic and component registries

- Implement semantic IDs/descriptors.
- Implement component factories and contracts.
- Implement ownership and access-mode validation.
- Expose registry inspection to Python.

**Exit criterion:** unit tests detect missing providers, duplicate owners, incompatible descriptors, and unauthorized writes.

### Milestone 3: field registry and AMR state runtime

- Implement field schema freeze.
- Implement bundle packing and per-level old/new state.
- Implement pyAMReX `AmrCore` callbacks.
- Implement Python initialization and fixed tagging.
- Implement FillPatch and periodic boundary handling.

**Exit criterion:** Python creates a two-level initialized scalar field with correct values on both levels.

### Milestone 4: operator graph and compiler

- Implement semantic, resolved, and execution IRs.
- Implement deterministic compiler passes.
- Implement ghost inference and certificates.
- Implement storage/scratch planning.
- Implement graph inspection and plan hashing.

**Exit criterion:** the compiler emits the expected two-level subcycled graph and explains the one-cell ghost requirement.

### Milestone 5: minimal plugins

- Implement and package the upwind advection plugin.
- Implement and package the subcycled Forward Euler integrator plugin.
- Implement and package the conserved-mass diagnostic plugin.

**Exit criterion:** none of their source files is present in `pyquokka-sdk`; all are discovered only after installation.

### Milestone 6: scheduler and end-to-end AMR run

- Execute the compiled graph.
- Add flux-register and average-down nodes.
- Add diagnostic scheduling.
- Support one and two MPI ranks.

**Exit criterion:** the end-to-end Python case completes one advection period and satisfies mass-conservation tests.

### Milestone 7: steering

- Add safe-point callbacks.
- Add parameter mutation policy.
- Broadcast commands.
- Record event log.

**Exit criterion:** changing CFL changes subsequent timesteps, changing diagnostic cadence changes output, and checkpoint requests are honored only at legal safe points.

### Milestone 8: checkpoint/restart and provenance

- Write state and full software manifest.
- Enforce exact restart verification.
- Add `checkpoint verify` CLI.

**Exit criterion:** exact restart succeeds and produces the same result; changing/rebuilding any plugin causes restart rejection before field data are read.

### Milestone 9: hardening and documentation

- failure-injection tests;
- reproducible wheel builds where practical;
- API reference and plugin template;
- example independent plugin repository;
- graph/compiler design document generated from the implementation.

---

## 21. Verification matrix

### 21.1 Contract-system tests

| Test | Expected result |
|---|---|
| Missing `ConstantAdvectionVelocity` provider | graph compilation fails |
| Two owners for `AdvectedScalar` | graph compilation fails |
| Diagnostic requests write access | graph compilation fails |
| Advection task requests undeclared field | task registration fails |
| Diagnostic scheduled before AMR synchronization | graph compilation fails |
| Missing Python initial condition | graph compilation fails before allocation |
| Same semantic ID registered with different centering | plugin registration fails |

### 21.2 Plugin-system tests

| Test | Expected result |
|---|---|
| Plugin wheel installed | discovered through entry point |
| Plugin not installed | component resolution fails with package hint |
| Public SDK header changed then plugin rebuilt | new build ID; old plugin rejected |
| DSO note build ID differs | rejected before `dlopen` |
| One MPI rank sees different DSO bytes | startup aborts |
| Two distributions provide same unqualified component name | ambiguous resolution error |
| Plugin DSO hash changes without version change | checkpoint/restart mismatch detected |

### 21.3 Numerical tests

1. **Single-level periodic advection**
   - verify expected first-order convergence under refinement;
   - verify mass conservation.

2. **Static two-level AMR without subcycling**
   - verify coarse/fine FillPatch and average-down.

3. **Static two-level AMR with subcycling and reflux**
   - verify mass conservation to roundoff-level expectations of the implementation;
   - verify that disabling reflux intentionally causes the test to fail.

4. **One-period exact solution comparison**
   - compute L1 error in the test harness;
   - verify first-order behavior.

5. **MPI consistency**
   - compare one-rank and two-rank composite mass and final norms.

### 21.4 Steering tests

| Event | Required observation |
|---|---|
| CFL changes 0.8 → 0.4 | subsequent coarse `dt` approximately halves |
| diagnostic interval changes 1 → 2 | output cadence changes after safe point |
| checkpoint requested | checkpoint appears after synchronized coarse step |
| immutable velocity change requested | command rejected with policy error |
| two ranks | identical command log on every rank |

### 21.5 Checkpoint tests

| Test | Expected result |
|---|---|
| Exact binaries and plan | restart succeeds |
| Rebuilt advection DSO | restart rejected |
| Rebuilt diagnostic DSO | restart rejected |
| Different simulation script | restart rejected |
| Different resolved parameter | plan-hash mismatch |
| Truncated plugin DSO | hash/preflight failure |

---

## 22. Acceptance criteria for the prototype

The prototype is complete only when all of the following are demonstrated in CI or a reproducible local test script.

1. A fresh environment can install the SDK and three plugin wheels with `pip`.
2. `pyquokka plugins doctor` proves all native plugins use exactly the runtime's SDK build identity.
3. A Python script defines the domain, AMR hierarchy, physics, integrator, diagnostic, initial condition, tagging, and steering.
4. No plugin source is present in or linked statically into the SDK repository.
5. The semantic compiler rejects intentionally invalid compositions before state allocation.
6. The compiler derives one ghost cell for the advection state and prints the reason.
7. The execution plan contains correct two-level subcycling, coarse temporal data retention, reflux, average-down, diagnostics, and safe points.
8. The AMR run conserves composite scalar mass within the agreed numerical tolerance.
9. Python steering changes CFL and diagnostic cadence only at safe points.
10. A checkpoint records the exact DSO hash of every plugin and the SDK/runtime/plan/script identities.
11. Exact restart succeeds.
12. Rebuilding any plugin—even without changing its package version—causes restart verification to fail.
13. A plugin built against a different public header tree is rejected before `dlopen`.
14. The same script runs correctly with one and two MPI ranks.
15. `pyquokka inspect` produces understandable semantic, resolved, execution, and memory plans.

---

## 23. Explicitly deferred features

The following are important but out of scope for the minimum prototype:

- multidimensional production kernels;
- hydro, MHD, radiation, gravity, chemistry, dust, or particles;
- runtime mesh regridding after initialization;
- mid-coarse-step regrid transactions;
- face-centered magnetic-state transfer;
- implicit operators and nonlinear solvers;
- operator-split physical effect sinks beyond the scalar next-state/flux example;
- Python-defined evolution kernels;
- automatic cross-operator kernel fusion;
- JIT compilation or MLIR;
- a generalized stencil/PDE IR;
- external network steering;
- hot activation/deactivation of state-changing plugins;
- macOS and Windows plugin-note readers;
- binary wheels for arbitrary supercomputer GPU stacks;
- a remote PyQuokka plugin catalog;
- checkpoint schema migration across software versions;
- relaxed or user-overridden plugin compatibility.

The design should leave clear extension points for these features, but none should be implemented merely to make the architecture appear more general.

---

## 24. Principal risks and early decisions

### 24.1 pyAMReX cross-module C++ types

This is the highest immediate technical risk. Resolve it before committing to the rest of the binding architecture.

### 24.2 One AMReX instance

The runtime, pyAMReX extension, and every plugin must use the same AMReX library and global state. Plugins must not statically embed independent AMReX copies.

Preferred linking model:

```text
pyquokka._native
        └── libpyquokka_runtime.so
                └── shared AMReX

plugin DSOs
        └── libpyquokka_runtime.so
```

### 24.3 PEP 517 build isolation

A source plugin must compile against the active runtime SDK, not a different SDK wheel silently installed in an isolated build environment. The prototype should document and test `--no-build-isolation` for editable/HPC source builds, while ordinary users consume prebuilt wheels.

### 24.4 Deterministic plan serialization

All maps, component instances, parameters, and graph nodes need stable ordering. Plan hashes must not contain pointer values, random UUIDs, local absolute paths, or rank-dependent data.

### 24.5 Composite AMR reduction correctness

The mass diagnostic must mask coarse cells covered by fine grids. A naive sum of all levels would pass plugin tests while giving physically wrong diagnostics.

### 24.6 Safe checkpoint semantic_types

Restricting checkpoints to synchronized coarse-step boundaries is a deliberate prototype simplification and should be enforced in the graph, not merely documented.

---

## 25. Recommended first implementation issues

A practical issue sequence is:

1. `spike: pyAMReX MultiFab cross-extension reference`
2. `spike: scikit-build-core DSO plugin wheel and entry-point discovery`
3. `spike: ELF .note.pyquokka pre-dlopen reader`
4. `spike: direct pyAMReX two-level scalar advection`
5. `sdk: canonical public-header and build identity generator`
6. `sdk: installed CMake package and PluginSDK target`
7. `runtime: exact plugin preflight and MPI hash agreement`
8. `runtime: semantic ID and descriptor registry`
9. `runtime: component ownership/access contract validator`
10. `runtime: field schema freeze and packed bundle planner`
11. `python: Simulation and AmrCore driver`
12. `python: scoped initialization and tagging contexts`
13. `graph: semantic/resolved/execution IR data classes`
14. `graph: deterministic compiler and inspection output`
15. `amr: FillPatch validity tracking`
16. `amr: flux-register and average-down nodes`
17. `plugin: upwind advection package`
18. `plugin: subcycled Forward Euler package`
19. `plugin: conserved-mass package`
20. `runtime: execution scheduler`
21. `steering: safe-point command broadcast and event log`
22. `checkpoint: exact software manifest and restart verifier`
23. `ci: incompatible-header and modified-DSO fixtures`
24. `docs: independent plugin template and end-to-end tutorial`

Each issue should include a small executable acceptance test; avoid building large interfaces without an end-to-end consumer.

---

## 26. Reference implementation assumptions

The plan relies on the following existing capabilities:

- pyAMReX exposes dimension-specific imports, Python `AmrCore` subclass callbacks, and AMReX field/particle objects.
- pyAMReX exposes zero-copy NumPy/CuPy views of `MultiFab` and `Array4` data, including ghost regions.
- Python package entry points provide a standardized mechanism for separately installed distributions to advertise plugins.
- scikit-build-core can install a CMake-built shared library beside a Python package, where it can be found through `importlib.resources`.
- CMake installed export targets allow independent plugin projects to consume the SDK through `find_package`.

Official references:

1. [pyAMReX Python API](https://pyamrex.readthedocs.io/en/latest/usage/api.html)
2. [pyAMReX compute and zero-copy field access](https://pyamrex.readthedocs.io/en/24.04/usage/compute.html)
3. [Python Packaging User Guide: creating and discovering plugins](https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/)
4. [Python entry-points specification](https://packaging.python.org/en/latest/specifications/entry-points/)
5. [scikit-build-core: shipping a shared library beside Python code](https://scikit-build-core.readthedocs.io/en/latest/guide/ctypes.html)
6. [CMake `install(EXPORT)` documentation](https://cmake.org/cmake/help/latest/command/install.html)

---

## 27. Final prototype boundary

The prototype should be understood as:

> A typed, inspectable, package-discovered compiler for composing and scheduling hand-written AMReX operators—not a compiler for the internals of PDE discretizations.

Its successful demonstration should show that the difficult architectural pieces can coexist:

- exact native plugin safety;
- semantic ownership and access control;
- packed AMReX state;
- correct AMR subcycling and synchronization;
- Python-defined setup and initial conditions;
- safe Python steering;
- exact checkpoint provenance;
- independently distributed physics, integrator, and diagnostic packages.

Only after those properties are demonstrated should the design be expanded toward Quokka-scale hydro, MHD, radiation, particles, dynamic regridding, and operator-split multiphysics.
