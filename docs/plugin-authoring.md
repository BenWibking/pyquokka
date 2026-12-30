# Plugin authoring and operator testing

PyQuokka plugins are C++ **source extensions**. The build compiles each plugin
once per compatible native backend (`1D` and `2D`) alongside that backend's
graph compiler and runtime. PyQuokka does not define or load a plugin binary
ABI; adding or editing a plugin rebuilds PyQuokka.

> **Important warning before reading in-tree plugins:** The prototype plugins
> under [`plugins/`](https://github.com/BenWibking/pyquokka/tree/main/plugins)
> are **not approved style references**. Read
> [`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md) and
> [`plugins/README.md`](https://github.com/BenWibking/pyquokka/blob/main/plugins/README.md)
> before adapting any existing plugin. Do not copy patterns from nearby plugins
> until a domain expert approves and labels a canonical example here and in
> [`AGENTS.md`](https://github.com/BenWibking/pyquokka/blob/main/AGENTS.md).

For user-facing documentation of the built-in operators, integrators, and
diagnostics, see [Built-in components](user/built-in-components.md).

## Source interface (`pyquokka/source/v1`)

Include the major-versioned authoring header and register a factory function
with `PYQUOKKA_COMPILED_PLUGIN`:

```cpp
#include <pyquokka/source/v1/plugin.hpp>

namespace {

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;
  Plugin plugin("org.example.physics", "1.0.0");
  plugin.add(Component::operator_component("org.example.physics:operator"));
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
```

Source interface v1 defines the current typed authoring model: `Field`,
`SemanticType`, `Resource`, structured metadata (`DimensionSpec`, `Layout`,
`Sampling`, `Persistence`, `Evolution`, `Measure`, `Frame`, `CheckpointPolicy`,
`AmrPolicy`), per-resource `Stencil`s, `Task`, the single typed task builder
(`typed_task`, `read_field`, `flux_field`, `source_field`), `Capability`, typed
parameters, nominal physical quantities (`Quantity`, `Vec3Quantity`, `FluxOf`,
`RateOf`, `Checked`), concrete typed views (`CellReadView`, `FaceFluxView`,
`DirectionalFluxView`, `CellRateView`), typed coordinates (`GlobalCellIndex`,
`LocalCellIndex`, `PhysicalPoint`, `BoxCoordinates`, `LevelGeometry`),
`ScheduleBuilder`, `DiagnosticDefinition`, `DiagnosticInvocation` with
runtime-owned MPI reductions (`HierarchyReduction`, `IoProcessorResult`,
`GlobalDiagnosticValue`), and `TaskContext` carrying `HierarchyEpoch` and
`StageTimeId`. See
[ADR 0003](adr/0003-stronger-physics-contracts.md). During the prototype,
in-tree plugins migrate with breaking source-interface changes. A mismatched
requested version is rejected at CMake configure time.

### Declaring Fields and Semantic Types

`Field` is the authoritative declaration for stored mesh state. It combines a
Semantic Type identity with its structured storage and physical metadata:

```cpp
Field density("org.example.density.cell_average@1");
density.dimensions(DimensionSpec::mass_density())
    .centering(Centering::cell, Sampling::cell_average)
    .persistence(Persistence::checkpointed)
    .evolution(Evolution::conserved);

component.field(density);
```

Registering a `Field` automatically registers its Semantic Type, ownership,
storage schema, and `field:` capability. Dimensions, sampling, persistence,
and evolution are structured values, not strings, and are validated for
compatibility before allocation. Tasks reference the same typed handle through
`read_field<Q, S>(density)`, `flux_field<Q>(density)`, and
`source_field<Q>(density)` (or, in lower-level declarations such as
diagnostics, `density.resource()`, `density.next()`, `density.flux()`, and
`density.local_source()`). Use a standalone `SemanticType` for non-Field
concepts such as services and diagnostic outputs.

## Translating a Quokka `ParallelFor` kernel

If you already write Quokka kernels, start here. This section takes one
Quokka-style kernel, piecewise-linear (PLM) reconstruction of an advected
scalar followed by an upwind flux, and rewrites it for PyQuokka. The sections
after it explain each piece in detail.

> This example teaches the interface. It is not an approved reference operator
> (see the warning at the top of this page), and it omits the timestep
> constraint and the tests that a real operator needs. The
> `doc-example-native` tests compile the code in this section and check that both
> versions compute the same fluxes.

Both versions use the same pointwise slope function:

```cpp
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
minmod(amrex::Real a, amrex::Real b) noexcept {
  if (a * b <= 0.0) {
    return 0.0;
  }
  return std::abs(a) < std::abs(b) ? a : b;
}
```

### The Quokka version

This is condensed from the pattern in Quokka's `hyperbolic_system.hpp` and
`linear_advection.hpp`. The caller allocates `left_in` and `right_in`, fills
the ghost cells of `q_in`, and calls the function once per direction.

```cpp
template <FluxDir DIR>
void AdvectionFlux(amrex::Array4<amrex::Real const> const &q_in,
                   amrex::Array4<amrex::Real> const &left_in,
                   amrex::Array4<amrex::Real> const &right_in,
                   amrex::Array4<amrex::Real> const &flux_in,
                   amrex::Box const &validBox, amrex::Real v) {
  quokka::Array4View<amrex::Real const, DIR> q(q_in);
  quokka::Array4View<amrex::Real, DIR> left(left_in);
  quokka::Array4View<amrex::Real, DIR> right(right_in);
  quokka::Array4View<amrex::Real, DIR> flux(flux_in);
  int const dir = static_cast<int>(DIR);

  // Loop 1, over cells: each cell writes a state to both of its faces.
  amrex::ParallelFor(
      amrex::grow(validBox, dir, 1),
      [=] AMREX_GPU_DEVICE(int i_in, int j_in, int k_in) noexcept {
        auto [i, j, k] = quokka::reorderMultiIndex<DIR>(i_in, j_in, k_in);
        amrex::Real const slope = minmod(q(i + 1, j, k) - q(i, j, k),
                                         q(i, j, k) - q(i - 1, j, k));
        left(i + 1, j, k) = q(i, j, k) + 0.5 * slope;
        right(i, j, k) = q(i, j, k) - 0.5 * slope;
      });

  // Loop 2, over faces: face i lies between cells i - 1 and i.
  amrex::ParallelFor(
      amrex::surroundingNodes(validBox, dir),
      [=] AMREX_GPU_DEVICE(int i_in, int j_in, int k_in) noexcept {
        auto [i, j, k] = quokka::reorderMultiIndex<DIR>(i_in, j_in, k_in);
        flux(i, j, k) = v * (v < 0.0 ? right(i, j, k) : left(i, j, k));
      });
}
```

### The PyQuokka version

**Step 1: declare what the kernel touches.** `AdvectionReads` and
`AdvectionFluxes` replace the `q_in` and `flux_in` arguments. The Stencil
replaces the ghost-cell count: the kernel reconstructs one cell beyond the
update box, and each reconstruction reads one cell further, so it needs two.
`LowEdge` and `HighEdge` name the two values that the kernel stores per cell in
place of `right_in` and `left_in`.

```cpp
using pyquokka::Axis;
using pyquokka::hydro::AdvectedScalar;

constexpr pyquokka::Stencil plm_stencil =
    pyquokka::plugin::isotropic_stencil(2);

struct AdvectionReads {
  pyquokka::CellReadView<AdvectedScalar, plm_stencil> q;
};
struct AdvectionFluxes {
  pyquokka::DirectionalFluxView<AdvectedScalar> q;
};

// The reconstructed values just inside a cell's low and high faces.
struct LowEdgeTag {};
struct HighEdgeTag {};
using LowEdge = pyquokka::Quantity<LowEdgeTag>;
using HighEdge = pyquokka::Quantity<HighEdgeTag>;
```

**Step 2: write the kernel.** It keeps Quokka's two loops. `derive_cells`
replaces the loop over the grown box and allocates the temporary;
`for_each_face` replaces the loop over faces; and `for_each_axis` replaces the
per-direction calls. In place of permuted indices, `q.along<A, n>(cell)` reads
the cell `n` steps along the current axis.

```cpp
int advection_rhs(AdvectionReads const &reads, AdvectionFluxes const &fluxes,
                  pyquokka::PerAxis<amrex::Real> const &velocity) {
  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr Axis A = axis_tag.value;
    // Reconstruct one cell beyond the update box along this axis.
    constexpr auto reach = pyquokka::plugin::axis_stencil(A, 1);
    auto const q = reads.q;
    auto const flux = fluxes.q.template axis<A>();
    amrex::Real const v = velocity.along<A>();

    // Loop 1, over cells: each cell returns the values at both of its edges.
    auto const edges = pyquokka::derive_cells<reach, LowEdge, HighEdge>(
        q, [=] AMREX_GPU_DEVICE(pyquokka::GrownCell<reach> cell) noexcept {
          amrex::Real const qm = q.template along<A, -1>(cell).raw();
          amrex::Real const q0 = q.at(cell).raw();
          amrex::Real const qp = q.template along<A, 1>(cell).raw();
          amrex::Real const slope = minmod(qp - q0, q0 - qm);
          return amrex::makeTuple(
              pyquokka::QuantityAccess::make<LowEdge>(q0 - 0.5 * slope),
              pyquokka::QuantityAccess::make<HighEdge>(q0 + 0.5 * slope));
        });
    auto const low_edge = edges.template view<LowEdge>();
    auto const high_edge = edges.template view<HighEdge>();

    // Loop 2, over faces: neighbor<-1> is the cell below the face and
    // neighbor<0> the cell above it.
    pyquokka::for_each_face(
        flux, [=] AMREX_GPU_DEVICE(pyquokka::LoopFace<A> face) noexcept {
          amrex::Real const left = high_edge.template neighbor<-1>(face).raw();
          amrex::Real const right = low_edge.template neighbor<0>(face).raw();
          flux.store(face, pyquokka::FluxOf<AdvectedScalar>::from_raw(
                               v * (v < 0.0 ? right : left)));
        });
  });
  return 0;
}
```

Views hand out typed quantities, not plain numbers. `.raw()` unwraps one into the
`amrex::Real` inside it so that you can do arithmetic, and `from_raw(value)`
wraps the finished number as a flux of `AdvectedScalar`. Neither one changes the
value. [Quantities and typed views](#quantities-and-typed-views) explains when to
use each.

**Step 3: register it.** This replaces the driver code that fills ghost cells,
allocates the flux arrays, and calls the kernel on each box. `scalar` is the
`Field` for the advected quantity and `velocity` is a `PerAxisRealParameter`,
which the kernel receives as a `PerAxis<amrex::Real>`: one value per axis, read
with `along<A>()`.

```cpp
component.field(scalar)
    .parameter(velocity)
    .provides({Capability::flux(scalar)})
    .task(typed_task("PlmAdvection")
              .method_of_lines()
              .scope(Scope::level)
              .reads<AdvectionReads>(
                  read_field<AdvectedScalar, plm_stencil>(scalar))
              .contributes_flux<AdvectionFluxes>(
                  flux_field<AdvectedScalar>(scalar))
              .evaluate_rhs([velocity](TaskContext const &,
                                       ParameterLookup const &parameters,
                                       AdvectionReads const &reads,
                                       AdvectionFluxes const &fluxes) {
                return advection_rhs(reads, fluxes, parameters.get(velocity));
              })
              .build());
```

### What changed

**A cell stores its own results, and faces look them up.** In Quokka, cell `i`
writes `right(i)` and `left(i + 1)`. A PyQuokka kernel cannot write to a
neighbor, so cell `i` returns both edge values and `derive_cells` stores them at
index `i`. The face loop then finds its left state in the cell below and its
right state in the cell above. The algorithm is the same: one reconstruction per
cell and two stored values. Only the index of the left state differs.

**Reconstruct per cell, not per face.** A face loop could read the four cells
around it and compute both slopes itself, but then every cell is reconstructed
twice per axis. Use the pattern above for any reconstruction, especially an
expensive one such as PPM. See [Plugin-private scratch](#plugin-private-scratch)
for the rules on `derive_cells`.

**There is no update loop.** Return the flux and stop. The runtime applies the
flux divergence, the Runge-Kutta combination, and the AMR reflux, so there is
no counterpart to Quokka's `PredictStep` or `AddFluxesRK2`.

| In a Quokka kernel | In PyQuokka |
| --- | --- |
| `ParallelFor(validBox, ...)` over cells | `for_each_cell(rate_view, ...)`; the view supplies the box |
| `ParallelFor(surroundingNodes(validBox, dir), ...)` | `for_each_face(flux_view, ...)` |
| `ParallelFor(grow(validBox, ng), ...)` filling a temporary | `derive_cells<stencil, Q...>(view, ...)`; return the values |
| `ParReduce` or `ReduceOps` over cells | `reduce_cells<ReduceOp>(view, ...)` |
| `q(i, j, k)` in a cell loop | `q.at(cell)` |
| `q(i + 1, j - 1, k)` in a cell loop | `q.at<1, -1>(cell)` |
| `q(i + 1, j, k)` in a cell loop, permuted by `DIR` | `q.along<A, 1>(cell)` |
| `q(i - 1, j, k)`, `q(i, j, k)` in a face loop, permuted by `DIR` | `q.neighbor<-1>(face)`, `q.neighbor<0>(face)` |
| `template <FluxDir DIR>`, `Array4View`, `reorderMultiIndex` | `for_each_axis` and `LoopFace<A>` |
| `left(i + 1, j, k) = a; right(i, j, k) = b` | Return both from `derive_cells`; read them with `neighbor<-1>` and `neighbor<0>` |
| `flux(i, j, k) = f` | `flux.store(face, FluxOf<Q>::from_raw(f))` |
| Component index, `cons(i, j, k, energy_index)` | One named view per Field |
| Ghost-cell count `nghost` | The Stencil in the view type and in `read_field` |

Offsets are template arguments so that the compiler can check them against the
Stencil: `low_edge.neighbor<1>(face)` above does not compile. Inside a generic
lambda or template, C++ also requires the `template` keyword before them, as in
`low_edge.template neighbor<0>(face)`. It has no effect on what the call does.

## Writing physics operators

Every operator Task is a **Method-of-Lines Operator** unless it is a
[split source](#split-sources): call
`.method_of_lines()` on the task builder. Its callback evaluates a spatial
right-hand side from one supplied Runge-Kutta Stage; it must not embed a
predictor-corrector or CTU time update. Integrator plugins compose operator
Tasks without knowing their physics identities.

Operator Tasks are registered with `typed_task(...)`, which declares the Task's
reads and contributions and binds the callback's typed views in one step, so
the serialized Task contract and the callback signature cannot drift apart. A
callback receives only its `TaskContext`, a `ParameterLookup`, and the view
structs it declared. There is no untyped lookup of views by name.

### Quantities and typed views

A nominal quantity gives a physical meaning its own C++ type. Two quantities
with the same scalar representation are not interchangeable:

```cpp
struct DensityTag {};
struct EnergyTag {};
using Density = pyquokka::Quantity<DensityTag>;
using Energy = pyquokka::Quantity<EnergyTag>;
```

Use `pyquokka::Vec3Quantity<Tag>` for a three-component Field. The stock
hydrodynamic quantities and their constitutive conversions are in
[`include/pyquokka/physics/hydro.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/physics/hydro.hpp).

A Task's views are plain structs, written by hand, with one member per bound
Field:

| View | Access | Bound by |
| --- | --- | --- |
| `CellReadView<Q, S>` | Read quantity `Q` within Stencil `S` | `read_field<Q, S>(field)` |
| `DirectionalFluxView<Q>` | Store a `FluxOf<Q>` on the faces of each axis | `flux_field<Q>(field)` |
| `CellRateView<RateOf<Q>>` | Store a `RateOf<Q>` in each cell | `source_field<Q>(field)` |

Quantities have no arithmetic operators. A kernel unwraps its inputs, computes
with plain numbers, and wraps the result:

| Call | What it does |
| --- | --- |
| `q.raw()` | Returns the number inside a quantity, flux, or rate: an `amrex::Real`, or an `amrex::GpuArray<amrex::Real, 3>` for a `Vec3Quantity` |
| `FluxOf<Q>::from_raw(value)` | Labels `value` as a flux of `Q`, which is what a flux view's `store` accepts |
| `RateOf<Q>::from_raw(value)` | Labels `value` as a rate of change of `Q`, which is what a rate view's `store` accepts |
| `QuantityAccess::make<Q>(value)` | Labels `value` as a `Q`, for quantities returned from `derive_cells` |

These calls only add or remove the type. They do not convert units, check that
the value is finite or positive, or cost anything at run time. After `.raw()`,
the compiler no longer knows what the number means, and `from_raw` believes
whatever it is given: `FluxOf<Density>::from_raw(energy.raw())` compiles. Unwrap
as late as you can, wrap as soon as the result is known, and pass typed
quantities between functions.

`FluxOf<Q>` and `RateOf<Q>` have no default constructor, so a kernel cannot
create an empty one and forget to fill it in.

### Transport Fluxes vs. Local Sources

Physics Tasks contribute terms; the native stage update is the sole creator of
a Field's next Resource. Transport and source contributions use intentionally
distinct APIs (see
[ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md) and
[ADR 0003](adr/0003-stronger-physics-contracts.md)).

A **Transport Flux** represents transfer between control volumes and therefore
enters flux-register accounting and coarse-fine reflux. Never discretize a
transport divergence as a Local Source. Per-read stencils may be isotropic
(`isotropic_stencil(radius)`) or anisotropic per axis (`Stencil::cells(...)`).

```cpp
constexpr pyquokka::Stencil transport_stencil =
    pyquokka::plugin::isotropic_stencil(1);

struct TransportReads {
  pyquokka::CellReadView<Density, transport_stencil> density;
};
struct TransportFluxes {
  pyquokka::DirectionalFluxView<Density> density;
};

// Conservative face-centered Transport Flux (enters AMR flux registers & reflux)
component
    .provides({Capability::flux(density)})
    .task(typed_task("TransportDensity")
              .method_of_lines()
              .scope(Scope::level)
              .reads<TransportReads>(
                  read_field<Density, transport_stencil>(density))
              .contributes_flux<TransportFluxes>(flux_field<Density>(density))
              .evaluate_rhs([](TaskContext const &, ParameterLookup const &,
                               TransportReads const &reads,
                               TransportFluxes const &fluxes) {
                return transport_rhs(reads, fluxes);
              })
              .build());
```

A **Local Source** represents creation, destruction, or exchange within a
control volume. It requires explicit `Capability::physical_source(...)`
authority, must declare zero spatial footprint, and never enters a flux
register. `read_field<Q>(field)` with no Stencil argument declares a zero
stencil, which is what a Local Source read must use.

```cpp
struct HeatingReads {
  pyquokka::CellReadView<Energy> energy;  // zero stencil: the cell itself
};
struct HeatingSources {
  pyquokka::CellRateView<pyquokka::RateOf<Energy>> energy;
};

// Cell-local source term (never enters flux registers)
component
    .provides({Capability::physical_source(energy)})
    .task(typed_task("HeatEnergy")
              .method_of_lines()
              .scope(Scope::level)
              .reads<HeatingReads>(read_field<Energy>(energy))
              .contributes_source<HeatingSources>(source_field<Energy>(energy))
              .evaluate_rhs([](TaskContext const &, ParameterLookup const &,
                               HeatingReads const &reads,
                               HeatingSources const &sources) {
                return heating_rhs(reads, sources);
              })
              .build());
```

The v1 Local Source callback cannot perform stencil or global-solve work;
scheduling Tasks that create transient preparation Fields is deferred to a
future source-interface revision.

### Split sources

A source that must change the state exactly, such as gravity, can act outside the
Runge-Kutta stages. Call `.split_source()` in place of `.method_of_lines()`. The Task may
contribute only Local Sources. The runtime applies it for half a step before the stages
and half a step after them, and `context.dt` is the length of that half step. The callback
still returns a rate, so to change a Field by `delta`, return `delta / context.dt`,
written so that it does not divide by a small `dt`.

`context.dt` can be negative. To match ghost cells at a refinement edge to the fine cells
beside them, the runtime applies or undoes part of a step on coarse data. Do not use this
form for a source that cannot be undone. This applies to subcycled runs; with
`subcycling=False` the runtime never undoes a source
([ADR 0015](adr/0015-lockstep-amr-schedule.md)).

An integrator that builds its own schedule must call `apply_split_sources` at the start
and end of each level's step when `context.split_sources()` is true. With `subcycling=False` it must instead apply them to all
levels at once. `ScheduleBuilder::amr` does this.

A Task may also supply `.timestep(...)`, a callback taking the context, the
parameters, and the read views and returning the largest stable timestep.

### Reading neighboring cells

A read's Stencil is part of its view type, and a kernel receives opaque cell or
face tokens only from PyQuokka's bounded loop combinators (`for_each_cell`,
`for_each_face`, `reduce_cells`). Every read names a compile-time offset from
the visited token, so an offset outside the declared Stencil—or an attempt to
forge a shifted index or write to raw integer coordinates—does not compile (see
[ADR 0005](adr/0005-static-stencil-offsets.md) and
[ADR 0007](adr/0007-bounded-loop-combinators.md)).

```cpp
int transport_rhs(TransportReads const &reads, TransportFluxes const &fluxes) {
  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr pyquokka::Axis A = axis_tag.value;
    auto const density = reads.density;
    auto const flux = fluxes.density.template axis<A>();
    pyquokka::for_each_face(
        flux, [=] AMREX_GPU_DEVICE(pyquokka::LoopFace<A> face) noexcept {
          auto const left = density.template neighbor<-1>(face);  // low side
          auto const right = density.template neighbor<0>(face);  // high side
          // density.template neighbor<1>(face) does not compile here: with a
          // one-cell stencil a face may read only its two adjacent cells.
          flux.store(face, numerical_flux(left, right));
        });
  });
  return 0;
}

int heating_rhs(HeatingReads const &reads, HeatingSources const &sources) {
  auto const energy = reads.energy;
  auto const source = sources.energy;
  pyquokka::for_each_cell(
      source, [=] AMREX_GPU_DEVICE(pyquokka::LoopCell cell) noexcept {
        source.store(cell, heating_rate(energy.at(cell)));
      });
  return 0;
}
```

`numerical_flux` and `heating_rate` stand for the operator's own pointwise
physics, returning a `FluxOf<Density>` and a `RateOf<Energy>`. Keep such
functions free and host-callable so they can be property-tested directly (see
[Testing physics operators](#testing-physics-operators)).

- **`at<di, dj, dk>(cell)`** reads relative to an update cell yielded by
  `pyquokka::for_each_cell` or `pyquokka::reduce_cells<ReduceOp>`. Each offset
  must lie in that axis's declared range. `at(cell)` reads the cell itself.
- **`along<A, n>(cell)`** reads the cell `n` steps along axis `A`, under the
  same rules as `at`. Use it inside `for_each_axis` so that one kernel serves
  every axis.
- **`neighbor<n>(face)`** reads the cell at face index plus `n` along the face
  normal, from a `LoopFace<A>` yielded by `pyquokka::for_each_face`. For a
  declared range `[lower, upper]` the legal offsets are `lower` through
  `upper - 1`, because the flux at a face updates the cells on both sides of it.
- **Declare the Stencil once.** The same constant appears in the view member
  type and in `read_field<Q, S>`; if they differ, the registration does not
  compile. Use `isotropic_stencil(r)` for the same reach on every axis,
  `axis_stencil(A, r)` for reach along one axis only, or
  `Stencil::cells({{lower, upper}, ...})` for per-axis ranges.
- **Loop bounds are owned by the combinator.** `for_each_cell`,
  `for_each_face`, and `reduce_cells` iterate strictly over the view's valid
  update box or face box, and are the sole constructors of `LoopCell` and
  `LoopFace<A>`. Debug-build contract auditing remains as independent defense
  in depth.
- **A run-time choice of offset** is written as a choice between statically
  checked reads. When the choice is loop-invariant, make it outside the loop
  (as the stock upwind operator does) so the loop still vectorizes.
- **Transverse face-relative reads are not available yet.** `neighbor` reaches
  along the face normal only. Do transverse work in a cell-centered
  `derive_cells` pass (below).

### Plugin-private scratch

When a per-cell quantity is expensive and several faces read it (primitive
variables, an equation-of-state closure, slopes), compute it once per cell
with `pyquokka::derive_cells` and read the result at faces. Do not recompute
it inside the face loop. The scratch is private to one callback invocation on
one box; it is not a Field or Resource and never appears in the Execution Plan
(see [ADR 0007](adr/0007-bounded-loop-combinators.md)).

```cpp
constexpr pyquokka::Stencil reach = pyquokka::plugin::isotropic_stencil(1);

struct Reads {
  pyquokka::CellReadView<Density, reach> density;
  pyquokka::CellReadView<Energy, reach> energy;
};

int closure_rhs(Reads const &reads, TransportFluxes const &fluxes) {
  auto const density = reads.density;
  auto const energy = reads.energy;
  // One value of each quantity for every cell of the update box grown by
  // `reach`. The kernel returns the values; it never indexes the scratch.
  auto const scratch = pyquokka::derive_cells<reach, Pressure, SoundSpeed>(
      density,
      [=] AMREX_GPU_DEVICE(pyquokka::GrownCell<reach> cell) noexcept {
        return closure(density.at(cell), energy.at(cell));
      });
  auto const pressure = scratch.view<Pressure>();
  auto const sound_speed = scratch.view<SoundSpeed>();

  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr pyquokka::Axis A = axis_tag.value;
    auto const flux = fluxes.density.template axis<A>();
    pyquokka::for_each_face(
        flux, [=] AMREX_GPU_DEVICE(pyquokka::LoopFace<A> face) noexcept {
          flux.store(face, numerical_flux(pressure.template neighbor<-1>(face),
                                          pressure.template neighbor<0>(face),
                                          sound_speed.template neighbor<-1>(face),
                                          sound_speed.template neighbor<0>(face)));
        });
  });
  return 0;
}
```

Here `closure` returns `amrex::GpuTuple<Pressure, SoundSpeed>`; with a single
scratch quantity the kernel may return it directly.

- **The scratch extent is a Stencil.** `derive_cells<G, Q...>` fills the update
  box grown by `G`'s ghost width on each axis, and `view<Q>()` is a
  `CellReadView<Q, G>`, so reads of the scratch are checked against `G` like
  any other read.
- **Reads during the fill are checked against extent plus offset.** A read
  `input.at<di, dj, dk>(cell)` of a `GrownCell<G>` compiles only if `G` shifted
  by the offset stays inside the input's declared Stencil. To fill scratch of
  extent 2 with a stencil that reaches one cell further, declare the input
  Field with a 3-cell Stencil.
- **Ask for a quantity by its type.** `view<Q>()` compiles only if the scratch
  holds a `Q`, and every quantity in one scratch must have a different type.
  Values with different meanings therefore need different names, as `LowEdge`
  and `HighEdge` have in the example above.
- **Scratch can be chained.** A scratch view is an ordinary read view, so a
  second `derive_cells` may read the first under the same rule.
- **Keep the `CellScratch` alive** until every loop that reads its views has
  run. A view cannot be taken from a temporary scratch.
- **A `GrownCell` is not an update cell.** It cannot index a flux or rate view;
  write contributions only from `for_each_cell` and `for_each_face`.
- **Not covered:** a kernel that captures a raw `amrex::Array4` bypasses these
  checks, and contract sentinel auditing does not see scratch. The scratch is
  allocated on every call and is not shared with the Task's `.timestep()`
  callback.

### Field families sized by the case file

Use a Field family when the case file chooses how many like members there are
and their names, such as materials. The design is
[ADR 0009](adr/0009-runtime-cardinality-effect-completeness.md). Name the family
with a tag carrying a non-null, non-empty `name`, declare one Field for all
members, and declare at least one parameter with a value per member:

```cpp
struct Materials { static constexpr char const *name = "materials"; };

Field partial_density("org.example.partial_density.cell_average@1");
partial_density.members<Materials>().dimensions(DimensionSpec::mass_density());
FamilyRealParameter<Materials> heat{"specific_heat", 1.0};

// In the typed task:
.reads<Views>(read_family<PartialDensity, Materials, stencil>(partial_density))
.contributes_flux<Fluxes>(flux_family<PartialDensity, Materials>(partial_density))
```

Inside a kernel, the only ways to reach a member are:

```cpp
auto const total = fold_family<Sum>(density.members(), [&](FamilyIndex<Materials> k) {
  return Sum{density.neighbor<-1>(face, k).raw() * heat[k]};
});
auto const scratch = derive_family_cells<reach, LowDensity, HighDensity>(
    density, [&](GrownCell<reach> cell, FamilyIndex<Materials> k) {
      return amrex::makeTuple(
          QuantityAccess::make<LowDensity>(density.along<A, -1>(cell, k).raw()),
          QuantityAccess::make<HighDensity>(density.along<A, 1>(cell, k).raw()));
    });
fill_family_flux(flux, face, [&](FamilyIndex<Materials> k) {
  return FluxOf<PartialDensity>::from_raw(speed * density.neighbor<-1>(face, k).raw());
});
```

- **Member names and count come from ordered case-file mappings.** At least one
  per-member parameter of the family must be supplied as a non-empty ordered
  mapping (`{"gas": 1.4, "rock": 4.4}`); omitted sibling parameters broadcast
  their scalar default across the same ordered member names. Empty mappings,
  non-mappings, invalid keys/values, or mappings whose ordered keys differ are
  contract errors before the run starts. Member names, order, and count are part
  of the Execution Plan, so a checkpoint cannot be restarted with different
  ones.
- **Everything a Task uses of one family must share one member set.** A
  component may read a family Field that another component owns. All family
  Fields and per-member mappings a Task binds under one tag must agree on
  member count and ordered member names (and each binding's per-member
  component count `Q::components` must match the Field's `member_components`).
  Binding a family Field through any non-family binding (including untyped or
  diagnostic Tasks) or under the wrong family tag is a contract error. A
  component without per-member parameters takes the member set from the bound
  Field.
- **No member can be skipped or selected by integer.** `fold_family` starts from
  `T{}` and applies `+=` once per member in order; `T` may be a struct that
  gathers several sums, or takes a minimum. `derive_family_cells` allocates
  dynamic plugin-private `FamilyCellScratch` for per-member derived values.
  `fill_family_flux` stores a `FluxOf<Q>` for every member. Family views and
  `FamilyValues<Tag>` have private constructors accessible only through
  `detail::FamilyAccess`.
- **Stencil checks and loop anchors match `CellReadView`.** `for_each_cell`,
  `reduce_cells`, `derive_cells`, and `derive_family_cells` accept
  `FamilyReadView`, and `for_each_face` accepts `FamilyFaceFluxView`.
- **Python callbacks name members.** `block.array` keeps a trailing member axis
  `(*spatial, N)` even when `N = 1`, `block.member(name)` returns the spatial
  view for that member, and `block.member_names` returns the ordered tuple of
  member names.
- **Not covered:** a kernel that never calls `fill_family_flux` compiles and
  leaves zero flux; run with `PYQUOKKA_AUDIT_CONTRACTS=1` to catch it. There is
  no per-cell stack array of length N, no family rate output yet, and v1 C++
  family views support scalar members only.

### Vector Fields and walls

The runtime fills ghost cells beyond the domain, so operators need no boundary
code. After the operators run, it also sets the fluxes through closed boundary
faces to exactly zero, except the pressure. Boundaries flip the normal component
of vectors, and outflow reads the flow direction from the momentum, so declare
vectors:

```cpp
momentum.spatial_vector();  // three components: x, y and z in every dimension
```

With a physical boundary, a Field that has several components and is neither a vector nor a
family is a contract error
([ADR 0012](adr/0012-physical-boundary-fills.md)).

A diagnostic that checks conservation should add
`invocation.boundary_outflow(field)`, the net amount that has left the domain, to
its volume integral ([ADR 0013](adr/0013-boundary-ledger.md)).

### AMR interpolation of coupled Fields

AMR limits each Field separately when it fills fine ghost cells or creates fine
cells. If part of a Field is a constant times another, declare it:

```cpp
total_energy.interpolate_relative_to(density, parameters.energy_offset);
```

The runtime then limits `E - q rho` and adds `q rho` back with the interpolated
density. The result does not depend on the choice of `q`, and stays conservative.
Without this, a large offset makes the thermal energy at refinement boundaries
unbounded ([ADR 0010](adr/0010-carrier-relative-amr-interpolation.md)). The
coefficient must be a parameter that cannot be steered. Nonlinear combinations,
such as kinetic energy, are not covered.

### Kernel rules and execution primitives

- **Private zeroed scratch:** Each callback receives private, zeroed
  contribution scratch. Assign its fluxes or sources rather than attempting to
  update next state or combine contributions from other components. The runtime
  reduces all scratch contributions and applies the finite-volume stage update.
- **Bounded, dimension-agnostic loops:** Operator kernels loop with
  `for_each_cell`, `for_each_face`, and `derive_cells`, which call
  `amrex::ParallelFor` internally, and reduce with `reduce_cells`. Iterate
  coordinate axes with `pyquokka::for_each_axis` rather than
  `#if AMREX_SPACEDIM` branches. Diagnostics visit levels with
  `invocation.for_each_level(...)` and reduce uncovered cells locally with
  `level.reduce_uncovered<ReduceOp>(...)` over opaque `DiagnosticCell` tokens;
  their MPI collectives go through `DiagnosticInvocation`.
- **No positional indexing:** Name quantities by type and cells and faces by
  loop token. Positional integers are allowed only for relative stencil offsets
  passed as template arguments (which the compiler bounds-checks), the literals
  `[0]`, `[1]`, and `[2]` on a 3-vector, and non-axis `RealVectorParameter<N>`
  vectors (such as per-level parameters). Read a value for the current axis with
  `context.dx.along<A>()` or `parameters.get(velocity).along<A>()` (from a
  `PerAxisRealParameter`), and the component of a 3-vector along it with
  `component_along<A>(vector)`
  ([ADR 0008](adr/0008-no-positional-indexing-in-user-code.md)).
- **Callback-scoped views:** Borrowed views and hierarchy aliases are valid only
  for the duration of the callback.
- **CPU targets today:** Target the supported 1D and 2D CPU backends. GPU
  execution and 3D are deferred—do not infer GPU or 3D support from device
  annotations or successful host compilation.
- **Document guarantees next to the declaration:** State the operator's
  guarantees, valid input range, and limitations in a comment right beside its
  declaration.

## Writing integrators and diagnostics

### Integrator scheduling

Integrator plugins declare only generic stage algebra and do not name physics
components, Fields, or Tasks. Use `ScheduleBuilder::amr(...)` inside
an integrator expansion callback to share the validated AMR schedule while
selecting stage algebra:

```cpp
void expand(pyquokka::plugin::IntegratorContext const &,
            pyquokka::plugin::ScheduleBuilder &schedule) {
  schedule.amr(pyquokka::plugin::ExplicitMethod::ssprk2());
}
```

- Built-in stage methods include `ExplicitMethod::forward_euler()` and
  `ExplicitMethod::ssprk2()`; custom `ExplicitMethod` tableaus use the same
  entry point.
- The builder reads hierarchy configuration from `IntegratorContext` and
  supports `max_level` `0` through `20` with ratio 2. With subcycling it emits each
  nested fine step once between `BeginSubcycle` and `EndSubcycle` with a fixed
  repeat count of `2` (see [ADR 0002](adr/0002-bounded-amr-subcycles.md)).
- With `subcycling=False` it emits the lockstep schedule, in which every level
  takes the same timestep. The compiler accepts only that exact shape (see
  [ADR 0015](adr/0015-lockstep-amr-schedule.md)). Call `subcycled_amr` or
  `lockstep_amr` directly for an integrator that supports only one of them.
- `amr` emits the complete coarse step—including regridding, reflux,
  average-down, diagnostics, steering, checkpoint, and coarse commit. Do not
  wrap it in another coarse-step schedule.

### Diagnostics

Diagnostic plugins declare `Component::diagnostic_component(...)` with a
`DiagnosticDefinition` listing result names and any optional opaque POD restart
state (`load_state<T>()` / `store_state(state)`). Their Task declares
`Scope::hierarchy` and `.requires_synchronized_hierarchy()`, visits levels with
`invocation.for_each_level(...)`, reads scalar fields through
`level.read_scalar(...)` (`DiagnosticScalarView`), and reduces over uncovered
cells with `level.reduce_uncovered<ReduceOp>(...)` (which applies the AMR
coverage mask automatically and yields opaque `DiagnosticCell` tokens) alongside
`level.level_geometry()`.

A diagnostic computes a rank-local value and hands it to the runtime, which
owns the MPI collective. Results accept only values produced that way:

- `invocation.reduce_sum(local)`, `reduce_min(local)`, and `reduce_max(local)`
  return a hierarchy-wide reduction.
- `invocation.broadcast_from_io(value)` shares a value computed on the I/O rank.
- `invocation.derived_from(reduction, value)` marks a value computed from an
  existing reduction.

A rank-local number cannot be returned as a diagnostic result, which prevents
answers that change with the number of MPI ranks.

## Testing physics operators

Every physics operator requires **property-based tests**—example-based tests
alone are insufficient. A change that adds or modifies an operator is not done
until those tests exist and pass.

A property test generates many admissible inputs—including adversarial edge
cases—checks that each claimed invariant holds for every input, and shrinks any
failing input to a minimal counterexample.

### Required invariants and accuracy evidence

State every invariant an operator guarantees next to its declaration and test
each one wherever applicable:

- **Positivity:** A reconstruction method claiming positivity must turn positive
  cell data into positive face-centered values for the quantities it
  reconstructs (for example, PLM on primitive density and pressure with every
  supported limiter; note that reconstructing total energy does not guarantee
  positive derived pressure). A method that cannot guarantee positivity must say
  so explicitly.
- **Local boundedness:** With a TVD-limited reconstruction, each face value lies
  between the values of the two adjacent cells.
- **Consistency:** A numerical flux evaluated with identical left and right
  states equals the physical flux, `F(U, U) = f(U)`. A reconstruction of a
  uniform stencil returns the uniform state unchanged.
- **Symmetry:** Reflecting a stencil (reversing cell order and negating normal
  velocity) reverses the sign of mass, energy, and transverse-momentum fluxes
  while leaving the normal-momentum flux unchanged. Rotating the state across
  coordinate directions produces the corresponding rotated flux.
- **Admissibility:** Primitive-to-conserved round trips, intermediate Riemann
  states, and stage updates at or below the CFL limit remain admissible.
- **Conservation:** A local exchange between Fields preserves declared totals to
  roundoff.

For new or changed numerical methods, also include an **accuracy test** against
an independent reference or expected convergence rate, and explicitly name an
incorrect implementation that the test would catch.

### Structuring kernel and runtime property tests

1. **Isolate pointwise physics in host-callable free functions** (as
   [`include/pyquokka/hydro/ideal_gas_hllc.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/hydro/ideal_gas_hllc.hpp)
   does) so they can be tested without building an AMReX hierarchy.
2. **Expose batched bindings in the test-only module**
   (`src/python/testing_module.cpp`) so one Python call evaluates a full NumPy
   batch in C++.
3. **Write Hypothesis tests following `tests/test_hydro_properties.py`:**
   - Generate inputs at **physical scales**: sample quantities such as density
     and pressure log-uniformly across many decades, include near-vacuum states,
     large contrasts across neighboring cells, and Mach numbers ranging from
     near zero to strongly supersonic. Uniform sampling over a narrow range
     rarely reaches failing inputs.
   - Draw a base state and seed, scatter into a batch with NumPy, and use
     `hypothesis.target` to steer search toward the smallest safety margin.
   - Pin every discovered counterexample as a deterministic regression test
     (marked `xfail(strict=True)` until fixed). Never weaken tolerances, exclude
     admissible inputs, or add floors/clipping just to make a test pass.
   - Tests run with the `default` Hypothesis profile on every commit; set
     `HYPOTHESIS_PROFILE=thorough` for a deeper search.
4. **Add runtime-level property tests following `tests/test_runtime_properties.py`:**
   - Run paired short 2D simulations and compare final plotfiles.
   - **Transpose equivariance:** transposing initial data must transpose the
     result, catching per-direction stencil-offset bugs.
   - **Box-decomposition invariance:** changing `max_grid_size` must leave the
     result bit-for-bit identical, catching ghost-cell and footprint bugs.
   - **Contract sentinel auditing:** run the operator with
     `PYQUOKKA_AUDIT_CONTRACTS=1` (enabled automatically in Debug builds,
     `!NDEBUG`) to poison out-of-footprint read ghosts, undeclared read
     components, and output contribution buffers with quiet NaN and confirm
     identical results against unaudited runs (see
     `tests/test_hydro.py::test_stock_operators_pass_contract_audit`).
   - Test every supported dimension in its own process:

     ```bash
     python -m pytest -q --dimension 2 \
       tests/test_hydro_properties.py tests/test_runtime_properties.py
     ```

### Porting operators from Quokka

When porting numerical code from Quokka:

- Record the upstream commit hash, source file paths, intentional omissions, and
  numerical differences alongside the code.
- Compare against Quokka on a shared test problem.
- Retain the upstream MIT license notice in
  [`LICENSES/Quokka-MIT.txt`](https://github.com/BenWibking/pyquokka/blob/main/LICENSES/Quokka-MIT.txt).

## Adding an external plugin to a custom build

An external plugin source directory supplies a `pyquokka-plugin.cmake` file:

```cmake
find_package(MyDependency CONFIG REQUIRED)

pyquokka_add_source_plugin(
  SOURCE_INTERFACE 1
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/plugin.cpp"
  INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/include"
  LINK_LIBRARIES MyDependency::MyDependency
  PROVENANCE_FILES "${CMAKE_CURRENT_LIST_DIR}/include/my_kernel.hpp")
```

By default, registration applies to every enabled dimension backend. Restrict
dimensions explicitly with `DIMENSIONS`:

```cmake
pyquokka_add_source_plugin(
  SOURCE_INTERFACE 1
  DIMENSIONS 2
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/planar.cpp")
```

- `DIMENSIONS 1 2` explicitly selects both current dimensions.
- Each matching target compiles with its `AMREX_SPACEDIM` macro, so C++ source
  and `PYQUOKKA_COMPILED_PLUGIN` registration need no runtime dimension
  dispatch. Keep identical component IDs across dimensions; specialize parameter
  shapes at compile time.
- Only matching targets receive the registered sources, include directories,
  link libraries, and provenance records. Top-level CMake commands outside
  `pyquokka_add_source_plugin` (such as `find_package`) still run at configure
  time.

Rebuild a customized `pyquokka` wheel containing one or more extra directories
(passed as a semicolon-separated CMake list):

```bash
CMAKE_ARGS="-DPYQUOKKA_EXTRA_PLUGIN_DIRS=/absolute/path/to/my-plugin" \
  python -m pip install . --no-build-isolation --no-deps --force-reinstall
```

The output replaces the stock `pyquokka` wheel; there is no separately
installable plugin wheel. Inspect the resulting catalog with
`pyquokka components list --dimension 2` or `ComponentCatalog(2)` in Python.
Resolving a component absent from the selected dimension's catalog fails at
simulation compilation.

To distribute an external source plugin—or combine it with core PyQuokka
patches—as a reproducible Nix overlay that users can consume without submitting
PRs upstream, see
[Distributing fork patches with Nix](developer/nix-patches-for-forks.md).

## Provenance and restart impact

The backend build identity hashes all public headers under `include/pyquokka/`
(including `pyquokka/source/v1/` and `pyquokka/physics/`), **all** compiled
plugin source files and `PROVENANCE_FILES` (including comments), compiler,
AMReX version, dimension, precision, and backend. Checkpoints also record the
installed native-extension SHA-256, compiled component IDs, Execution Plan hash,
and simulation-script hash. Any mismatch is rejected before field data are
read—so even a comment edit in a compiled plugin changes the build identity and
invalidates existing checkpoints.
