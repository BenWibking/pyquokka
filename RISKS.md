# Risks of agent-driven development

This document lists the main ways that coding agents are likely to make
PyQuokka worse while appearing to make progress. For each risk it gives the
evidence in the current tree and what would reduce it. Where they disagree, the
architecture documents and the code take precedence over this document.

## 1. No trustworthy examples of a physics operator

This is the main risk.

Agents write new code by imitating the code nearest to hand. In PyQuokka
that means `plugins/`. All six in-tree plugins were written with agents.
None of them shows how a domain expert would write a physics operator against
the `pyquokka/source/v1` interface. The interface is new, so agents have no
other examples of it to draw on. They also bring priors from Athena++,
Castro, Quokka, and textbook codes, and those priors assume different
ownership rules. As a result, each new plugin copies the patterns of the
plugins before it, good and bad alike. Once agent-written plugins outnumber
any human-written ones, the repository becomes its own training set, and
the bad patterns get harder to remove.

Patterns in the current plugins that should not spread:

- **Contract checking inside physics callbacks.** Structural checks (view
  validity, component counts, matching view regions, and face geometry) are
  enforced by typed views and the runtime binder (ADR 0003, ADR 0007), so the
  stock plugins no longer re-check view regions or face boxes. However,
  `plugins/hydro_euler.cpp` still checks periodicity, `gamma`, and CFL in both
  `dt_constraint` and `evaluate_rhs`, and `plugins/advection_upwind.cpp` still
  checks `dx` and CFL. Distinguish structural guarantees from physical
  restrictions: remove a check only after proving that the compiler or runtime
  enforces it, including after steering. Otherwise copying or deleting these
  checks can both be wrong.
- **Dimension handling by special case.** Both stock kernels now iterate
  coordinate axes via `pyquokka::for_each_axis` with `along<A, n>` /
  `neighbor<n>` offsets instead of per-dimension `#if` branches, but
  `plugins/advection_upwind.cpp` still defines its default `velocity` parameter
  with `#if (AMREX_SPACEDIM == 1) ... #else {1.0, 0.0}` (which assumes 2D in
  the `#else` branch). Agents should keep kernels and defaults
  dimension-agnostic rather than introducing 1D/2D special cases.
- **Redundant work in the inner loop.** The hydro face kernel used to convert
  four conserved states to primitives for every face in every direction,
  about 4 × `AMREX_SPACEDIM` conversions per cell per stage. It now converts
  each cell once per stage in a `pyquokka::derive_cells` pass, and
  reconstructs each cell once per axis in another (ADR 0007), as Quokka does.
  Its `.timestep()` callback still converts every cell again,
  because scratch is not shared between callbacks. An operator with a more
  expensive EOS or a radiation closure should use the same single pass.
- **Positional indexing.** User-authored code must not index by position
  (ADR 0008). All five in-tree plugins now avoid positional indexing (including
  `plugins/diagnostic_conserved_mass.cpp`, which uses `for_each_level`,
  `read_scalar`, and `reduce_uncovered`), though loop tokens (`i()`, `j()`,
  `k()`) and `geometry.hpp` (`operator[]`, `LevelGeometry::dx()`) still expose
  raw integer accessors.
- **NaN as an error channel.** `hllc_flux` returns a NaN flux for an
  inadmissible state. Under debug/opt-in contract auditing
  (`PYQUOKKA_AUDIT_CONTRACTS=1`) the runtime aborts on non-finite flux output,
  but in unaudited release runs that NaN still enters the stage update silently.
  Detecting and handling inadmissible states belongs to the runtime (the planned
  first-order flux correction and retry), not to a convention hidden in a
  kernel.
- **Declarations repeated in several places.** `typed_task(...)` (ADR 0003)
  eliminated capturing `Field` handles into every lambda and unified serialized
  task contracts with typed views, but each component still lists the same
  Fields across `.field(...)`, `.provides({...})`, `typed_task(...)`, and
  `.expose_field(...)`, and still captures parameter handles into each
  callback. Agents will repeat this, and copies can still drift apart.

Mitigations:

- Have a domain expert write two short reference Method-of-Lines Operators:
  hydro contributing a Transport Flux and an explicit, zero-footprint Local
  Source with an analytic solution. Under ADR 0001 the stage update alone
  creates next state. A stiff Local Update is not part of the current
  interface. Label approved examples in `docs/plugin-authoring.md` and
  `AGENTS.md`.
- Each prototype plugin starts with a warning that it is not a style
  reference. Keep these notices, `AGENTS.md`, and `plugins/README.md` in
  sync when a domain expert approves a canonical example.
- Write the idioms down: what the runtime guarantees, so a plugin need not
  check it; how to write dimension-agnostic stencils; when to use a separate
  primitive-variable pass; and how to report inadmissible states.
- Move remaining guarantees out of plugins and into the runtime, so that the
  shortest correct plugin is also the one an agent will copy. Typed views and
  the runtime binder already enforce view validity, component counts, and
  matching view regions; parameter and periodicity invariants that belong in
  the compiler or runtime should follow.
- When a kernel is ported from Quokka, treat Quokka's human-written code as
  the reference. Record the source commit and what was left out, as
  `include/pyquokka/hydro/ideal_gas_hllc.hpp` already does.

## 2. Hydro accuracy is not measured

`tests/cpp/test_execution_runtime.cpp` checks first-order convergence of 1D
periodic sine advection. The hydro property tests below cover invariants,
not convergence or wave speeds.
`tests/test_hydro.py` checks that a declaration exists, that a uniform state
is preserved, that mass is conserved across an AMR interface, and that a
non-periodic domain is rejected. Many wrong schemes pass all of these. A
scheme with zero flux, a first-order scheme mislabeled as PLM, or a scheme
with the wrong wave speed conserves mass and keeps a uniform state uniform.
Agents optimize for passing the test suite. If the suite does not measure
accuracy, agents will not deliver it.

The stiffened-gas operator (`plugins/hydro_material.cpp`) is the exception:
`tests/test_mixture_hydro.py` measures second-order convergence to exact
nonlinear simple waves.

Mitigations: add convergence-order tests on smooth problems (the acoustic
wave, advection of a sine, manufactured solutions). Add Riemann-problem tests
against an exact solver (Sod, strong rarefaction, Mach 3 shock tube) with
error-norm thresholds. Add regression comparisons against Quokka output for
the same setup. Each new operator should come with at least one test that
fails when the operator is less accurate than claimed.

### Requirement: property-based tests for physics operators

Example-based tests only cover the states someone thought to write down.
Agents choose easy states, and the bugs that matter show up at the edges:
near-vacuum density, very low pressure, large density contrasts, Mach numbers
from about 0 to 100, and states that differ by 20 orders of magnitude. Every
physics operator, and every device function it is built from, must therefore
come with property-based tests. These tests generate many random admissible
inputs, including adversarial ones, and check that a stated invariant holds
for every one of them. When an input fails, it is shrunk to a minimal
counterexample.

Each operator should state which properties it promises in its header
comment, and its tests should check those properties. Properties to require
where they apply:

- **Positivity of reconstruction.** For every reconstruction method that is
  claimed to preserve positivity, positive cell data gives positive face
  values. Example: positive density and pressure in a PLM stencil, with any
  limiter, must give positive face density and pressure. Here the variables
  reconstructed matter: reconstructing primitive pressure preserves its
  positivity, but reconstructing total energy does not guarantee positive
  pressure. The test should cover the variables the method actually
  reconstructs. A method that cannot promise positivity (unlimited or WENO
  reconstruction, for example) must say so and rely on the runtime's
  inadmissible-state handling.
- **Local boundedness.** With a TVD-limited method, each face value lies
  between the values of the two cells next to that face.
- **Consistency.** A Riemann solver given the same state on both sides
  returns the physical flux, `F(U, U) = f(U)`. A Riemann solver or a
  reconstruction given a uniform stencil returns that uniform state
  unchanged.
- **Symmetry.** Reflect the stencil: reverse the cell order and negate the
  normal velocity. The mass, energy, and transverse-momentum fluxes should
  change sign, and the normal-momentum flux should stay the same. Rotating the
  state between directions should give the same rotated result in each
  direction. These catch mistakes in per-direction indexing such as the ones
  described in risk 1.
- **Galilean invariance** of the parts of a scheme that should have it.
- **Admissibility.** The output of a primitive-to-conserved round trip, the
  HLLC star states, and the result of a stage update with CFL at or below the
  stated limit are all admissible states.
- **Conservation.** For a Local Update that exchanges energy or momentum,
  the totals it is required to conserve stay the same to roundoff.

The hydro device functions in `include/pyquokka/hydro/ideal_gas_hllc.hpp` are
host-callable and depend on no mesh, so they can be tested this way without
building an AMReX hierarchy. The same pattern should apply to future
operators: put each operator's pointwise physics in free functions, and run
property tests on those functions. Then add a smaller set of property tests
that run through the runtime, so that the plugin's wiring (indexing, ghost
cells, direction offsets) is covered as well.

The project uses Hypothesis, calling the kernels through batched bindings in
`pyquokka._testing`. `tests/test_hydro_properties.py` shows the pattern, and
`docs/plugin-authoring.md` describes it. Generators must produce physically
scaled inputs, for example sampling density and pressure log-uniformly over
many decades, rather than uniformly. Uniform sampling almost never reaches
the cases that fail.

The first prototype of these tests, run on the stock hydro kernels, found two
defects that the example-based tests had missed. Both are pinned as strict
xfail tests. First, with contrasts near 1/ε, the MC limiter rounds the face
value to exactly zero. Second, near γ = 1 the HLLC wave-speed estimates can
place S* outside [S_L, S_R], which breaks reflection symmetry at O(1).
Sampling 2 million random pairs uniformly found the second defect in about
1.5 pairs per million. Hypothesis found it within 100 examples.

The runtime-level tests in `tests/test_runtime_properties.py` check transpose
equivariance and box-decomposition invariance for whole 2D runs. Before both
kernels were rewritten with `pyquokka::for_each_axis`, two per-axis indexing
mistakes were planted in the 2D build to verify the tests' sensitivity: the
hydro y-direction stencil offset was removed, and the advection `else`
direction branch was made to offset the wrong index. The transpose tests caught
both, while the existing `tests/test_hydro.py` passed with the hydro mistake in
place. The same tests will catch the 3D forms of these mistakes once a 3D build
exists.

## 3. Errors that only appear in configurations agents don't run

`.github/workflows/ci.yml` runs Nix checks on Linux and macOS, plus MPI
checks. `flake.nix` checks C++ in both dimensions, runs the full 1D Python
suite and selected 2D tests including hydro and runtime properties. The
Python MPI smoke tests in the flake run in the 1D branch. Passing a local
pytest run does not establish numerical agreement across dimensions, MPI
ranks, box decompositions, or regrids.

Mitigations: compare numerical results in serial and on two ranks in both
supported dimensions. Exercise multiple boxes, static AMR and dynamic
regridding to expose footprint, reflux, temporal FillPatch and reduction
errors. Provide one local command for the CI checks. Until then, report
exactly which configurations ran.

## 4. Declared contracts are only runtime-audited when enabled

A Task declares per-read `Stencil`s, typed reads, and flux/source
contributions. ADR 0003 added **contract sentinel auditing**
(`src/runtime/amr_execution.cpp`): it poisons out-of-footprint read ghosts
(per-axis), undeclared read components, and output contribution buffers with a
distinctive quiet-NaN sentinel before calling each operator, then checks that
declared outputs are finite and undeclared slices remain untouched. Auditing is
enabled automatically in debug builds (`!NDEBUG`, including native C++ tests
compiled with `-UNDEBUG`) and opt-in via `PYQUOKKA_AUDIT_CONTRACTS=1` in release
builds (`tests/test_hydro.py::test_stock_operators_pass_contract_audit` covers
both stock operators).

The remaining risk is coverage discipline: static stencil offsets and bounded
loop combinators (ADR 0005, ADR 0007) now catch ghost-stencil overreads through
typed views at compile time, but release builds run with auditing off by
default, so a new operator or path that lacks an explicit audited test (or a
debug-preset run) can still miss an output cell, emit a non-finite value, or
bypass typed views with a raw `amrex::Array4` silently on a single-box periodic
run.

Mitigations: require every new or modified physics operator to pass an explicit
`PYQUOKKA_AUDIT_CONTRACTS=1` test comparing bit-identical results against an
unaudited run, alongside multi-box and AMR tests.

## 5. GPU portability is assumed but never checked

The kernels use `AMREX_GPU_DEVICE` lambdas and `amrex::ParallelFor`, but every
build is CPU-only. Code that compiles and runs on the host but would fail on
a device passes every test. Examples are capturing host objects or `this` by
reference, using `std::vector` or virtual calls in a kernel, and calling
non-`constexpr` standard-library functions. Agents generate such code readily
and have no feedback that it is wrong.

`docs/architecture.md` and `AGENTS.md` explicitly defer GPU execution.
Before claiming support, add a CUDA or HIP build check and compare numerical
results on hardware with the CPU reference.

## 6. Proposals that read like specifications

`docs/physics-execution-design.md` (about 1,250 lines),
`docs/stronger-physics-contracts-design.md` (about 835 lines), and
`docs/cupy-dlpack-design.md` (about 1,035 lines) are long, detailed design
documents. An earlier review in `gaps.txt` uncovered several contradictions
between the first two—missing cross-partition read rules, an intent requiring
an EOS the runtime did not have, a missing timestep contract for Local Updates,
an integer-storage contradiction, and vocabulary drift. Those specific gaps
have since been reconciled, and the core framework of
`stronger-physics-contracts-design.md` has been accepted and implemented in
[ADR 0003](docs/adr/0003-stronger-physics-contracts.md), while its Phase 3/5
extensions and the other two documents remain unaccepted proposals. The
underlying risk remains: agents tend to treat any detailed document as an
authoritative specification and build to unaccepted ideas or silently resolve
ambiguities differently across sessions. All three documents explicitly carry
status banners.

Mitigations: retain the status banners, record resolved decisions as ADRs,
and link to them rather than restating the decisions. Keep
`docs/agents/domain.md` pointing at the architecture, glossary, and ADRs.

## 7. Framework growth ahead of physics

The remaining proposals add evolution families, effect signatures, carry
policies, conservation ledgers, and transactional retry. Abstractions designed
before their real users exist tend to match the physics an agent imagines, not
the physics Quokka actually needs (radiation subcycling, dual energy, FOFC and
retry, chemistry). Each extra layer also makes the canonical example harder to
read, which makes risk 1 worse.

`AGENTS.md` now requires a concrete physics consumer, and
[ADR 0003](docs/adr/0003-stronger-physics-contracts.md) landed its core
contract framework vertically with Euler hydro while deferring MHD, passive
scalar, retry, particle, and cosmology abstractions until their concrete
consumers arrive. Review the consumer and its tests with each new feature, or
agree on a staged plan with the maintainer before introducing an abstraction.

## 8. Ports from Quokka that lose pieces without saying so

When an agent ports a Quokka kernel, it tends to keep the part that is easy
to express in the new interface and drop the rest. The current hydro port
leaves out the multidimensional carbuncle sensor, dual energy, PPM, and FOFC.
It documents these omissions, but later ports may not. Behavior that differs
from Quokka is hard to notice without side-by-side runs.

Neither the gamma-law port nor the stiffened-gas port yet has an automated
side-by-side comparison against Quokka itself (they are currently tested
against exact analytical solutions and property tests in
`tests/test_hydro.py`, `tests/test_mixture_hydro.py`, and
`tests/test_material_properties.py`).

Mitigations: require every port to state its Quokka commit and list what it
omitted. Add a test that compares against Quokka on a shared problem.

## 9. Domain vocabulary drifting

`CONTEXT.md` defines the project's terms (Field, Resource, Task, Local
Source, Transport Flux, Execution Plan, and others). Agents tend to bring in
synonyms ("component", "kernel", "operator", and "task" used
interchangeably), or to give an existing term a second meaning (as `gaps.txt`
previously caught between the two design proposals). In a project whose main
idea is precise semantic typing, imprecise words lead to imprecise code.

Mitigations: keep the glossary current. In review, reject new terms that are
not in `CONTEXT.md`.

## 10. Breaking restart compatibility

Checkpoints record the canonical Execution Plan, extension hash, and build
identity. Even comment-only edits to compiled plugin sources change the
source hash and thus the build identity. Incompatible restarts are rejected.
A compiler refactor can change canonicalization, field ordering, or
parameter serialization. Every
test still passes, because the tests create fresh checkpoints, but every
existing checkpoint is now unusable. While this is a prototype the cost is
low, but the habit forms early.

Mitigations: keep a checked-in golden Execution Plan dump for each example,
and call out diffs in review. These fixtures detect plan drift, not changes
to the extension or build identity; report those separately.

## 11. More code than one reviewer can review

All commits come from one maintainer working with agents. Agents can produce
plausible C++ faster than one domain expert can review it closely, and the
mistakes that matter here are numerical, not syntactic. Examples are the time
centering of a flux under subcycling, a limiter applied to the wrong
variables, or a source term put in the flux path (see ADR 0001). The reasons
behind design choices also stay in agent sessions and never reach the
repository.

Mitigations: use the [PR checklist](.github/pull_request_template.md).
Separate mechanical changes from numerics, record decisions as ADRs, and
require a domain expert to review the numerical reasoning and evidence.
Before merging, check the method by hand or verify it with an independent
accuracy test as described in risk 2.
