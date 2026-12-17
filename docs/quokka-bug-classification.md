# Quokka Historical Bug Classification and Design Lessons

This document classifies real correctness bugs fixed in
[Quokka](https://github.com/quokka-astro/quokka) over an 18-month window
(**2025-06-16 through 2026-12-16**, spanning 772 commits on `development`) and
maps them onto the bug classes targeted by PyQuokka's implemented architecture
([Architecture](architecture.md),
[ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md),
[ADR 0003](adr/0003-stronger-physics-contracts.md)) and its remaining
unaccepted contract proposals
([Proposal: Stronger physics contracts](stronger-physics-contracts-design.md),
[Proposal: Heterogeneous physics execution](physics-execution-design.md)).

> **Status: Historical analysis and design motivation (not a specification).**
> Accepted PyQuokka invariants live in [Architecture](architecture.md),
> [`CONTEXT.md`](https://github.com/BenWibking/pyquokka/blob/main/CONTEXT.md),
> and [Architecture decision records](adr/overview.md). Unimplemented contract
> ideas referenced below remain proposals subject to
> [`AGENTS.md`](https://github.com/BenWibking/pyquokka/blob/main/AGENTS.md)
> (each new framework abstraction requires a concrete physics consumer).

## Why classify historical Quokka bugs?

PyQuokka's narrower, compiler-checked execution model carries real upfront cost:
new physics patterns must be represented in typed declarations, plan validation,
and the runtime rather than written directly in an application driver (see
[Comparison with Quokka, Uintah, and Parthenon](architecture-comparison.md)).
Inspecting Quokka's actual bug history tests whether those contracts target
**real, recurring failure modes**—and equally importantly, clarifies which bugs
**cannot** be prevented by contracts and must instead be caught by
property-based testing, convergence tests, and standalone kernel tests.

## Summary of bug classes

| Bug class | Representative Quokka commits (2025-06 – 2026-12) | Root pattern | PyQuokka status |
| --- | --- | --- | --- |
| **1. Canonical physical quantities** | `#1420`, `#1481`, `#1629`, `#1635`, `#1886`, `#1960`, `#2044`, `#2157`, `#2158` | Raw `Real` / packed indices allow forgetting $E_\mathrm{mag}$ in energy recovery, mixing time points with durations, or mixing grid and particle frames. | **Core implemented ([ADR 0003](adr/0003-stronger-physics-contracts.md)):** nominal `Quantity`/`Vec3Quantity` (`hydro::{Density, Momentum, TotalEnergy, InternalEnergy, Pressure}`, `AbsoluteTime`/`Duration`, `GridVelocity`/`ParticleVelocity`) and authoritative hydro conversions (`recover_internal_energy`, `ideal_gas_pressure`) are implemented; MHD (`mhd::TotalEnergy`), comoving adapters, and particle consumers remain deferred. |
| **2. Schema-complete update effects** | `#1658`, `#1708`, `#1900`, `#1940`, `#1977`, `#2084`, `#2242`, `#2273`, `#2317` | Adding a physics component or scalar leaves transport, BCs, exchanges, CFL checks, initializers, or FOFC fallbacks silently incomplete. | **Partial ([ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md), [ADR 0003](adr/0003-stronger-physics-contracts.md)):** `Transport Flux` vs. `Local Source` separation, contribution isolation, and non-default-constructible fixed-arity effect bundles (`EulerFaceFlux`, `FluxOf<T>`, `RateOf<T>`) are implemented; schema-expanded `Effect Signature`s, `CarryPolicy`, exchanges, and fallback substitutability remain proposed. |
| **3. Lifecycle, staging, epochs, and restart** | `#1343`, `#1631`, `#1649`, `#1703`, `#1894`, `#1961`, `#2032`, `#2089`, `#2241`, `#2327` | Wrong stage time on face fields, missing admissibility/regrid ordering, detached post-regrid particle layouts, retry rollback leaks, and ghost/param drift on restart. | **Core implemented ([ADR 0003](adr/0003-stronger-physics-contracts.md)):** runtime owns stage times (`StageTimeId`), plan-visible `Lifecycle Predicate`s (`GhostsValid`, `CandidateValidated`, `HierarchySynchronized`, `CommittedStepStart`), `HierarchyEpoch`-checked synchronized read views, side-effect-free plotfiles, and exact restart provenance; transactional retry and particle/potential attachment predicates remain proposed. |
| **4. Spatial layout, ghosts, and MPI** | `#1227`, `#1263`, `#1278`, `#1589`, `#1657`, `#1660`, `#1764`, `#1775`, `#1825`, `#1964`, `#2146` | Ad-hoc packed layouts, wrong axis/sign offsets on faces/edges/projections, uninitialized scratch or boundary ghosts, stream races, and rank-local MPI results. | **Core implemented ([ADR 0003](adr/0003-stronger-physics-contracts.md)):** packed offsets are hidden behind `typed_task` views (`CellReadView`, axis-typed `FaceFluxView`/`DirectionalFluxView`), per-resource per-axis `Stencil`s lower to `ghost_axes`, debug/opt-in NaN contract auditing (`PYQUOKKA_AUDIT_CONTRACTS=1`) checks ghost/output boundaries, `GlobalCellIndex`/`LocalCellIndex` separate index spaces, and `DiagnosticInvocation` enforces `HierarchyReduction`/`IoProcessorResult`; face/edge evolved state views remain proposed for MHD. |
| **5. Numerical & algorithmic defects (outside contracts)** | `#1372`, `#1485`, `#1720`, `#1875`, `#1997`, `#2085`, `#2246`, `#2338` | Wrong coefficients/formulas, EOS or weak-$B$ degeneracies, floating-point non-associativity breaking symmetry, and broken IEEE 754 NaN checks. | **Testing boundary:** contracts cannot prevent these; PyQuokka relies on Hypothesis property tests, FPE traps, symmetry/equivariance tests, and kernel unit tests. |

---

## Class 1: Canonical physical quantities

In [Proposal: Stronger physics contracts](stronger-physics-contracts-design.md#addition-1-canonical-physical-quantities),
this class covers errors where physically distinct quantities share the same
floating-point representation (and often the same physical units), allowing
kernels to substitute one for another silently.

### 1a. Inconsistent energy decomposition under MHD

This was the single most persistent cross-physics bug family in Quokka over the
18-month window. Under MHD, `energy_index` stores total energy
$E_\mathrm{tot} = E_\mathrm{int} + E_\mathrm{kin} + E_\mathrm{mag}$, whereas
non-MHD code historically computed $E_\mathrm{int} = E_\mathrm{tot} - E_\mathrm{kin}$
or rescaled `energy_index` proportionally with mass density. Because every
energy is a plain `amrex::Real` accessed by component index, adding MHD required
finding and updating every call site across hydro, cooling, particles,
diagnostics, and AMR hooks manually—resulting in **seven separate bug-fix PRs
over nine months**:

- **`f62273c632` (2025-11-10, #1420)** — *Adding magnetic energy to energy calculations in hydro*: `src/hydro/hydro_system.hpp` omitted $E_\mathrm{mag}$ in core hydro energy calculations.
- **`13187d94d3` (2025-12-15, #1481)** — *Fix ComputeSoundSpeed for particles with MHD*: `ComputeSoundSpeed` in the particle creation path failed to subtract $E_\mathrm{mag}$ before calling the EOS.
- **`98b05cacbf` (2026-05-13, #1886)** — *Fix resampled cooling internal energy with MHD*: `ResampledCooling::computeCooling` (`src/cooling/ResampledCooling.hpp`) recovered $E_\mathrm{int}$ without subtracting $E_\mathrm{mag}$, miscomputing cooling rates whenever plasma $\beta \lesssim 1$.
- **`689856474d` (2026-07-06, #1960)** — *Fix derived temperature output in DiskGalaxy*: derived `temperature` output in plotfiles and slices omitted $E_\mathrm{mag}$, overestimating gas temperature wherever magnetic energy was non-negligible.
- **`da5cc6075d` (2026-07-07, #2044)** — *Fix MHD temperature floor in EnforceLimits*: `HydroSystem::EnforceLimits` passed $E_\mathrm{tot} - E_\mathrm{kin}$ to the EOS (treating magnetic energy as thermal energy and masking cold cells), and when the floor did trigger, overwrote $E_\mathrm{tot}$ with $E_\mathrm{kin} + E_\mathrm{int,floor}$, discarding $E_\mathrm{mag}$.
- **`87e8294141` (2026-08-10, #2157)** — *Preserve magnetic energy in gas total energy at particle creation*: `SinkCreationHelpers::initializeSinkLikeParticles` and `StochasticStellarPop` rescaled `energy_index *= factor` while holding $B$ fixed, destroying a fraction $(1 - \text{factor}) E_\mathrm{mag}$ of cell magnetic energy.
- **`6b64d573d7` (2026-08-25, #2158)** — *Fix gas internal energy when MHD is enabled: subtract magnetic energy at all reconstruction sites*: a codebase-wide audit still uncovered four more broken sites: `QuokkaSimulation::printCellProperties`, `particle_deposition.hpp` (`addCompositeBufferToState` and `addThermalOnlyBufferToState`, which under-limited SN momentum deposition and wrote $E_\mathrm{int} + E_\mathrm{mag}$ into `internalEnergy_index`), and `particle_accretion.hpp` (`UpdateHydroState` rescaled `energy_index` by the accretion factor, causing spurious cooling proportional to the accreted mass fraction). The PR also noted one remaining site (`PreInterpState`/`PostInterpState` during AMR interpolation) that could not be fixed without changing `simulation.hpp`'s interpolation-hook signature.

### 1b. Same-unit, different-meaning quantities (time kinds and reference frames)

Dimensional analysis alone is insufficient when two quantities have identical
units but incompatible physical meaning or reference frame:

- **`0d67f0b81b` (2026-02-03, #1629)** — *`[CRITICAL]` Fix death time bug in SF*: in `src/particles/particle_creation.hpp`, a star's `death_time` component (an absolute simulation timestamp) was initialized to `interpolate_death_time(mass)` (a stellar lifespan/duration) without adding `current_time`. As a result, `SNProgenitor` particles immediately exploded as supernovae on the step after formation.
- **`d8758882bc` (2026-02-07, #1635)** — *Fix Galilean Invariance Bug in Sink Accretion*: `compute_Mdot_and_r_K` in `src/particles/particle_accretion.hpp` evaluated the Bondi–Hoyle inflow speed $v_\infty$ using the gas velocity in the grid frame instead of relative to the sink particle, suppressing accretion for fast-moving sinks and breaking Galilean invariance.

### Lessons for PyQuokka

- **Do not rely on conventions or manual sweeps for energy recovery.** Give
  `HydroTotalEnergyDensity` ($E_\mathrm{int} + E_\mathrm{kin}$) and
  `MhdTotalEnergyDensity` ($E_\mathrm{int} + E_\mathrm{kin} + E_\mathrm{mag}$)
  distinct nominal Semantic Types, disallow dimensionless scalar rescaling on
  `MhdTotalEnergyDensity`, and require EOS/cooling callbacks to accept
  `InternalEnergyDensity` produced only through each energy type's
  authoritative conversion (with no public constructor from raw `Real`).
- **Distinguish affine points from deltas and frames in the type system.**
  `AbsoluteTime` vs. `Duration` and `GridFrame` vs. `ParticleFrame` velocity
  prevent `#1629` and `#1635` at compile time without runtime overhead.
- **Pair frame types with runtime invariance tests.** Galilean-invariance tests
  (like the boosted check added in `#1635`) remain valuable verification for
  constitutive formulas inside a kernel.

---

## Class 2: Schema-complete update effects, carried fields, and fallback substitutability

In [Proposal: Stronger physics contracts](stronger-physics-contracts-design.md#addition-2-schema-complete-update-effects),
this class covers errors where an operation updates or handles only a subset of
the active physics schema—silently dropping passive scalars, radiation fields,
timestep terms, or coupled fallback fluxes.

### 2a. Omitted fields and passive scalars across transport, boundaries, exchanges, and limits

- **`eee4433864` (2026-05-20, #1900)** — *Include passive scalar fluxes in LLF MHD*: `LLF_MHD` (`src/hydro/LLF_mhd.hpp`) copied conserved hydro and magnetic components into `u_L`/`u_R` but omitted the loop over `N_scalars`, silently dropping passive scalar fluxes.
- **`56043e5b00` (2026-06-21, #1977)** — *Scale passive scalars on sink particle creation*: `SinkCreationHelpers::initializeSinkLikeParticles` rescaled gas density, momentum, and energies when removing mass into a sink particle, but left passive scalar partial densities unchanged—artificially inflating scalar mass fractions.
- **`f6c04c5d1e` (2026-03-02, #1708)** and **`27f1902c56` (2026-11-19, #2317)** — *Fix passive scalar handling / Fill radiation variables in diode boundary conditions*: `setDiodeBCLo`/`setDiodeBCHi` (`src/simulation.hpp`) originally filled only core hydro variables. Passive scalars were missing until `#1708`; radiation energy and flux groups remained unwritten until `#2317`, leaving radiation ghost cells uninitialized and causing `Eint = -nan` on the first radiation step of a 2-group FUV+LW run. (`#2317` noted that dust variables were still not filled by the diode BC.)
- **`250ceec4bd` (2026-02-20, #1658)** — *Add Passive Scalar Support to Supernova Feedback*: besides lacking scalar deposition, `particle_deposition.hpp` indexed `count_comp` using `Physics_NumVars::numHydroVars` instead of `HydroSystem<problem_t>::nHydroScalars_`, causing the SN deposition buffer to overwrite a passive scalar slot.
- **`620b30b268` (2026-09-09, #2242)** — *Fix maxSignalSpeedLocal: include MHD and dust signal speeds*: Quokka maintained two separate signal-speed paths—`ComputeMaxSignalSpeed` (used before the step) and `maxSignalSpeedLocal` (used by post-update `isCflViolated`). The second path only computed gas sound speed plus velocity, silently ignoring MHD fast magnetosonic speeds and dust speeds so the post-update CFL check could accept unstable steps.
- **`938a9f84aa` (2026-09-09, #2273)** — *Zero sink-particle accumulator components at birth*: `#1746` added angular-momentum components (`Lx`, `Ly`, `Lz`) accumulated with `+=` during accretion without initializing them at either particle-birth path. Host memory happened to be zeroed (hiding the bug in CPU CI), whereas recycled HIP GPU arena memory contained NaN payloads and aborted `ParticleSink` with `Lx=-nan`.

### 2b. Non-substitutable fallback / repair paths (FOFC)

- **`9477daaec2` (2026-07-12, #2084)** — *Fix FOFC fallback: include resistive energy flux*: in `src/QuokkaSimulation.hpp`, first-order flux correction (`FOFC`) built a resistive fallback EMF (`ec_emf_components_fo`) but never applied `MHDSystem::AddResistiveEnergyFlux()` to `FOfluxArrays`. On any troubled cell where FOFC fired, the magnetic field underwent resistive decay while the energy equation silently reverted to ideal MHD, dropping Joule heating and violating energy conservation.
- **`730761843b` (2026-06-09, #1940)** — *Fix interpolation order of the EMF-FOFC fallback*: the FOFC fallback EMF called `ComputeEMF` with the user's high-order reconstruction order (e.g., order-5 PPM-EP) instead of piecewise constant (`reconstructionOrder=1`), violating the first-order guarantee of the fallback path.

### Lessons for PyQuokka

- **Expand effect signatures against the active `Field` schema.** A transport
  `Task`, boundary handler, or coupled gas–particle exchange should receive a
  schema-expanded bundle (with explicit `CarryPolicy` for passive scalars), so
  installing a new conserved or carried `Field` fails compilation or plan
  validation wherever it lacks a disposition.
- **Require primary and fallback `Effect Signature` equality.** A repair-capable
  `Task` (or compiler-derived repair closure, as proposed in
  [Proposal: Heterogeneous physics execution](physics-execution-design.md#first-order-flux-correction))
  must supply a fallback covering the exact same `Transport Flux` set as the
  primary path, preventing `#2084`-style silent physics drops.
- **Keep one authoritative timestep constraint per `Task`.** Evaluating a
  `Task`'s single declared `.timestep()` hook both pre-step and (if desired) on
  post-update candidates eliminates `#2242`-style drift between duplicate CFL
  checks.
- **Zero-initialize runtime-owned contribution and accumulator storage.**
  PyQuokka already provides private, zeroed contribution buffers for every
  `Transport Flux` and `Local Source` invocation; future particle state must
  enforce complete initialization at birth rather than leaving trailing real
  components indeterminate on GPU arenas.

---

## Class 3: Lifecycle predicates, stage-time binding, hierarchy epochs, retry, and restart

In [Proposal: Stronger physics contracts](stronger-physics-contracts-design.md#addition-3-lifecycle-and-spatial-typestates),
this class covers state-version ordering, time consistency, hierarchy-layout
validity across regrids, atomic commit/rollback, and restart compatibility.

### 3a. Mismatched stage-time binding

- **`c7977d9acc` (2026-02-25, #1703)** — *Fix to boundary fill in MHD at RK2*: in `QuokkaSimulation::advanceHydroAtLevel`, the second RK2 stage filled cell-centered ghosts (`state_inter_cc_`) at `time + dt_lev`, but filled face-centered MHD ghosts (`state_inter_fc_`) at `time`—feeding temporally inconsistent cell and face states into the same stage evaluation.

### 3b. Missing lifecycle ordering and admissibility preconditions

- **`aa72dd8b9f` (2026-02-03, #1631)** — *Call FixupState before particle operations*: particle creation and feedback executed before `FixupState(lev)`, allowing `LowMassComposite` stars to form in cells below the temperature floor.
- **`8c3d5cc264` (2026-10-07, #2327)** — *Regrid before synchronized timestep calculation*: when AMR subcycling was disabled, scheduled regridding ran *after* timestep computation. Newly created fine levels inherited the coarse timestep without contributing their own CFL constraint (exceeding radiation substep limits), and particle kicks could read stale fine-level gravitational potential until potential recalculation was also tied to regridding.

### 3c. Hierarchy-epoch invalidation and regrid state loss

- **`2bddc5bd7c` (2026-07-13, #2089)** — *Reattach particles to simulation class after restart refinement*: universal restart refinement temporarily assigned checkpoint geometries and layouts to `AmrParticleContainer`, detaching it from `AmrCore::GetParGDB()`. After a later AMR regrid, the particle container held a stale `BoxArray` and `DistributionMapping` from the prior layout generation, causing invalid memory accesses.
- **`16fbbd8afa` (2026-09-09, #2241)** — *Fix RemakeLevel: preserve fine MHD face field on regrid*: `RemakeLevel` rebuilt face-centered MHD data via coarse-only `FillCoarsePatchFaceArray` instead of merging existing fine data with coarse interpolation (`FillPatchTwoLevels` with `face_divfree_interp`). Even a decomposition-only regrid collapsed fine magnetic structure to the coarse mean, losing ~8% of magnetic energy.
- **`a9b1c25efa` (2026-06-21, #1961)** — *Ensure sink particles stay on finest AMR level in all cases*: under subcycling (`do_subcycle=1`, `max_level >= 2`), a level-$L$ regrid held level $L$ fixed while rebuilding $L+1$, trapping `ForceFinestLevel` sink particles near patch boundaries off the finest level and breaking mass conservation; in addition, particle-driven cell tags were silently dropped across MPI ranks when a particle's projected cell belonged to a different rank until `amrex::AllGatherBoxes` was added.

### 3d. Retry rollback leakage and checkpoint/restart corruption

- **`d11687870e` (2025-09-28, #1343)** — *Rewrite hydro retry algorithm*: the previous retry loop updated flux registers and tracer particles during tentative substeps and had to back up and restore them on failure. Rewriting retry so flux registers and tracers update only upon substep acceptance removed rollback leakage and reduced memory footprint.
- **`d9c422e884` (2026-05-19, #1894)** — *Fix checkpoint/restart ghost cell corruption*: checkpoint correctness had silently depended on plotfile generation mutating `state_new_cc_`/`state_new_fc_` ghost cells as a side effect. Without a preceding plotfile, stale ghost cells written into checkpoints migrated into valid cells upon re-boxed restarts. Fixing it required zero-ghost checkpoint writes, valid-cell-only `ParallelCopy` on restart, explicit post-restart ghost fills, and making plotfiles side-effect-free.
- **`aab92a3bdc` (2026-02-12, #1649)** and **`234a1bc96f` (2026-07-02, #2032)** — *Restart parameter and hierarchy-depth mismatches*: restarts silently used default particle parameters instead of re-reading them (`#1649`), and did not reject checkpoints whose finest level exceeded `amr.max_level` before allocation (`#2032`).

### Lessons for PyQuokka

- **What PyQuokka already prevents today:**
  - `RunSession` owns `Runge-Kutta Stage` creation and `StageTimeId` bindings centrally, so plugins never pass raw `time` or `time + dt` arguments to `FillPatch`.
  - Schedule validation enforces plan-visible `Lifecycle Predicate`s (`GhostsValid`, `CandidateValidated`, `HierarchySynchronized`, `CommittedStepStart`).
  - Plotfiles, diagnostics, and checkpoints consume a borrowed, read-only, `HierarchyEpoch`-checked `SynchronizedHierarchyView` that aborts if accessed after regridding and never mutates state or fills ghosts (`#1894`-style side-effect coupling is impossible).
  - Checkpoint verification checks build identity, canonical `Execution Plan` (including `max_level` and every parameter), and steering history *before* reading `Field` data (`#1649`, `#2032`).
- **What must co-land in vertical slices with MHD, particles, or retry:**
  - Bind cell- and face-centered stage inputs to a single stage-time identity (`#1703`).
  - Extend `Lifecycle Predicate`s and `HierarchyEpoch` enforcement to `Admissible`, post-regrid potential recalculation, and particle container attachments (`#1631`, `#2089`, `#2327`).
  - Drive regridding from per-`Field` `AmrPolicy` (already a structured enum on `Field`, so face-centered fields will preserve fine coverage via divergence-preserving two-level fill, `#2241`).
  - Keep retry strictly transactional on private candidates, committing flux-register and particle updates only on `Level Step` acceptance (`#1343`).

---

## Class 4: Spatial layout, staggering, ghost/scratch regions, and MPI reductions

In [Proposal: Stronger physics contracts](stronger-physics-contracts-design.md#structured-spatial-layout),
this class covers centering/axis confusion, packed component collisions,
uninitialized ghost or intermediate scratch regions, and rank-local vs.
hierarchy-global parallel reductions.

### 4a. Centering, staggering, axis-offset, and packed-layout errors

- **`6aac340d16` (2025-08-26, #1278)** — *Fix b-field indexing during reconstruction*: face-centered orthogonal $B$-field components piggybacked on the cell-centered conserved-state interpolation buffer; enabling more than one passive scalar shifted component offsets and corrupted the Riemann-solver $B$-field inputs.
- **`260ca14388` (2026-06-19, #1964)** — *Fix EMF averaging: gather edge wave speeds from straddling faces*: `EMFAverage_LondrilloDelZanna2004` offset along the parallel axis instead of the transverse axis, and `EMFAverage_Balsara2025` used the wrong sign along the transverse axis—breaking point-reflection symmetry in Orszag–Tang while still passing 1D shock-tube and wave-convergence checks.
- **`8797a73b19` (2026-04-01, #1764)** — *Fix bugs in x- and y-direction projections*: `ComputePlaneProjectionFromMultiFab` (`src/io/projection.hpp`) `ParallelCopy`'d a collapsed 3D plane directly into a 2D transposed `BoxArray`, which silently failed along `x` and `y` while working by coincidence along `z` (where the collapsed axis was already index 2).

### 4b. Uninitialized ghost/scratch boxes and ghost-width mismatches

- **`33d7c2a55c` (2026-04-26, #1825)** — *Fix MHD EMF reconstruction boxes*: in the `FelkerStone2017` `cc -> fc -> ec` reconstruction pipeline (`src/hydro/mhd_system.hpp`), the intermediate face reconstruction did not populate all cells read by the subsequent edge reconstruction, causing uninitialized reads. The fix explicitly separated physical output boxes from directional PPM scratch boxes.
- **`cb0fed04ce` (2026-02-21, #1660)** — *Fix NaN assertion failure in `phi_extended` ghost cells*: AMReX's `MLMG` Poisson solver left physical-boundary ghost cells of gravitational potential `phi` undefined after solving, and `setFunctorParticleAccel` was a no-op; on multi-GPU non-periodic runs (`TallBoxSf`), `kickParticlesAllLevels` read NaN from physical-boundary ghosts.
- **`cc60d6b301` (2025-07-16, #1227)** and **`9581e68268` (2026-04-01, #1775)** — *Ghost-width and domain-size validation*: running with `ncells < nghost_cc_` caused out-of-bounds ghost fills (`#1227`), and hard-coded ghost widths had to be replaced with method-derived `nghost_cc_`/`nghost_fc_` (`#1775`).

### 4c. GPU stream races and MPI rank-local reductions

- **`828b601286` (2025-08-25, #1263)** — *Fix race conditions in ComputeEMF*: per-box `MFIter` loops in `ComputeEMF` launched into multiple GPU streams that raced ahead of default-stream whole-`MultiFab` hydro kernels whenever a GPU owned multiple boxes.
- **`196d1c8be0` (2026-08-08, #2146)** — *Fix HydroWaveConvergence: broadcast run_sim status across MPI ranks*: `fextract()` gathered the comparison profile only onto rank 0, but pass/fail was computed independently on every rank without broadcasting—causing non-root ranks to disagree and abort `mpirun`.
- **`7b049fda14` (2026-02-21, #1657)** and **`ae65935704` (2026-01-21, #1589)** — *MPI projection and global diagnostic counter bugs*: an MPI bug in plane projections at large scale (`#1657`, requiring an upstream AMReX fix) and a global supernova counter `sn_count_` that was never updated and stayed 0 (`#1589`).

### Lessons for PyQuokka

- **Hide packed layout completely.** PyQuokka's `Field` handles, `typed_task`
  bindings, and concrete typed views (`CellReadView`, `FaceFluxView`,
  `DirectionalFluxView`, `CellRateView`) prevent `#1278`-style component-offset
  collisions between physics modules.
- **Audit declared footprints in debug runs (implemented in [ADR 0003](adr/0003-stronger-physics-contracts.md)).**
  PyQuokka derives per-axis ghost widths (`ghost_axes`) from per-resource
  `Stencil`s, and debug builds (`!NDEBUG`) or release runs with
  `PYQUOKKA_AUDIT_CONTRACTS=1` poison out-of-footprint read ghosts, undeclared
  read components, and output contribution buffers with a quiet-NaN sentinel—catching
  `#1825` and `#1660`-style uninitialized/overread bugs immediately.
- **Type spatial axes, coordinates, and hierarchy reductions.** Axis-tagged
  `FaceFluxView<FluxT, Axis>` / `DirectionalFluxView`, `for_each_axis`, typed
  `GlobalCellIndex`/`LocalCellIndex`/`BoxCoordinates`/`LevelGeometry`, and
  runtime-owned `HierarchyReduction` / `IoProcessorResult` diagnostic results
  are implemented (`#1964`, `#1764`, `#2146`); face/edge evolved-field read
  views (`FaceReadView`, `EdgeReadView`) will co-land with MHD.
- **Exercise multi-box, multi-rank, and transpose/symmetry invariants in CI.**
  Single-box CPU runs miss `#1263` (multi-box GPU stream races), `#1964` (2D
  point-reflection asymmetry), `#1764` (non-`z` axis bugs), and `#2146`
  (non-root MPI rank divergence).

---

## Class 5: What contracts *cannot* prevent (numerical & algorithmic defects)

As stated in the [Non-goals](stronger-physics-contracts-design.md#non-goals) of
the stronger-contracts proposal, no type system or plan validator proves that a
numerical formula implements the right PDE, handles floating-point corner cases,
or preserves discrete symmetry. Quokka's 18-month history contains clear
examples of this boundary:

- **Wrong mathematical coefficients or derivations:**
  - **`feb8023ad1` (2026-07-12, #2085)** — *Fix resistive energy flux averaging*: `AddResistiveEnergyFlux` used an averaging coefficient of `0.25` instead of `0.5`. The integration test (`MHDResistiveDiffusion`) failed to catch it because its test setup was not in mechanical equilibrium; the fix added Quokka's first standalone kernel unit test (`MHDResistiveEnergyFluxKernel`), which fails with `rel_err = 0.5` when the bug is reintroduced.
  - **`2f7451d6ba` (2026-03-10, #1720)** — *Fix dust stopping time calculation*: a missing $\gamma$ factor in the supersonic correction to `ComputeReciprocalStoppingTimeKwok`, inherited from a typo in a published paper.
  - **`76c41c420b` (2026-10-30, #2338)** — *Fix HLLD carbuncle sensor*: scaling the carbuncle indicator by the total-pressure jump could suppress and flip the sign of pressure-driven fluxes (mirroring `#2318` in HLLC).
- **Degenerate regimes and floating-point corner cases:**
  - **`c8e0bcce71` (2026-09-09, #2246)** — *Isothermal EOS divides by zero in MHD Riemann solvers*: `HLLD` and `LLF_MHD` evaluated `P / (gamma - 1)` when `gamma = 1`, triggering FPE traps even though the value was unused.
  - **`3f91182e85` (2025-12-05, #1485)** — *Small B-field degeneracy in HLLD*: an ad-hoc weak-field branch collapsed double-star states to single-star states, producing unphysical fluxes in non-smooth weak-field regions.
  - **`e0745b5b89` (2026-01-01, #1372)** — *HLLD pressure scaling for low-Mach flows*: low-Mach dissipation error fixed by porting HLLC's pressure correction to HLLD.
- **Floating-point non-associativity breaking discrete symmetry:**
  - **`cd2dc76b55` (2026-07-10, #1997)** — *Fix MHD symmetry: bit-exact WENO, EMF, and HLLD sums*: unpaired summation order in `ComputeWENOMoments`, `EMFAverage_Balsara2025`, and HLLD's double-star $\mathbf{v}\cdot\mathbf{b}$ term seeded finite-precision asymmetry that grew into visible plasmoid drift in 1024² Orszag–Tang runs.
- **Silent failure of hand-written debug checks:**
  - **`eb7a6279b0` (2026-05-09, #1875)** — *Fix NaN assertions that never fired*: `AMREX_ASSERT(x != NAN)` always evaluates to `true` under IEEE 754, silently turning NaN guards in `RadSystem::ComputeRadPressure` and `testParticleSink` into no-ops until replaced with `std::isfinite`.

### Lesson for PyQuokka

Typed contracts and property-based testing are **complementary, not
interchangeable**:

1. **Contracts** eliminate structural, semantic, completeness, and lifecycle
   wiring errors (Classes 1–4) before a long AMR run starts.
2. **Standalone kernel tests + Hypothesis property tests + FPE traps** (see
   [Testing physics operators](plugin-authoring.md#testing-physics-operators)
   and [`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md#2-hydro-accuracy-is-not-measured))
   catch wrong formulas, degenerate regimes ($\gamma \to 1$, $B \to 0$, low
   Mach, extreme contrasts), reflection/rotation/transpose asymmetry, and
   non-convergent schemes (Class 5).

---

## Practical guidance for PyQuokka development

When extending PyQuokka beyond its current 1D/2D explicit hydro prototype, use
Quokka's historical bug frequency as a feature-gating checklist (in line with
[`AGENTS.md`](https://github.com/BenWibking/pyquokka/blob/main/AGENTS.md),
landing each contract alongside its first real physics consumer rather than
speculatively):

1. **Before adding MHD:** require distinct nominal `HydroTotalEnergyDensity`,
   `MhdTotalEnergyDensity`, and `InternalEnergyDensity` types with
   authoritative per-type energy recovery and no dimensionless rescaling on
   `MhdTotalEnergyDensity` (`#1420`–`#2158`), axis-typed face/edge layouts
   (`#1278`, `#1964`), single stage-time binding for cell + face state
   (`#1703`), and divergence-preserving fine-data retention on regrid
   (`#2241`).
2. **Before adding passive scalars or non-periodic BCs:** require
   non-default-constructible fixed-arity return structs plus mandatory
   per-element combinators and debug NaN poisoning for runtime-cardinality
   families so transport, boundary fills, and exchanges cannot silently omit
   an active `Field` (`#1708`, `#1900`, `#1977`, `#2317`).
3. **Before adding FOFC or timestep retry:** require primary/fallback
   `Transport Flux` effect-signature equality and transactional
   private-candidate commits that touch flux registers and particle state only
   on acceptance (`#1343`); coupled constrained-transport + resistive-energy
   fallback substitutability (`#2084`) is deferred until constrained transport
   and resistive MHD are designed.
4. **Before adding particles:** require `AbsoluteTime` vs. `Duration` and
   `GridFrame` vs. `ParticleFrame` quantity types (`#1629`, `#1635`),
   `Admissible` pre-particle ordering (`#1631`), `Hierarchy Epoch` attachment
   validation across regrids/restarts (`#2089`), complete birth initialization
   (`#2273`), and explicit conservation ledgers (`#1977`, `#2157`, `#2158`).
5. **For every physics kernel:** pair the contract with standalone host-callable
   kernel unit tests (`#2085`), Hypothesis property tests covering positivity,
   symmetry, Galilean invariance, and extreme regimes (`#1372`, `#1485`,
   `#1997`, `#2246`), FPE traps, and NaN-poisoned ghost/footprint checks in
   debug mode (`#1660`, `#1825`).
