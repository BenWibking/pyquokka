# Proposal: CuPy and DLPack GPU callback integration

> **Status: Proposal for review (not implemented).** This document is **not** an
> accepted specification and does not describe PyQuokka's current compiler,
> bindings, or runtime. Authoritative behavior is documented in
> [Architecture](architecture.md), [Domain vocabulary](developer/glossary.md),
> [ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md),
> [ADR 0002](adr/0002-bounded-amr-subcycles.md), and
> [ADR 0003](adr/0003-stronger-physics-contracts.md). Production GPU execution
> and 3D builds remain deferred in the current prototype.

This document proposes integrating **CuPy** and **DLPack** across PyQuokka's
`nanobind` C++/Python boundary so user case files can run JIT-compiled and
vectorized GPU code on both **NVIDIA (CUDA)** and **AMD (ROCm/HIP)** GPUs
while keeping **NumPy** as the zero-dependency CPU backend.

The motivating requirement is **refinement tagging** from Python case files,
which must execute on the GPU during dynamic AMR regridding without copying
distributed mesh levels back to the host. Because adopting CuPy + DLPack
establishes a full GPU array-interchange substrate, this proposal uses the same
mechanism uniformly for:

1. **refinement tagging** (pointwise and stencil JIT kernels);
2. **Field initialization** (including multi-component and GPU-generated initial
   conditions);
3. **custom diagnostics in Python** (read-only synchronized hierarchy views
   with coverage masks and MPI reductions); and
4. **future particle initialization** (a forward-compatible pure-SoA buffer
   contract deferred until particle collections exist in the runtime).

---

## Decision summary

PyQuokka should expose callback-scoped AMReX device buffers to Python via
**zero-copy DLPack** (`nanobind::ndarray`) and provide a **single-source
portable Python authoring layer** (`pyquokka.xp`, `@qk.fuse`, and
`@qk.stencil`) backed by **CuPy** on CUDA/HIP builds and **NumPy** on CPU
builds:

- **Single-source CPU / NVIDIA / AMD case files:** Case files never import
  `cupy` or `numpy` directly and never branch on CPU vs GPU. `pyquokka.xp` is a
  lazy backend proxy (avoiding global monkeypatching of `numpy`/`cupy`), while
  `@qk.fuse` and `@qk.stencil` compile to single fused **NVRTC** (NVIDIA) or
  **HIPRTC** (AMD) GPU kernels via `cupy.fuse()` on GPU builds and execute
  directly on vectorized NumPy slices on CPU builds.
- **Native ownership retained:** `AmrHierarchy`, `RunSession`, and
  `DiagnosticRunner` remain the sole owners of distributed AMReX `MultiFab`s,
  `TagBoxArray`s, schedules, streams, and arenas. Python callbacks receive only
  short-lived leased views.
- **Stream and arena coordination:** Every GPU callback runs inside a
  `cp.cuda.ExternalStream` bound to `amrex::Gpu::gpuStream()`, and CuPy's
  temporary allocations are routed through an AMReX-backed allocator so CuPy
  and AMReX's `The_Arena()` do not compete for device memory.
- **CPU builds stay lightweight:** Importing and running PyQuokka on CPU builds
  does not require CuPy.

---

## Goals

- Enforce **single-source case-file portability**: the exact same unmodified
  case file runs on CPU (NumPy), NVIDIA GPUs (CUDA), and AMD GPUs (ROCm/HIP)
  with no separate CPU/GPU code paths.
- Allow case-file refinement tagging to execute entirely on NVIDIA and AMD GPUs
  with zero host-device copies of mesh data or tag masks, compiling idiomatic
  stencil criteria into a single fused GPU kernel via `@qk.stencil`.
- Provide `@qk.fuse` for elementwise kernel fusion across refinement tagging,
  complicated initial conditions, and custom diagnostics where eager per-op
  launches or intermediate arrays would become a bottleneck.
- Expose zero-copy writable device views for `@sim.initial_condition` so large
  or GPU-synthesized initial conditions (e.g., FFT-based turbulence) stay on
  device.
- Enable custom Python diagnostics that obey the same synchronized, read-only,
  fine-covered-masked, MPI-consistent contract as compiled C++ diagnostics.
- Keep the DLPack buffer, stream, arena, and lease contracts directly reusable
  for future AMReX pure-SoA `ParticleContainer` initialization.
- Fail fast via `amrex::Abort()` on device mismatches, leaked array leases,
  invalid tag masks, or non-finite diagnostic results.
- Preserve deterministic Execution Plans, build identities, and restart
  verification.

## Non-goals

- Authoring **Method-of-Lines Operator** Tasks, **Transport Flux** kernels,
  **Local Source** kernels, or integrators in Python. Physics operators remain
  compiled C++ source plugins under `pyquokka/source/v1`.
- Requiring case authors to write backend-specific CUDA/HIP kernel boilerplate
  (`blockIdx`/`threadIdx`, launch grids, or `import cupy`) or maintaining
  separate CPU and GPU versions of case files.
- Monkeypatching global `numpy` or `cupy` modules in place (which risks
  breaking third-party libraries such as `scipy`, `matplotlib`, or `pytest`).
- Exposing unrestricted packed `MultiFab` bundles, raw `AmrHierarchy` handles,
  or mutable hierarchy state to Python outside declared callback contracts.
- Making CuPy a required dependency of CPU builds or CPU-only wheels.
- Implementing `ParticleCollection` compiler/runtime lifecycle in this
  proposal (see [Proposal: Heterogeneous physics execution](physics-execution-design.md)).
- Guaranteeing bit-for-bit identical floating-point results across CPU, CUDA,
  and ROCm backends, or supporting cross-backend checkpoint restarts.
- Supporting CUDA-only CuPy features (`jitify=True`, inline PTX, hardcoded
  32-lane warp intrinsics) as part of the portable case-file contract.

---

## Existing invariants retained

The following invariants from [Architecture](architecture.md) and
[`CONTEXT.md`](https://github.com/BenWibking/pyquokka/blob/main/CONTEXT.md)
remain load-bearing:

- Python is the case-description layer and supplies leaf callbacks; C++ owns
  compilation, Execution Plans, distributed mesh state, time stepping,
  regridding, and persistence.
- Refinement tagging is always block-local on active local blocks owned by the
  current MPI rank; PyQuokka never materializes a full logical domain mask on
  deep sparse meshes.
- Diagnostics execute only at synchronized `Diagnostics` nodes against a
  borrowed, read-only `SynchronizedHierarchyView` and share one
  `DiagnosticBatch` of fine-coverage masks (`amrex::makeFineMask`) per batch.
- Fatal errors inside Python callbacks during distributed execution are caught
  at the native execution seam and terminate immediately via `amrex::Abort()`.
- Checkpoints record build identity, extension hash, canonical Execution Plan,
  script hash, diagnostic history, and steering history, and reject
  incompatible software or plans before reading field data.

## Flagged conflicts and required ADRs

This proposal introduces four deliberate changes or tensions with the current
prototype architecture. Per `AGENTS.md`, each must be resolved explicitly via
an ADR before implementation rather than worked around silently:

1. **Python diagnostics alongside compiled C++ diagnostics:**
   [Architecture](architecture.md) currently scopes diagnostics to compiled C++
   source plugins with fixed-size opaque restart state. Allowing Python case
   callbacks at `Diagnostics` nodes changes the Execution Plan schema,
   diagnostic provenance, and restart-state contract (Python diagnostics cannot
   safely serialize arbitrary closures).
2. **Ghost cells in refinement tagging and diagnostics:**
   Today's `AMReXTaggingBlock` exposes valid cells only, and
   `SynchronizedHierarchyView` explicitly guarantees valid cells without
   filling ghosts. Stencil-based refinement tagging (gradients, shock/Loehner
   indicators) and derivative diagnostics (vorticity, divergence) require
   explicit ghost-width declarations and defined ghost-fill points.
3. **Backend axis in build identity and checkpoint compatibility:**
   `CMakeLists.txt` currently hardcodes `"backend": "CPU"`. Supporting CUDA and
   HIP requires extending build identity with `"backend": "CUDA" | "HIP"` and
   recording GPU runtime/CuPy provenance in the software manifest.
4. **Read-only view enforcement on GPU:**
   NumPy supports `view.flags.writeable = False`, which `AMReXTaggingBlock`
   uses today to prevent accidental mutation of read-only state. **`cupy.ndarray`
   does not enforce a `writeable = False` flag.** The design must choose
   between a thin Python wrapper blocking mutating operations, a debug-mode
   integrity check, or both (see [Open questions](#open-questions-and-required-adrs)).

---

## Core substrate: C++ / DLPack / CuPy bridge

### Backend selection and device initialization ordering

Each native extension (`_native_1d`, `_native_2d`, and future `_native_3d`) is
compiled against exactly one AMReX backend:

| AMReX build macro | Build identity `backend` | `nanobind` device tag | `ctx.xp` |
| :--- | :--- | :--- | :--- |
| CPU (default) | `"CPU"` | `nb::device::cpu` | `numpy` |
| `AMREX_USE_CUDA` | `"CUDA"` | `nb::device::cuda` | `cupy` (CUDA) |
| `AMREX_USE_HIP` | `"HIP"` | `nb::device::rocm` | `cupy` (ROCm/HIP) |

**Multi-GPU MPI initialization hazard:** On multi-GPU nodes (typically one MPI
rank per GPU), AMReX assigns each rank's GPU inside `amrex::Initialize()`
(called by `RuntimeEnvironment` in `src/runtime/runtime_environment.cpp`). If a
case file imports `cupy` and allocates GPU memory at module import time—before
`RuntimeEnvironment` initializes AMReX—CuPy can bind every rank to device `0`
and reserve memory on the wrong GPU.

To prevent this:

1. Case files never import `cupy` directly; they use `from pyquokka import xp`
   (or `ctx.xp`) and PyQuokka's lazy decorators (`@qk.fuse`, `@qk.stencil`),
   which bind to the active backend only at runtime and allocate zero GPU
   memory at module import time.
2. Immediately after `amrex::Initialize()` on GPU builds, PyQuokka's Python
   runtime bridge imports `cupy`, verifies backend parity (`is_hip` matches
   `AMREX_USE_HIP`), binds CuPy's current device to
   `amrex::Gpu::Device::deviceId()`, binds `pyquokka.xp` to `cupy`, and installs
   the AMReX-backed memory allocator (below).
3. On every callback entry, the bridge asserts that the active CuPy device ID
   still matches `amrex::Gpu::Device::deviceId()` and aborts via
   `amrex::Abort()` on mismatch.

### Zero-copy DLPack array views

Today, `build_field_blocks` in `src/python/amr_driver_bindings.cpp` exposes
AMReX `FArrayBox` slices as `nb::ndarray<nb::numpy, amrex::Real>` with
column-major (Fortran) strides:

- Spatial axis strides: `stride[0] = 1`, `stride[1] = fab_box.length(0)`,
  `stride[2] = fab_box.length(0) * fab_box.length(1)`.
- Component stride (when `components > 1`): `fab_box.numPts()`.
- Base pointer: `&values(region.smallEnd(), binding.component_offset)`.

Because `FArrayBox` pads each box with ghost cells (`nGrow > 0`), the valid
interior is generally **non-contiguous**. DLPack (`DLTensor::strides`) and
`cupy.from_dlpack` preserve arbitrary element strides with **zero copies**:

```cpp
// Conceptual device-aware view factory in amr_driver_bindings.cpp
#if defined(AMREX_USE_CUDA)
using NativeDevice = nb::device::cuda;
#elif defined(AMREX_USE_HIP)
using NativeDevice = nb::device::rocm;
#else
using NativeDevice = nb::device::cpu;
#endif

nb::object export_fab_view(amrex::Real *ptr,
                           std::vector<std::size_t> const &shape,
                           std::vector<std::int64_t> const &strides,
                           nb::capsule const &lease_owner,
                           int device_id) {
#if defined(AMREX_USE_GPU)
  nb::ndarray<amrex::Real, NativeDevice, nb::cupy> view(
      ptr, shape.size(), shape.data(), lease_owner, strides.data(),
      nb::dtype<amrex::Real>(), NativeDevice::value, device_id);
  return nb::cast(view);
#else
  nb::ndarray<nb::numpy, amrex::Real> view(
      ptr, shape.size(), shape.data(), lease_owner, strides.data());
  return nb::cast(view);
#endif
}
```

Two important layout and memory consequences must be documented for case-file
authors and verified by tests:

- **Strided, column-major views and GPU coalescing:** `block.array` is a
  zero-copy view into AMReX's column-major `FArrayBox` memory (`stride[0] = 1`
  along `x`). Standard `xp` operations handle non-contiguous strides
  automatically, and `@qk.fuse` / `@qk.stencil` transparently zero-copy
  transpose (`.T`) spatial inputs before invoking CuPy's C-order
  `ElementwiseKernel` (and `.T` the result back), ensuring adjacent GPU threads
  issue coalesced stride-1 accesses along `x` on both NVIDIA warps and AMD
  64-lane wavefronts while user code stays in natural `(x, y, z)` order.
- **Lazy device-side `cell_centers(direction)`:** Currently
  `make_centers_array` in `src/python/amr_driver_bindings.cpp` allocates a
  host `double[]` for every axis of every box up front, even when a callback
  never calls `cell_centers`. Under this proposal, C++ passes only the scalar
  box metadata (`valid_box`, `prob_lo`, `dx`) to the block object, and
  `block.cell_centers(direction)` computes the 1D coordinate array lazily on
  the active backend:

  ```python
  # Computed on CPU (NumPy) or GPU (CuPy) on the active AMReX stream
  indices = xp.arange(lo, hi + 1, dtype=xp.float64)
  centers = prob_lo + (indices + 0.5) * dx
  ```

  This eliminates host-to-device coordinate transfers and avoids allocating
  coordinate arrays when tagging or diagnostics inspect Field values only.

### Stream synchronization

`nanobind`'s DLPack exchange passes device pointers and device metadata, not
CUDA/HIP stream synchronization primitives. Leaving CuPy on its default stream
while AMReX executes on `amrex::Gpu::gpuStream()` would create silent data
races between `FillPatch` / `Advance`, Python callbacks, and `Regrid`.

Every GPU callback invocation is wrapped in a stream scope:

```python
stream_ptr = native_gpu_stream_ptr()  # uintptr_t(amrex::Gpu::gpuStream())
device_id = native_gpu_device_id()
with cp.cuda.Device(device_id), cp.cuda.ExternalStream(stream_ptr, device_id):
    callback(context)
```

At callback boundaries:

1. **Before entering Python:** Because all prior AMReX work on the level was
   enqueued on `amrex::Gpu::gpuStream()`, entering `ExternalStream(stream_ptr)`
   orders subsequent CuPy kernels strictly after AMReX without requiring a
   pre-callback host stall.
2. **After Python returns (and before lease invalidation):** C++ calls
   `amrex::Gpu::streamSynchronize()` (or, as a later optimization once
   verified, guarantees all work stays on `gpuStream()` before any host read,
   MPI collective, or `MultiFab` deallocation). Synchronizing at callback exit
   initially is simple, safe, and makes callback timing in `RunProfile`
   accurate.
3. **Foreign streams prohibited:** Creating a separate `cp.cuda.Stream()`
   inside a callback without synchronizing it before returning violates the
   lease contract. Debug builds can optionally call `cp.cuda.Device().synchronize()`
   at callback exit to catch unsynchronized stream misuse during testing.

### Memory pool and AMReX arena coexistence

By default, AMReX pre-allocates a large fraction of GPU memory in
`amrex::The_Arena()` (often 75% of VRAM), and CuPy's default `MemoryPool`
retains freed device blocks indefinitely. Running both pools independently
causes avoidable out-of-memory failures on large AMR simulations.

The recommended design routes CuPy's allocations directly through AMReX's
device arena (the pattern proven in `pyAMReX` / WarpX):

- Expose two tiny C++ hooks via `nanobind`:
  - `amrex_arena_alloc(nbytes) -> uintptr_t` calling
    `amrex::The_Async_Arena()->alloc(nbytes)` (or `amrex::The_Arena()->alloc`
    where async arena is unavailable).
  - `amrex_arena_free(ptr)` calling the matching `free(ptr)`.
- Wrap them in a `cp.cuda.PythonAllocator` (or `cp.cuda.UnownedMemory` factory)
  installed via `cp.cuda.set_allocator(...)` inside `RuntimeEnvironment` setup
  and restored to the previous allocator in `RuntimeEnvironment::close()`.

Benefits:

- **Single unified GPU memory budget:** Temporary CuPy arrays allocated during
  tagging, initialization, or diagnostics draw from and immediately return
  memory to AMReX's arena without double-caching.
- **No cross-framework fragmentation:** Regrid peaks and CuPy temporary peaks
  share the same pool.
- **Scoped lifecycle:** Restoring the previous allocator on
  `RuntimeEnvironment::close()` avoids interfering with host applications that
  embed PyQuokka alongside other GPU libraries.

If a user explicitly opts out of the AMReX-backed allocator (e.g., via a
configuration flag for debugging), PyQuokka should cap CuPy's default pool and
document the `amrex.the_arena_init_size` adjustment required to avoid OOM.

### GPU callback lease enforcement

Today, `_LeaseGeneration` in `python/pyquokka/amr_driver.py` rejects accessing
`block.array` after a callback returns, but it does **not** detect a callback
that saves `leaked = block.array` in a global variable and dereferences it
after regridding frees the underlying `FArrayBox`. On a GPU, a stale device
pointer causes silent corruption or an illegal memory access in a later kernel.

This proposal adds deterministic lease-leak detection at callback teardown:

1. Each callback invocation creates a `LeaseTracker` holding an atomic active
   view counter (`active_exports`).
2. Every DLPack array exported for that callback captures a `nb::capsule` whose
   destructor decrements `active_exports` (and increments it on export).
3. After the callback returns and `amrex::Gpu::streamSynchronize()` completes,
   PyQuokka invalidates `_LeaseGeneration`, clears its internal references to
   `blocks`, and checks `active_exports`:
   - If `active_exports != 0`, run a single targeted `gc.collect(0)` in case of
     a local reference cycle, then re-check.
   - If `active_exports` is still non-zero, call `amrex::Abort("Python callback
     retained a leased AMReX array view past callback exit")`.

This guarantees that no `cupy.ndarray` (or `numpy.ndarray`) backed by AMReX
memory can survive into a subsequent Hierarchy Epoch or regrid.

---

## Portable authoring layer: `pyquokka.xp`, `@qk.fuse`, and `@qk.stencil`

Separate CPU and GPU case files are not acceptable. Rather than monkeypatching
global `numpy` or `cupy` modules in place, PyQuokka provides a thin,
backend-dispatched authoring layer that lowers identically across CPU (NumPy),
NVIDIA (CUDA/NVRTC), and AMD (ROCm/HIPRTC):

### 1. `pyquokka.xp` (lazy backend proxy)

`from pyquokka import xp` (also exposed as `ctx.xp`) is a lightweight module
proxy whose attribute lookups (`xp.abs`, `xp.sqrt`, `xp.where`, `xp.maximum`,
`xp.sum`, `xp.max`, `xp.fft`, etc.) resolve lazily at runtime to the active
backend (`numpy` on CPU builds; `cupy` on CUDA/HIP builds):

- Importing `xp` at module top level never imports `cupy` or initializes a GPU.
- Because `xp.<ufunc>` returns the real `cupy.<ufunc>` object on GPU builds,
  CuPy's fusion tracer intercepts calls like `xp.sqrt(...)` and `xp.where(...)`
  inside fused kernels natively.
- Case files stay within the portable Array-API subset shared by NumPy and
  CuPy; backend-specific imports (`import cupy`) are discouraged and rejected
  by portability checks.

### 2. `@qk.fuse` (portable elementwise kernel fusion)

`@qk.fuse` decorates elementwise array functions used in refinement tagging,
complicated initial conditions, or custom diagnostics:

- **On GPU (CUDA / ROCm):** Lazily compiles once via `cupy.fuse()` (NVRTC on
  NVIDIA, HIPRTC on AMD) into a single fused GPU kernel, eliminating
  intermediate grid-sized allocations and per-operation launch overhead.
  Spatial column-major inputs are zero-copy transposed (`.T`) for stride-1
  coalescing along `x` and `.T`-transposed back on return.
- **On CPU:** Acts as a transparent pass-through executing the exact same
  Python function on NumPy arrays at vectorized C speed with zero extra
  dependencies.
- **When fusion is required:** Simple one-line ICs run fine as eager `xp`
  expressions, but **complicated initializations** (multi-step equilibrium,
  coordinate transforms, nonlinear EOS inversions) and **complicated
  diagnostics** (multi-field derived quantities such as kinetic/internal energy,
  sound speed, Mach number, cooling rates) allocate many temporary block-sized
  arrays and launch dozens of tiny kernels per box if left unfused. Wrapping
  their per-cell expressions in `@qk.fuse` collapses them into a single GPU
  kernel pass while keeping identical CPU code.

### 3. `@qk.stencil` (portable idiomatic stencil kernels)

`@qk.stencil` compiles idiomatic stencil expressions (such as Loehner
shock/contact indicators, gradients, or curvature estimators) into a **single
fused GPU kernel** without writing a custom GPU compiler or adding Numba on
CPU:

- **Dimension-independent API (recommended):** Inside a `@qk.stencil` function,
  each ghosted array argument exposes `.center`, `.ndim`, and
  `.shift(axis, delta)` so one kernel works unchanged in 1D, 2D, and 3D:

  ```python
  @qk.stencil
  def loehner_shock_contact(rho, etot, eps, threshold):
      def indicator(q):
          qc = q.center
          d2 = 0.0
          d1 = 0.0
          for axis in range(q.ndim):
              qp = q.shift(axis, +1)
              qm = q.shift(axis, -1)
              d2 = d2 + abs(qp - 2.0 * qc + qm)
              d1 = d1 + abs(qp - qm)
          return d2 / (d1 + eps * abs(qc) + 1.0e-30)

      return (indicator(rho) > threshold) | (indicator(etot) > threshold)
  ```

- **Explicit index-token form (optional for dimension-specific stencils):**
  `@qk.stencil` can also supply symbolic `_AxisIndex` tokens `(i, j, ...)` so
  `rho[i + 1, j]` resolves through the exact same tap mechanism while
  validating axis order (`rho[j, i]` fails fast instead of silently
  transposing).
- **How lowering works (~60 lines of Python, zero AST transpiler):**
  1. On the first call, `@qk.stencil` runs a one-time symbolic tap-discovery
     trace recording the deduplicated `(arg_index, offset_tuple)` taps and
     verifying `max(|offset|) <= block.ghost_cells`.
  2. **On GPU (CUDA / ROCm):** Compiles **one** cached `cupy.fuse()` kernel
     taking the flat list of deduplicated zero-copy shifted views (`.T` for
     stride-1 coalescing along `x`), binding them back to each argument's
     `.shift(...)` / `[...]` lookups during CuPy's trace pass. Every subsequent
     block launches **one fused NVRTC/HIPRTC kernel** with zero intermediate
     gradient arrays.
  3. **On CPU:** Wraps each NumPy array in a zero-copy `_StencilView` returning
     shifted slices `arr[ng + d0 : ng + d0 + nx, ...]` and runs the function
     directly in vectorized C-speed NumPy.
- **Explicit boundaries and future escape hatch:**
  - Data-dependent selection uses `xp.where(cond, a, b)` rather than Python
    `if q.center > 0:` (enforced identically on CPU and GPU so CPU tests cannot
    accept non-portable code).
  - Standard 5-point (2D) and 7-point (3D) stencils on 1–4 fields stay well
    within CUDA/HIP kernel parameter limits under `cupy.fuse()`. If a future
    physics consumer genuinely requires wide 27-point multi-field 3D stencils
    or per-cell iterative loops (`while` loops / root-finders), an AST backend
    targeting `@cupyx.jit.rawkernel` (GPU) and `@numba.njit` (CPU) can be added
    behind the **exact same `@qk.stencil` decorator** without changing user
    case files.

---

## Surface 1: Refinement tagging

Refinement tagging (`ErrorEst`) is the primary consumer of GPU JIT kernels from
Python case files because it runs dynamically throughout the simulation at
every `regrid_interval`.

### Case-file API

Existing single-field and coordinate-only callbacks remain valid without
modification:

```python
@sim.refinement_policy(field=hydro.density)
def refine_high_density(ctx):
    for block in ctx.blocks():
        block.tag_where(block.array > 1.5)
```

To support realistic astrophysical tagging criteria (shocks, Jeans length,
multi-species fronts, curvature/Loehner estimators), this proposal extends
`@sim.refinement_policy` with two optional parameters:

1. **`fields`** (mapping or sequence of `FieldRef`s, mutually exclusive with
   `field`): declares every persistent Field the tagging callback reads.
   Inside the callback, `block.field(ref)` (or `block[name]` for dict bindings)
   returns the read-only leased array for that Field.
2. **`ghost_cells: int = 0`** (optional, requires explicit ADR approval; see
   [Flagged conflicts](#flagged-conflicts-and-required-adrs)): requests
   `ghost_cells` valid ghost layers around `valid_box` for stencil criteria.
   When `ghost_cells > 0`:
   - The compiler validates that `ghost_cells` is non-negative and ensures the
     Field's allocated ghost width is at least `ghost_cells` (updating the
     inferred ghost width in the Execution Plan).
   - Before invoking `ErrorEst(level, ...)`, `AmrHierarchy` fills ghosts on
     `old_state(level)` (`FillBoundary` at level 0; `FillPatch` at fine
     levels).
   - `block.array` / `block.field(...)` has shape `valid_shape + 2 * ghost_cells`
     along spatial axes, while `block.valid_slice` gives the slice tuple
     corresponding to `valid_box` and `block.shape` remains the valid-cell
     shape expected by `block.tag_where(mask)`.

### Zero-copy GPU tag application

Currently, `AMReXTaggingBlock` allocates a host `np.bool_` `_tags` array and
`tag_cells` in `src/python/amr_driver_bindings.cpp` copies it cell-by-cell on
the CPU into `amrex::TagBox`.

Under this proposal:

- `AMReXTaggingBlock` holds an internal handle to the corresponding
  `amrex::TagBox` valid region (not directly exposed as a writable raw byte
  array, so user code cannot write values other than `TagBox::SET` or clear
  tags set by earlier `tag_where` calls).
- Calling `block.tag_where(mask)` validates:
  - `mask` is on the expected device (`nb::device::cuda` / `rocm` / `cpu`) and
    device ID;
  - `mask.shape == block.shape` (matching `valid_box`);
  - `mask.dtype` is `bool` (or `uint8`).
- C++ then launches a single `amrex::ParallelFor(valid_box, ...)` on
  `amrex::Gpu::gpuStream()` reading `mask`'s device pointer and strides and
  setting `tag_values(i, j, k) = amrex::TagBox::SET` wherever `mask` is true.
  Multiple `tag_where` calls naturally OR into `TagBox` with zero host copies
  and no intermediate `_tags` allocation.

### Writing portable GPU-fused tagging policies

All tagging policies are single-source across CPU, NVIDIA CUDA, and AMD ROCm:

#### Pointwise criteria with `xp` or `@qk.fuse`

Simple thresholds use `xp` directly; multi-term pointwise criteria use
`@qk.fuse` to compile to one fused GPU kernel with no intermediate arrays:

```python
import pyquokka as qk
from pyquokka import xp

@qk.fuse
def tag_disk_and_shock(rho, x, y, rho_min, r_max):
    r2 = x * x + y * y
    return (rho > rho_min) & (r2 < r_max * r_max)

@sim.refinement_policy(field=hydro.density)
def refine_disk(ctx):
    for block in ctx.blocks():
        mask = tag_disk_and_shock(
            block.array, block.cell_centers(0), block.cell_centers(1), 10.0, 0.4
        )
        block.tag_where(mask)
```

#### Stencil criteria with `@qk.stencil` (dimension-independent)

Multi-field stencil criteria such as a Loehner shock/contact estimator invoke
`block.eval(...)`, which supplies each argument's `ghost_cells` metadata and
dispatches to the cached fused GPU kernel (on CUDA/ROCm) or vectorized NumPy
slices (on CPU):

```python
@qk.stencil
def loehner_shock_contact(rho, etot, eps, threshold):
    def indicator(q):
        qc = q.center
        d2 = 0.0
        d1 = 0.0
        for axis in range(q.ndim):
            qp = q.shift(axis, +1)
            qm = q.shift(axis, -1)
            d2 = d2 + abs(qp - 2.0 * qc + qm)
            d1 = d1 + abs(qp - qm)
        return d2 / (d1 + eps * abs(qc) + 1.0e-30)

    return (indicator(rho) > threshold) | (indicator(etot) > threshold)

@sim.refinement_policy(
    fields={"rho": hydro.density, "etot": hydro.total_energy},
    ghost_cells=1,
)
def refine_interface_and_shocks(ctx):
    for block in ctx.blocks():
        mask = block.eval(
            loehner_shock_contact, block["rho"], block["etot"], 0.01, 0.25
        )
        block.tag_where(mask)
```

At runtime on GPU, each block executes only **two** GPU kernels total: the
single JIT-compiled `loehner_shock_contact` kernel and AMReX's native
`block.tag_where(mask)` `ParallelFor`.

### Per-box launch overhead and batching

AMReX `MultiFab`s can contain tens to hundreds of `FAB`s per MPI rank. Calling
a CuPy kernel inside `for block in ctx.blocks():` incurs Python loop and kernel
launch overhead per box (~5–20 µs per launch). Because tagging runs only every
`regrid_interval` steps and launches asynchronously onto `amrex::Gpu::gpuStream()`,
this overhead is typically a few milliseconds per regrid—small compared to
`MakeNewGrids` and `FillPatch` during regridding.

Rather than complicating the initial user API with device pointer tables, the
staged plan should:

1. Ship block-local zero-copy tagging first;
2. Measure `RunProfile::regrid` split into tagging vs grid-generation time on
   100–500 boxes per rank on real CUDA and ROCm hardware; and
3. Introduce an optional batched multi-box tagging interface only if profiling
   demonstrates Python per-box launch overhead is a measurable bottleneck.

---

## Surface 2: Field initialization

Field initialization (`@sim.initial_condition`) runs at `init_from_scratch`
(and at fine-level creation during initial multilevel gridding). Exposing
`AMReXBlock.array` as a writable zero-copy DLPack device view keeps large
initial conditions completely on the GPU:

```python
def inside_interface(block, dimension):
    l1_radius = sum(xp.abs(block.cell_centers(axis)) for axis in range(dimension))
    return l1_radius <= interface_position

@sim.initial_condition(hydro.density)
def init_density(ctx):
    for block in ctx.blocks():
        inside = inside_interface(block, ctx.dimension)
        block.array[...] = xp.where(inside, inner_density, outer_density)
```

Key contract details:

- **In-place writes:** `block.array` remains a read-only Python property
  returning a mutable view into AMReX's `MultiFab` valid region. Writing
  `block.array[...] = values` writes directly into AMReX device memory on
  `gpuStream()`. Assigning `block.array = ...` raises `AttributeError`.
- **Kernel fusion for complicated initializations:** Simple ICs work as eager
  `xp` expressions (each op launches a small CuPy kernel once at startup). For
  complicated initial conditions with many intermediate terms (e.g., analytic
  hydrostatic equilibria, multi-mode perturbations, or coordinate transforms on
  large grids), wrapping the pointwise expression in `@qk.fuse` collapses
  intermediate temporary allocations and kernel launches into a single fused
  GPU kernel while keeping the same code on CPU.
- **Multi-component Fields:** When a Field has `components > 1` (e.g.,
  momentum), `block.array` has shape `(*valid_shape, components)` with
  component stride `fab_box.numPts()`, matching the CPU layout in
  `src/python/amr_driver_bindings.cpp`.
- **Coupled multi-Field initialization (recommended follow-on):** Real problems
  often initialize conserved hydro variables (`density`, `momentum`,
  `total_energy`) from shared primitive fields (or a single GPU FFT/RNG draw).
  Extending `@sim.initial_condition` to accept a mapping or list of `FieldRef`s
  (with `block.field(ref)[...] = ...`) avoids recomputing expensive turbulence
  or equilibrium profiles once per Field while keeping Field ownership explicit
  in the Semantic Graph.
- **Post-initialization validation:** On GPU, C++ can run `MultiFab::contains_nan()`
  (a native device reduction) after initialization callbacks complete so NaN
  initial conditions fail immediately rather than propagating into the first
  timestep.

---

## Surface 3: Future particle initialization

Particle collections are explicitly deferred in PyQuokka's current prototype
and in [Proposal: Heterogeneous physics execution](physics-execution-design.md).
However, designing the CuPy + DLPack substrate now ensures that future
particles do not require a second GPU interchange layer.

### Alignment with AMReX `ParticleContainerPureSoA`

Modern AMReX GPU particle containers store particle data in pure
Struct-of-Arrays (SoA) tiles (`amrex::ParticleContainerPureSoA`): each position
coordinate (`x`, `y`, `z`) and each `Real` or `int` particle attribute is a
contiguous 1D device array in AMReX's GPU arena.

That maps 1-to-1 onto the exact same DLPack + CuPy + `ExternalStream` +
AMReX-backed allocator + `LeaseTracker` bridge:

- Every SoA attribute is exported as a contiguous 1D `nb::ndarray<T, NativeDevice, nb::cupy>`
  with zero copies.
- The user callback uses the same `pyquokka.xp` and `@qk.fuse` tooling to
  populate positions, velocities, masses, and IDs portably across CPU and GPU.

### Key structural difference from mesh blocks

Unlike mesh `MultiFab`s, whose cell counts are fixed by the `BoxArray`, the
number of particles per tile or rank is determined by the initial condition
itself. The future particle initialization seam should therefore follow a
two-step allocate-then-redistribute contract:

```python
# Illustrative future contract — NOT part of initial implementation
@sim.particle_initial_condition(dust)
def init_dust_particles(ctx):
    xp = ctx.xp
    for tile in ctx.tiles():
        n = local_particle_count(tile.valid_box)
        tile.resize(n)  # allocates pure-SoA buffers in AMReX's GPU arena
        x0, x1 = tile.box_bounds(0)
        tile.position(0)[...] = xp.random.uniform(x0, x1, size=n)
        tile.real_attr("mass")[...] = 1.0e-3
```

After the callback returns and the DLPack lease is verified clean, C++
synchronizes the stream, validates particle IDs/positions, and calls AMReX
`Redistribute()` so particles are migrated to their owning boxes and MPI ranks.
For global-distribution initial conditions (e.g., an NFW halo or star cluster
not naturally decomposed by AMR boxes), a rank-scoped `ctx.allocate_rank_particles(n)`
followed by `Redistribute()` uses the exact same SoA DLPack views.

---

## Surface 4: Custom diagnostics in Python

Today, diagnostics are implemented only as compiled C++ source plugins
registered via `sim.add_diagnostic(component_id, **parameters)` and executed by
`DiagnosticRunner` in `src/runtime/diagnostic_runner.cpp`. Allowing custom
Python diagnostics lets scientists compute problem-specific reductions,
spectra, radial profiles, and derived-quantity checks directly on GPU mesh data
without rebuilding the C++ extension.

### Registration and Semantic Graph representation

For simple diagnostics, direct `xp` expressions suffice; for **complicated
diagnostics** computing multiple derived quantities (such as kinetic energy,
internal energy, sound speed, and Mach number), `@qk.fuse` should be used to
fuse per-cell math into one GPU kernel and avoid per-block host synchronizations
by accumulating into 0D `xp` scalars until the final MPI reduction:

```python
@qk.fuse
def cell_energy_and_mach(rho, etot, uncovered, *mom_components):
    rho_safe = xp.maximum(rho, 1.0e-30)
    mom_sq = 0.0
    for m in mom_components:
        mom_sq = mom_sq + m * m
    ke = 0.5 * mom_sq / rho_safe
    eint = xp.maximum(etot - ke, 1.0e-30)
    cs2 = gamma * (gamma - 1.0) * eint / rho_safe
    mach = xp.sqrt((2.0 * ke / rho_safe) / cs2)
    return rho * uncovered, ke * uncovered, eint * uncovered, mach * uncovered

@sim.diagnostic(
    name="rm_energy_and_mach",
    fields={
        "rho": hydro.density,
        "mom": hydro.momentum,
        "etot": hydro.total_energy,
    },
    interval=10,
)
def energy_and_mach(ctx):
    local_mass = xp.zeros((), dtype=xp.float64)
    local_ke = xp.zeros((), dtype=xp.float64)
    local_eint = xp.zeros((), dtype=xp.float64)
    local_max_mach = xp.zeros((), dtype=xp.float64)

    for level in ctx.levels():
        dV = level.cell_volume
        for block in level.blocks():
            mom = block["mom"]
            mom_components = tuple(mom[..., axis] for axis in range(ctx.dimension))
            m_cell, ke_cell, ei_cell, mach_cell = cell_energy_and_mach(
                block["rho"],
                block["etot"],
                block.uncovered_mask,
                *mom_components,
            )
            local_mass += xp.sum(m_cell) * dV
            local_ke += xp.sum(ke_cell) * dV
            local_eint += xp.sum(ei_cell) * dV
            local_max_mach = xp.maximum(local_max_mach, xp.max(mach_cell))

    return {
        "total_mass": ctx.reduce_sum(local_mass),
        "total_ke": ctx.reduce_sum(local_ke),
        "total_eint": ctx.reduce_sum(local_eint),
        "max_mach": ctx.reduce_max(local_max_mach),
    }
```

Compiler and Execution Plan rules:

- Each Python diagnostic receives a stable `instance_id` (e.g.,
  `python_diagnostic:<name>`) validated for uniqueness across all C++ and
  Python diagnostics.
- Its declared Field reads (`Semantic Type` IDs), `interval`, and qualified
  Python callback name are recorded in the **Semantic Graph**, **Resolved
  Graph**, and **Execution Plan** (including `SetDiagnosticInterval` steering
  support through `ParameterStore`).
- Attempting to read an undeclared Field is rejected before execution (only
  declared Fields are exposed on each block).

### Synchronized, read-only, coverage-masked execution

Inside `DiagnosticRunner::record`:

1. Python diagnostics run at the exact same synchronized `Diagnostics` nodes as
   C++ diagnostics, consuming the same borrowed `SynchronizedHierarchyView`.
2. They share the batch's `DiagnosticBatch` (`src/runtime/amr_execution.cpp`),
   which builds the `amrex::iMultiFab` fine-coverage masks
   (`amrex::makeFineMask`, value `1` on uncovered cells and `0` on cells
   covered by a finer level) once per batch on the GPU.
3. Each diagnostic block exposes:
   - read-only zero-copy DLPack views of declared Fields;
   - `block.uncovered_mask`: a read-only zero-copy DLPack view of
     `batch.mask(level)` (`int32` on device/host), avoiding redundant mask
     computation and preventing double-counting across AMR levels;
   - lazy `block.cell_centers(direction)` and `block.valid_box`;
   - level metadata (`level.level`, `level.cell_volume`, `level.dx`,
     `level.time`, `level.coarse_step`).

### Built-in MPI reduction helpers

A common bug in custom Python diagnostics on distributed GPU runs is computing
a rank-local reduction and forgetting to reduce across MPI ranks. Rather than
requiring users to import `mpi4py` (and handle GPU-aware MPI caveats),
`AMReXDiagnosticContext` provides native MPI collectives backed by
`amrex::ParallelDescriptor`:

- `ctx.reduce_sum(value)`
- `ctx.reduce_min(value)`
- `ctx.reduce_max(value)`

Behavior:

- Accepts a Python `float`/`int`, a 0D/1D/ND `numpy.ndarray`, or a `cupy.ndarray`
  (e.g., a 1D radial profile or histogram bin array computed on GPU).
- For `cupy.ndarray` inputs, synchronizes `amrex::Gpu::gpuStream()`, transfers
  the reduced local array to host (or uses GPU-aware MPI when explicitly
  configured), performs `amrex::ParallelDescriptor::ReduceRealSum/Min/Max`
  across `Communicator()`, and returns a rank-consistent result on every rank
  (float for scalar inputs; NumPy array or CuPy array matching input kind for
  array inputs).
- All ranks must call reductions in the same collective order; mismatched
  shapes or types abort via `amrex::Abort()`.

### Return contract, outputs, and restart semantics

Python diagnostics support two clean output patterns:

1. **Scalar-record diagnostics** returning `dict[str, float]`:
   - Keys and finite float values are validated on every rank.
   - Rank consensus is verified (or rank 0's values are checked against all
     ranks in debug mode) so divergent rank-local bugs are caught rather than
     silently logged.
   - Recorded in `DiagnosticRunner::records_`, written to `diagnostics.jsonl`,
     and checkpointed in `records_` identically to C++ diagnostics.
2. **Artifact-writing diagnostics** returning `None` (or writing auxiliary
   files such as 1D radial profiles, spectra, or slices):
   - Use `ctx.output_directory` and gate file writes on `ctx.is_io_rank`
     (`amrex::ParallelDescriptor::IOProcessor()`).
   - Explicitly non-authoritative for checkpoint/restart.

**Statelessness and restart:** Unlike C++ diagnostics, Python callbacks cannot
expose a fixed-size `std::span<std::byte>` restart buffer safely, and `pickle`
is incompatible with PyQuokka's deterministic, inspectable checkpoint model.
Custom Python diagnostics are therefore **stateless** (`diagnostic_state` size
`0`) in the initial design. If stateful Python diagnostics (e.g., tracking
cumulative peak values across restarts) are needed later, they should use an
explicit canonical-JSON state dictionary validated by `DiagnosticRunner::stage_restore`.

### Ghost cells in Python diagnostics (open design boundary)

`SynchronizedHierarchyView` currently provides valid cells only and does not
fill ghosts ([Architecture](architecture.md)). Simple integral and extrema
diagnostics (mass, energy, PDFs, radial profiles) need no ghosts. Derivative
diagnostics (vorticity, enstrophy, divergence) do.

Two clean options exist for an ADR:

- **Option A (recommended for v1):** Keep Python diagnostics valid-cell-only,
  preserving `SynchronizedHierarchyView`'s strict zero-mutation guarantee.
- **Option B (later extension):** Allow `ghost_cells > 0` on a diagnostic,
  fulfilled either by filling ghosts on a temporary read-only scratch copy or
  by declaring a dedicated `FillGhostsForDiagnostics` plan node before
  `Diagnostics` so ghost mutation remains explicit in the Execution Plan.

---

## Execution Plan, build identity, and restart impact

Integrating CuPy + DLPack and Python diagnostics affects PyQuokka's canonical
artifacts in the following ways:

1. **Build identity (`CMakeLists.txt`):**
   - `backend` expands from `"CPU"` to `"CPU" | "CUDA" | "HIP"`.
   - Checkpoints produced on one backend are rejected on another by existing
     build-identity verification before field data is read.
2. **Software manifest (checkpoint metadata):**
   - On GPU builds, record the GPU toolkit version (CUDA or ROCm runtime
     version), CuPy version, and CuPy backend (`cuda` vs `hip`).
3. **Canonical Execution Plan:**
   - Refinement policy metadata extends from optional single `refinement_field`
     to `refinement_fields` (ordered list of Semantic Type IDs) and
     `refinement_ghost_cells` (when ghost-cell tagging is adopted).
   - Python diagnostics appear in the `Diagnostics` plan node with their
     `instance_id`, declared read Semantic Types, `interval`, and callback
     qualified name.
   - Existing `script_sha256` verification in checkpoints guards against silent
     edits to Python initialization, tagging, or diagnostic callbacks across
     restarts.
4. **Golden Execution Plan fixtures:**
   - Any canonical schema change must update checked-in golden plan dumps and
     call out plan diffs explicitly in review (see
     [`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md#10-breaking-restart-compatibility)).

---

## Cross-vendor CUDA and ROCm portability guidelines

Because CuPy supports both CUDA and ROCm through different runtime compilers
(NVRTC vs HIPRTC), case files and PyQuokka's own internal helpers should follow
strict portability rules:

1. **Never import `cupy` or `numpy` directly in portable case files:** Always
   use `pyquokka.xp` (or `ctx.xp`), `@qk.fuse`, and `@qk.stencil` so the exact
   same case file runs unchanged across CPU, NVIDIA CUDA, and AMD ROCm.
2. **Never use `jitify=True`** or CUDA-only warp intrinsics (e.g., hardcoded
   32-lane `__shfl_sync`) in any internal PyQuokka CuPy helper; Jitify is
   CUDA-only, and AMD CDNA GPUs (MI250X, MI300X, MI300A) execute 64-lane
   wavefronts.
3. **Prefer dimension-independent stencils (`q.center`, `q.shift(axis, ±1)`):**
   Avoid per-dimension special cases so case files scale cleanly from 1D to 2D
   and future 3D builds.
4. **Use `@qk.fuse` for complicated diagnostics and initializations:** Avoid
   per-block host scalar conversions (`float(xp.sum(...))`) inside inner block
   loops; accumulate into 0D `xp` scalars and fuse multi-term cell math so GPU
   callbacks stay asynchronous and avoid excessive temporary allocations.
5. **Avoid device-allocation side effects at import time:** Keep module scope
   device-free so `RuntimeEnvironment` binds each MPI rank to its AMReX GPU
   first (guaranteed automatically when using lazy `pyquokka.xp`, `@qk.fuse`,
   and `@qk.stencil`).
6. **Container-first HPC packaging and Cachix binary caching:**
   - CPU wheels, Nix CPU packages, and the CPU OCI image remain free of CuPy.
   - All HPC GPU usage runs through prebuilt OCI/Apptainer images (following
     [HPC and containers (Apptainer)](user/hpc-and-containers.md), preserving
     `DT_RUNPATH` host MPICH-ABI overrides for Cray MPICH and Apptainer
     `--nv` / `--rocm` runtime driver binds).
   - Each GPU container image bundles PyQuokka's own Nix derivation of CuPy
     built from source against the exact CUDA or ROCm toolkit and target GPU
     architectures (`CMAKE_CUDA_ARCHITECTURES` for NVIDIA;
     `CUPY_INSTALL_USE_HIP=1` with `HCC_AMDGPU_TARGET` / `AMDGPU_TARGET`, e.g.,
     `gfx90a`, `gfx942`, for AMD) used to build AMReX in that image.
   - Those Nix derivations (GPU AMReX, CUDA CuPy, and HIP CuPy) are pushed to
     the existing `https://pyquokka.cachix.org` binary cache (see
     [Nix and Lix setup](nix-setup.md)), providing prebuilt HIP and CUDA CuPy
     artifacts for both fast CI container assembly and local Nix GPU
     development shells without recompiling from source on every build.
     Shipping our own prebuilt HIP CuPy avoids upstream ROCm wheel lag,
     guarantees toolkit/ABI parity between AMReX and CuPy, and keeps checkpoint
     provenance tied to immutable image tags (`sha-<12-char-sha>`).

---

## Staged implementation and verification plan

Per `AGENTS.md` and [`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md),
each stage pairs infrastructure with a concrete physics consumer and requires
verification on real GPU hardware before claiming GPU support:

### Stage 0: Native AMReX GPU builds and prebuilt GPU containers (prerequisite)
- Add CMake/Nix/OCI container build targets for `AMREX_USE_CUDA` and
  `AMREX_USE_HIP`, parameterize `backend` in the build identity, publish
  matching CUDA CuPy and HIP CuPy Nix derivations to `pyquokka.cachix.org`, and
  bundle them in the prebuilt GPU OCI/Apptainer images.
- Run the existing C++ native test suite and stock physics plugins on real
  NVIDIA and AMD GPUs, comparing against CPU reference outputs (addresses
  `RISKS.md` Risk 5: verifying `AMREX_GPU_DEVICE` lambdas actually compile and
  run on device).

### Stage 1: DLPack + CuPy substrate, `pyquokka.xp`, `@qk.fuse`, and GPU Field initialization
- Implement device-aware `export_fab_view`, lazy `cell_centers`,
  `ExternalStream` scoping, AMReX-backed CuPy allocator, device-ID validation,
  `LeaseTracker` leak detection, the lazy `pyquokka.xp` proxy, and `@qk.fuse`
  (with zero-copy `.T` coalescing on GPU and pass-through NumPy on CPU).
- Enable `@sim.initial_condition` on CPU, CUDA, and ROCm.
- **Concrete consumer & tests:** Identical 1D and 2D advection and Euler hydro
  initial conditions (including a fused multi-term IC) run unmodified on CPU,
  NVIDIA, and AMD GPUs, verifying agreement with CPU references, zero host
  copies (via profiler/memory checks), multi-GPU MPI rank device binding (≥2
  ranks), and subprocess abort tests for leaked leases and device mismatches.

### Stage 2: GPU refinement tagging and `@qk.stencil`
- Replace the host `_tags` copy loop in `tag_cells` with direct GPU
  `amrex::TagBox` updates via `block.tag_where(mask)`, add multi-field tagging
  (`fields=...`), and implement `@qk.stencil` + `block.eval(...)` (symbolic tap
  discovery, automatic ghost-width verification, single fused `cupy.fuse()`
  kernel on GPU, zero-copy NumPy slices on CPU).
- Add `ghost_cells` support once the ghost-fill ADR is accepted.
- **Concrete consumer & tests:** Identical dynamic-regrid 2D hydro
  Richtmyer–Meshkov / vortex case files exercising `xp`, `@qk.fuse`, and
  dimension-independent `@qk.stencil` tagging across multiple boxes per rank,
  1 and ≥2 MPI ranks, on CPU, NVIDIA CUDA, and AMD ROCm; verify identical tagged
  boxes and regrid layouts against CPU reference and benchmark
  `RunProfile::regrid` across 100+ boxes per rank.

### Stage 3: Custom Python diagnostics
- Extend compiler, Execution Plan, `DiagnosticRunner`, and bindings for
  `@sim.diagnostic`, zero-copy `DiagnosticBatch` coverage mask views,
  `ctx.reduce_sum/min/max`, `diagnostics.jsonl`, `SetDiagnosticInterval`
  steering, and checkpoint/restart validation.
- **Concrete consumer & tests:** Identical 2D AMR hydro conservation and
  `@qk.fuse`-accelerated energy/Mach diagnostics written in Python, verifying
  exact agreement with C++ built-in diagnostics on multilevel covered/uncovered
  grids across 1 and ≥2 MPI ranks on CPU, CUDA, and ROCm, checkpoint/restart
  round-trip, and subprocess abort tests for non-finite outputs or rank
  divergence.

### Stage 4 (deferred): Particle initialization
- Reuse the Stage 1 DLPack + CuPy + `LeaseTracker` bridge once
  `ParticleCollection` exists in the compiler and runtime.

---

## Open questions and required ADRs

Before implementation begins, maintainers should decide and record ADRs for:

1. **Read-only enforcement for GPU views:** Because `cupy.ndarray` lacks
   `flags.writeable = False`, should PyQuokka (a) return a thin Python proxy
   around `cupy.ndarray` that blocks `__setitem__` and in-place ufuncs (unwrapped
   internally inside `@qk.fuse` / `@qk.stencil`), (b) return raw `cupy.ndarray`
   directly and rely on a debug-mode checksum check at callback exit, or (c)
   combine both?
2. **Ghost cells in tagging and diagnostics:** Should `ghost_cells > 0` be
   included in Stage 2 tagging (requiring `FillBoundary`/`FillPatch` before
   `ErrorEst`), and should Python diagnostics stay valid-cell-only in Stage 3?
3. **AMReX-backed CuPy allocator default:** Confirm routing CuPy allocations
   through `amrex::The_Async_Arena()` vs `amrex::The_Arena()` on both CUDA and
   ROCm (checking HIP async-arena behavior on target ROCm versions).
4. **Rank consensus for scalar Python diagnostics:** Should `DiagnosticRunner`
   always verify bit-for-bit or tolerance-based agreement across ranks for
   returned `dict[str, float]` records (cheap single collective on a small
   vector), or check only in debug mode?
5. **Coupled multi-Field initialization:** Should `@sim.initial_condition`
   support binding multiple Fields in one callback in Stage 1, or keep
   single-Field callbacks first and add multi-Field binding once a coupled
   hydro/turbulence consumer needs it?
