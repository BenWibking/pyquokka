# PyQuokka

PyQuokka is an executable prototype of a typed physics-graph compiler and a
native adaptive-mesh-refinement runtime built on
[AMReX](https://amrex-codes.github.io/amrex/). Python describes a simulation
and supplies small initialization, refinement, and steering callbacks. C++
validates and lowers that description into a deterministic Execution Plan,
then owns the distributed mesh state, time integration, AMR synchronization,
diagnostics, and checkpoints.

The project is exploring whether explicit semantic Fields and constrained
resource effects can make multiphysics composition safer without moving
performance-critical execution into Python. It is a deliberately limited
prototype, not a production replacement for Quokka.

## Quick start

The reproducible development and CI environment is managed by
[Nix](https://nixos.org/) flakes (`flake.nix`), with standard C++ builds via
`CMakePresets.json`.

> **First-time Nix users (macOS & Linux):** Before running `nix develop`,
> complete the one-time [Nix setup and binary caching](#nix-setup-and-binary-caching-macos-and-linux)
> steps below (full guide: [`docs/nix-setup.md`](docs/nix-setup.md)) to enable
> flakes and register the `pyquokka` Cachix binary cache with `nix-daemon`.
> Without that setup, Nix either errors on disabled `nix-command`/`flakes` or
> warns `ignoring untrusted substituter` and compiles MPICH and AMReX from
> source.

From the repository root:

```bash
# Enter the pinned development shell (or auto-load with direnv via .envrc)
nix develop

# Create a local Python virtual environment inheriting Nix packages and install editable 1D
python -m venv --system-site-packages .venv
source .venv/bin/activate
CMAKE_ARGS="-DPYQUOKKA_SPACEDIM=1 -DPYQUOKKA_BUILD_TESTING_MODULE=ON" \
  python -m pip install --no-build-isolation --no-deps -e .

# Run the 1D test suite, inspect a compiled plan, and run an example
python -m pytest -q
pyquokka inspect examples/advection_amr.py --stage execution
pyquokka run examples/advection_amr.py
```

The run writes diagnostics and checkpoints under `pyquokka-output/`; checkpoint
directories are never silently overwritten.

The ideal-gas acoustic-wave example is another small one-dimensional case:

```bash
pyquokka run examples/hydro_acoustic.py
```

PyQuokka's native extension is compiled for one spatial dimension at a time.
To build and test the two-dimensional configuration:

```bash
CMAKE_ARGS="-DPYQUOKKA_SPACEDIM=2 -DPYQUOKKA_BUILD_TESTING_MODULE=ON" \
  python -m pip install --no-build-isolation --no-deps -e .
python -m pytest -q tests/test_components.py
python -m pytest -q tests/test_hydro.py tests/test_hydro_properties.py tests/test_runtime_properties.py
pyquokka inspect examples/hydro_richtmeyer_meshkov.py --stage execution
pyquokka run examples/hydro_richtmeyer_meshkov.py
```

Re-run the 1D editable install before returning to one-dimensional cases or
tests. Alternatively, use `nix build .#pyquokka-1d` and `nix build .#pyquokka-2d`
or the separate `CMakePresets.json` build directories (`build/1d-release`,
`build/2d-release`) to keep 1D and 2D builds side by side.

## A simulation case

A case is a Python file that defines exactly one `Simulation`. It selects
components by stable ID and refers to their Fields through the returned
component handles:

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
    ),
    output_directory="output",
)

advection = sim.add(
    "org.pyquokka.advection:upwind",
    velocity=(1.0,),
    cfl=0.8,
)
sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")
sim.add_diagnostic(
    "org.pyquokka.diagnostic:conserved_mass",
    field=advection.scalar,
    every=1,
)

@sim.initial_condition(advection.scalar)
def initialize(ctx):
    for block in ctx.blocks(include_ghosts=False):
        x = block.cell_centers(0)
        block.array[...] = 1.0 + 0.1 * ctx.xp.sin(2.0 * math.pi * x)

@sim.refinement_policy
def refine_middle(ctx):
    x = ctx.cell_centers(0)
    ctx.tag_where((x >= 0.25) & (x < 0.75))

sim.run(stop_time=1.0)
```

Callbacks receive local, callback-scoped views; complete AMR levels remain
distributed C++ `MultiFab`s. See
[`examples/advection_amr.py`](examples/advection_amr.py) for steering and
checkpoint requests, [`examples/hydro_acoustic.py`](examples/hydro_acoustic.py)
for Euler hydrodynamics, and
[`examples/hydro_richtmeyer_meshkov.py`](examples/hydro_richtmeyer_meshkov.py)
for a two-dimensional setup.

## Command-line interface

After installing PyQuokka into your active environment, use the `pyquokka` CLI:

```bash
# Run a case, optionally overriding its stop time or restart path.
pyquokka run examples/advection_amr.py
pyquokka run examples/advection_amr.py --stop-time 0.5
pyquokka run examples/advection_amr.py --restart pyquokka-output/chk00005

# Inspect one native compiler stage.
pyquokka inspect examples/advection_amr.py --stage semantic
pyquokka inspect examples/advection_amr.py --stage resolved
pyquokka inspect examples/advection_amr.py --stage execution
pyquokka inspect examples/advection_amr.py --stage memory

# Discover components compiled into this extension.
pyquokka components list
pyquokka components inspect org.pyquokka.hydro:euler_hllc

# Verify checkpoint structure and provenance, optionally against a case.
pyquokka checkpoint verify pyquokka-output/chk00005
pyquokka checkpoint verify pyquokka-output/chk00005 --case examples/advection_amr.py
```

The stock extension contains:

| Kind | Component ID | Purpose |
| --- | --- | --- |
| Operator | `org.pyquokka.advection:upwind` | First-order scalar advection |
| Operator | `org.pyquokka.hydro:euler_hllc` | Ideal-gas Euler Transport Flux with PLM-HLLC reconstruction |
| Integrator | `org.pyquokka.integrator:subcycled_forward_euler` | Forward Euler with AMR subcycling |
| Integrator | `org.pyquokka.integrator:ssprk2` | Two-stage SSP-RK2 |
| Diagnostic | `org.pyquokka.diagnostic:conserved_mass` | Hierarchy-wide conserved-mass reduction |

## Architecture

Python is the case-description language, not the compiler or runtime. A case
selects compiled C++ components and registers leaf callbacks. The native
compiler lowers it through three inspectable forms:

1. The Semantic Graph records component instances, Fields, stable semantic
   types, capabilities, parameters, and callbacks.
2. The Resolved Graph introduces versioned Resources and AMR operations.
3. The Execution Plan binds storage, invocations, schedules, time values, and
   timestep constraints. It is the sole runtime input.

Physics Tasks are Method-of-Lines Operators: they evaluate an explicit
right-hand side from a Runge-Kutta Stage and do not own integration. They may
contribute either a face-centered Transport Flux, which participates in AMR
flux-register accounting and reflux, or a cell-centered Local Source, which
does not. The native stage update combines contributions and is the sole
creator of next state.

The C++ runtime owns ratio-two subcycling, temporal FillPatch, reflux,
average-down, dynamic regridding, diagnostic scheduling, safe-point steering,
MPI consensus, plotfiles, and restart. Checkpoints contain native AMReX data
plus the build identity, extension hash, component IDs, canonical Execution
Plan, case-script hash, hierarchy metadata, diagnostics, and steering history.
Incompatible restarts are rejected before field data are read.

See [`CONTEXT.md`](CONTEXT.md) for the domain vocabulary and
[`docs/architecture.md`](docs/architecture.md) for the detailed ownership and
execution model.

## Source plugins

Physics operators, integrators, and diagnostics use the versioned C++ source
interface under `pyquokka/source/v1`. They are compiled into the same native
extension as the compiler and runtime. There is no plugin binary ABI, dynamic
loader, entry-point discovery, or independently installable plugin wheel.

A custom build can add source directories with
`PYQUOKKA_EXTRA_PLUGIN_DIRS`:

```bash
CMAKE_ARGS="-DPYQUOKKA_EXTRA_PLUGIN_DIRS=/absolute/path/to/my-plugin" \
  python -m pip install . --no-build-isolation --force-reinstall
```

See [`docs/plugin-authoring.md`](docs/plugin-authoring.md) for the typed
authoring API, AMReX kernel requirements, and CMake integration.

## Implemented scope

The current runtime supports:

- one- and two-dimensional, double-precision CPU builds;
- periodic domains;
- at most two fine AMR levels with refinement ratio two;
- subcycled time integration and dynamic regridding;
- one packed, checkpointed, cell-centered state bundle with conservative
  cell-average transfer;
- synchronized diagnostics, plotfiles, steering, and exact-identity restart;
- MPI-distributed AMReX state.

Not yet implemented are three-dimensional builds, physical boundary
conditions, no-subcycling schedules, production GPU execution, implicit
solvers, checkpoint migration, or a Python-free executable frontend. The
stock hydro operator additionally omits PPM, dual energy, first-order flux
correction and retry, passive scalars, MHD, dust, and radiation.

Documents titled as proposals describe possible future designs rather than
current behavior.

## Development

Inside `nix develop` (or any environment providing CMake, Ninja, AMReX, MPICH,
OpenSSL, nanobind, and Python):

```bash
# Native C++ build and CTest suite (separate 1D and 2D build directories)
cmake --preset 1d-release
cmake --build --preset 1d-tests
ctest --preset 1d-release

cmake --preset 2d-release
cmake --build --preset 2d-tests
ctest --preset 2d-release

# Multi-rank MPI smoke tests (after editable 1D install)
mpiexec -n 2 python tests/mpi_smoke.py
python tests/mpi_cli_smoke.py

# Hermetic Nix check suite matching CI (1D/2D C++, Python, and docs)
nix flake check

# Build or serve the mdBook documentation
mdbook build
mdbook serve --open
```

### HPC clusters (Apptainer / OCI)

On Linux, Nix builds OCI container images directly from `flake.nix` without a
Docker daemon, and CI publishes them to GHCR on pushes to `main`:

```bash
# On an HPC cluster (pull from GHCR)
apptainer pull docker://ghcr.io/<owner>/pyquokka-1d:latest
apptainer exec pyquokka-1d_latest.sif pyquokka run examples/advection_amr.py

# Or convert a locally built Nix OCI image on Linux
nix build .#oci-image-1d
apptainer build pyquokka-1d.sif docker-archive://result
```

Binaries in the Linux images link MPICH (`libmpi.so.12`) via `DT_RUNPATH`, so
clusters using MPICH-ABI-compatible host MPI (such as Cray MPICH) can override
`libmpi.so.12` via `LD_LIBRARY_PATH` / bind mounts. On clusters where containers
are not used, build natively with `CMakePresets.json` against cluster modules.

### Nix setup and binary caching (macOS and Linux)

Both `flake.nix` (`nixConfig`) and `.github/workflows/ci.yml` are wired to the
public `pyquokka` Cachix cache (`https://pyquokka.cachix.org`), so developers
can pull prebuilt AMReX, MPICH, and toolchain artifacts directly from CI.

On a standard multi-user Nix install, two defaults will bite you if skipped:
`nix-command`/`flakes` are disabled by default, and `nix-daemon` ignores
client-specified `extra-substituters` / `extra-trusted-public-keys` (even if
you answer `y` at the `nix develop` prompt) unless they are configured in the
system daemon config and `nix-daemon` is restarted.

1. **Install Nix** (then open a new terminal so `nix` is on `PATH`):
   ```bash
   # macOS
   sh <(curl --proto '=https' --tlsv1.2 -L https://nixos.org/nix/install)

   # Linux (multi-user daemon)
   sh <(curl --proto '=https' --tlsv1.2 -L https://nixos.org/nix/install) --daemon
   ```

2. **Enable flakes and trust the PyQuokka binary cache** (use `extra-*` so
   `https://cache.nixos.org` is preserved):
   ```bash
   sudo tee -a /etc/nix/nix.conf >/dev/null <<'EOF'

   # PyQuokka: enable flakes and prebuilt Cachix binary cache
   extra-experimental-features = nix-command flakes
   extra-substituters = https://pyquokka.cachix.org
   extra-trusted-public-keys = pyquokka.cachix.org-1:ll9b9JtBhOSIJXjIV24ok1W02HlYjvFW1h4po/da4ew=
   EOF

   # Optional on personal workstations (silences flake nixConfig warnings):
   # macOS:
   echo "extra-trusted-users = @admin" | sudo tee -a /etc/nix/nix.conf
   # Linux:
   # echo "extra-trusted-users = $USER" | sudo tee -a /etc/nix/nix.conf
   ```

3. **Restart `nix-daemon`** (required for changes to take effect):
   ```bash
   # macOS
   sudo launchctl kickstart -k system/org.nixos.nix-daemon

   # Linux (systemd)
   sudo systemctl restart nix-daemon
   ```

4. **Verify** before running `nix develop` (should list `nix-command`,
   `flakes`, `https://cache.nixos.org`, `https://pyquokka.cachix.org`, and
   `pyquokka.cachix.org-1:...`):
   ```bash
   nix config show | grep -E '^(experimental-features|substituters|trusted-public-keys|trusted-users)'
   ```

See [`docs/nix-setup.md`](docs/nix-setup.md) for NixOS configuration, shared
multi-user machines (without `extra-trusted-users`), `direnv`, and
troubleshooting (including recovering from an interrupted source build or
`SQLite database ... is busy` / store lock messages).

The generated documentation is written to `book/`. Because build identity and
native contracts are dimension-specific, rebuild the active editable
extension after changing C++ headers, component sources, or the configured
dimension. Run one- and two-dimensional test subsets in separate processes.
