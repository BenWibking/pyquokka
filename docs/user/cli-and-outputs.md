# CLI, outputs, and checkpoints

Installing PyQuokka provides the `pyquokka` command (also runnable as
`python -m pyquokka.cli`). Every subcommand operates in its own Python process
and automatically selects the 1D or 2D native backend needed by your case file
or checkpoint.

## Running simulations: `pyquokka run`

```bash
pyquokka run <case.py> [options]
```

Common examples:

```bash
# Run a case using the stop_time declared in the script
pyquokka run examples/advection_amr.py

# Override stop_time without editing the script
pyquokka run examples/advection_amr.py --stop-time 0.5

# Restart from an existing checkpoint and continue to a later stop_time
pyquokka run examples/advection_amr.py \
  --restart pyquokka-output/chk00005 \
  --stop-time 2.0

# Run across multiple MPI ranks
mpiexec -n 2 pyquokka run examples/hydro_acoustic.py
```

### Options for `pyquokka run`

| Flag | Description |
| --- | --- |
| `--stop-time FLOAT` | Override the `stop_time` passed to `sim.run(...)` in the case script. Required if the script does not call `sim.run(...)` with a `stop_time`. |
| `--restart PATH` | Restore state, parameters, diagnostics, and steering history from checkpoint directory `PATH` before continuing. |
| `-q`, `--quiet` | Suppress human-readable runtime logs. Mutually exclusive with `-v`/`--verbose`. |
| `-v`, `--verbose` | Log every coarse step, timestep limiter, diagnostic records, and per-level state fingerprints. Mutually exclusive with `-q`/`--quiet`. |
| `--log-interval N` | Emit progress every `N` coarse steps (`N >= 1`) instead of automatic time-based throttling. |
| `--json` | Suppress human-readable logs and print a single machine-readable JSON summary line on the I/O rank containing `cell_updates`, `checkpoints`, `coarse_steps`, `final_time`, `plan_sha256`, `plotfiles`, `stopped_by_steering`, and `wall_time_seconds`. |
| `--profile` | Print a phase timing breakdown at the end of the run and enable AMReX `TinyProfiler` output when compiled in (disabled if `--json` is set). |

All human-readable output and `--json` output are emitted exclusively on the
AMReX I/O rank (rank 0).

## Inspecting compiled plans: `pyquokka inspect`

Compile a case without running it and print one of the compiler's deterministic
outputs:

```bash
pyquokka inspect <case.py> --stage <semantic|resolved|execution|memory>
```

| Stage | Output |
| --- | --- |
| `semantic` | Canonical JSON of the Semantic Graph (components, Semantic Types, ownership, capabilities, parameters, callbacks). |
| `resolved` | Canonical JSON of the Resolved Graph (versioned logical Resources and coarse-grained AMR operations). |
| `execution` | Canonical JSON of the authoritative Execution Plan (mesh, storage bindings, inferred per-axis ghost widths, bound invocations, subcycle loops, Lifecycle Predicates, and coefficients). |
| `memory` | Human-readable summary of packed storage bundles, component offsets, allocated ghost widths (with reasons), diagnostic synchronization order, and `plan sha256`. |

## Visualizing Execution Plans: `pyquokka flowchart`

Compile a case without running it and generate a self-contained interactive HTML
diagram of its Execution Plan:

```bash
# Write a temporary HTML file and open it in your default browser
pyquokka flowchart examples/advection_amr.py

# Write to a chosen path without launching a browser (useful on clusters/SSH)
pyquokka flowchart examples/advection_amr.py --no-open -o plan.html
```

The command prints the resolved path of the generated HTML file.

## Querying installed components: `pyquokka components`

```bash
# List compiled components for a specific dimension (defaults to first installed)
pyquokka components list --dimension 1
pyquokka components list --dimension 2

# Inspect one component along with the backend's build identity
pyquokka components inspect org.pyquokka.hydro:euler_hllc --dimension 2
```

## Verifying checkpoints: `pyquokka checkpoint verify`

Validate a checkpoint's structure, software identity, and (optionally) match
against a specific simulation case **before** loading field data:

```bash
# Verify against the currently installed backend (dimension read from checkpoint)
pyquokka checkpoint verify pyquokka-output/chk00005

# Verify both software identity and exact match against a case's Execution Plan
pyquokka checkpoint verify pyquokka-output/chk00005 --case examples/advection_amr.py
```

In Python, call `qk.verify_checkpoint(path)` or
`qk.verify_checkpoint(path, simulation=sim, compiled=sim.compile())`. On a
mismatch, standalone verification raises `pyquokka.errors.CheckpointMismatchError`
without reading field data.

## Output files

Outputs are written inside the `output_directory` configured on `qk.Simulation`:

### Plotfiles (`plt00000`, `plt00020`, ...)

- Written in standard AMReX plotfile format when `plot_interval` is set to a
  positive integer.
- Includes the initial condition at step 0 (`plt00000`) and every
  `plot_interval` completed coarse steps thereafter.
- Always written at synchronized hierarchy states (valid cells after reflux and
  average-down).
- Compatible with standard AMReX visualization and analysis tools (such as
  [yt](https://yt-project.org/) and AMReX `fextract`/`fcompare`).

### Checkpoints (`chk00005`, ...)

- Written at synchronized coarse-step boundaries when a steering callback
  returns `qk.RequestCheckpoint()`.
- Contains native AMReX `VisMF` field data, hierarchy metadata, diagnostic
  history and opaque diagnostic state, the full steering log, the canonical
  Execution Plan, and `SoftwareManifest.json`.
- The `VisMF` headers do not list the extrema of each box. Tools that read them
  should use plotfiles instead.

### Exact-provenance restart rules

PyQuokka enforces strict provenance on restart to prevent silently resuming a
simulation with changed physics or layout. A checkpoint records:

- the backend **build identity** (all public headers under `include/pyquokka/`,
  compiled plugin source files and provenance files, compiler, AMReX version,
  dimension, precision, backend);
- the SHA-256 hash of the installed native extension binary;
- the list of compiled plugin/component versions;
- the SHA-256 hash of the canonical **Execution Plan**; and
- the SHA-256 hash of the simulation script.

Any mismatch—including changing a parameter in the case file, altering the
domain or AMR configuration, switching to a differently built container image,
or editing a compiled plugin source file—is **rejected before field data are
read**. Checkpoint migration across incompatible builds or plans is not
implemented in the prototype.
