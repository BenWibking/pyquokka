# HPC and containers (Apptainer)

CI publishes a single Linux OCI container image built directly from
[`flake.nix`](https://github.com/BenWibking/pyquokka/blob/main/flake.nix) to
GitHub Container Registry (GHCR). The image includes Python, `pyquokka`,
`mpi4py`, AMReX, MPICH, and both the 1D and 2D native backends, so you do not
need Nix on an HPC cluster.

## Pulling and running with Apptainer

Pull the latest image (or pin a commit using the `sha-<12-char-sha>` tag):

```bash
apptainer pull docker://ghcr.io/<owner>/pyquokka:latest
```

Run any 1D or 2D Python simulation case using the same `.sif` file—the case
script selects the spatial dimension at runtime:

```bash
apptainer exec pyquokka_latest.sif pyquokka run examples/advection_amr.py
apptainer exec pyquokka_latest.sif pyquokka run examples/hydro_richtmeyer_meshkov.py
```

The container's default command is `/bin/pyquokka --help`.

## Multi-node MPI and host MPICH ABI override

The Linux image is built and verified in CI (`hpc-mpi-abi` in `flake.nix`) so
that AMReX and the PyQuokka native extensions dynamically link `libmpi.so` and
use ELF `DT_RUNPATH` rather than legacy `DT_RPATH`. This lets HPC sites replace
the container's bundled MPICH with an MPICH-ABI-compatible host MPI (such as
Cray MPICH) at runtime via `LD_LIBRARY_PATH` and bind mounts without rebuilding
the image.

A typical Slurm launch overrides `LD_LIBRARY_PATH` with the host's MPICH-ABI
library directory and binds the required host interconnect libraries (check your
site's Apptainer/Singularity MPI documentation for the exact bind paths):

```bash
srun -N 2 -n 16 \
  apptainer exec \
    --bind /opt/cray:/opt/cray \
    --env "LD_LIBRARY_PATH=/path/to/host/mpich-abi/lib:${LD_LIBRARY_PATH:-}" \
    pyquokka_latest.sif \
    pyquokka run my_case.py
```

For single-node testing or clusters using the container's bundled MPICH directly:

```bash
apptainer exec pyquokka_latest.sif mpiexec -n 4 pyquokka run my_case.py
```

> **Note for Linux cloud/VM environments:** If `libfabric` attempts to use an
> unsupported RDMA provider, set `FI_PROVIDER=tcp`.

## Headless cluster workflows

- **Save Execution Plan flowcharts without a browser:**
  ```bash
  apptainer exec pyquokka_latest.sif \
    pyquokka flowchart my_case.py --no-open -o plan.html
  ```
- **Control batch-job logs:** Use `--log-interval N` for fixed-step progress
  output, `--profile` for a phase timing summary, or `--json` for a single
  machine-readable summary line emitted on the I/O rank. See
  [CLI, outputs, and checkpoints](cli-and-outputs.md).
- **Keep provenance identical for restarts:** Checkpoints record the installed
  native-extension hash and build identity. When restarting a job on a cluster,
  pin an immutable image tag (`sha-<12-char-sha>`) rather than `latest` so
  rebuilds do not invalidate existing checkpoints.

## Building the OCI image locally (Linux)

On a Linux host with Nix/Lix configured, you can build the same OCI archive
locally:

```bash
nix build -o result-oci .#oci-image
```

To build an Apptainer image that includes custom fork patches or external C++
source plugins without upstreaming a PR, see
[Distributing fork patches with Nix](../developer/nix-patches-for-forks.md#build-and-deploy-a-patched-hpc-container-apptainer).
