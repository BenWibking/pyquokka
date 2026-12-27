# Distributing fork patches with Nix

Research groups and contributors often need custom modifications to PyQuokka—such
as experimental physics operators, custom numerical schemes, or compiler and
runtime prototypes—that should be shared with collaborators or archived for a
paper **without** submitting pull requests upstream.

Upstream [`flake.nix`](https://github.com/BenWibking/pyquokka/blob/main/flake.nix)
exposes a nixpkgs overlay (`overlays.default`) and a composable patch-overlay
helper (`lib.mkPatchOverlay`). Fork authors can publish their changes as small,
reviewable `.patch` files (and optional external C++ source plugins) wrapped in
a thin downstream flake. Users consume those patches directly against a pinned
revision of upstream PyQuokka while still downloading prebuilt AMReX, MPICH,
Python, and C++ toolchains from `https://pyquokka.cachix.org` and
`https://cache.nixos.org`.

> **Prerequisite:** Both fork authors and consumers should complete the one-time
> [Nix and Lix setup (macOS and Linux)](../nix-setup.md) so flakes and the
> `pyquokka` Cachix binary cache are configured.

## Choosing a distribution pattern

Pick the lightest mechanism that fits your changes:

| Approach | Best for | Strengths | Trade-offs |
| --- | --- | --- | --- |
| **Patch overlay (`pyquokka.lib.mkPatchOverlay`)** | Small-to-medium forks of PyQuokka C++ or Python code | Composable with other overlays; automatically updates `pyquokka`, `pyquokka-testing`, `pyEnv`, and Linux `oci-image`; reuses Cachix for AMReX and MPICH | Patches must apply cleanly when updating the pinned upstream `pyquokka` input |
| **External source plugin (`extraPluginDirs`)** | Adding new C++ operators, integrators, or diagnostics without editing core PyQuokka | Zero merge conflicts with upstream core files; multiple plugin overlays merge `PYQUOKKA_EXTRA_PLUGIN_DIRS` automatically | Additive only—cannot modify core compiler, runtime, or built-in plugins (combine with `patches` if needed) |
| **Pinned `pkgs.fetchpatch`** | Consuming a single unmerged PR or commit directly in a simulation repo | No wrapper repository needed; SHA-256 verified | Consumer writes the overlay locally instead of running a standalone fork flake |
| **Full git fork flake** | Large, long-lived forks touching many files across the repository | Standard git branch/merge workflow; `nix run github:<owner>/pyquokka/<branch>` works directly | Hard to compose two independent forks; users replace upstream instead of layering on it |

If your changes only add new C++ physics components using `pyquokka/source/v1`,
prefer an external source plugin (see
[Adding an external plugin to a custom build](../plugin-authoring.md#adding-an-external-plugin-to-a-custom-build))
and package it with `extraPluginDirs` as shown in
[Combining patches with external C++ source plugins](#4-combining-patches-with-external-c-source-plugins).

## Upstream overlay API (`flake.nix`)

PyQuokka's flake exports two building blocks for downstream forks:

- **`pyquokka.overlays.default`** — A standard nixpkgs overlay (`final: prev: ...`)
  that adds `pkgs.pyquokka` and `pkgs.pyquokkaPackages` (`python`, `mpi`,
  `mpi4py`, `amrex`, `pyEnv`, `pyquokka`, `pyquokka-testing`, and on Linux
  `oci-image`). Every derived artifact (`pyquokka`, `pyquokka-testing`,
  `pyEnv`, and `oci-image`) references `final.pyquokka` and
  `final.pyquokkaPackages.*`, so downstream overlays propagate everywhere
  automatically.
- **`pyquokka.lib.mkPatchOverlay`** — Builds a composable nixpkgs overlay to
  layer after `pyquokka.overlays.default`. It accepts:
  - `patches` *(default `[ ]`)* — `.patch` files or `pkgs.fetchpatch`
    derivations applied to `pyquokka` and `pyquokka-testing`.
  - `amrexPatches` *(default `[ ]`)* — `.patch` files applied to
    `pyquokkaPackages.amrex` (and automatically linked by `pyquokka` and
    bundled into `oci-image`).
  - `extraPluginDirs` *(default `[ ]`)* — External plugin directories
    containing `pyquokka-plugin.cmake`, automatically merged with `;` into
    `PYQUOKKA_EXTRA_PLUGIN_DIRS` across stacked overlays.
  - `extraBuildInputs` *(default `[ ]`)* — Extra C++ library dependencies added
    to `buildInputs` for patched code or external plugins.
  - `versionSuffix` *(default `""`)* — Suffix appended to `pyquokka.version`
    (for example `"+myfork"`), keeping `pname = "pyquokka"` so `nix run` still
    resolves `$out/bin/pyquokka`.

  All four list arguments (`patches`, `amrexPatches`, `extraPluginDirs`, and
  `extraBuildInputs`) accept either a plain list `[ ... ]` or a `pkgs: [ ... ]`
  function so your exported `overlays.default` stays system-independent even
  when referencing `pkgs.fetchpatch` or C++ libraries like `pkgs.gsl`.

## For fork authors: providing Nix patches

### 1. Export clean patches from your fork

In your PyQuokka fork checkout, generate an ordered patch series against the
upstream base commit using `git format-patch`:

```bash
git format-patch origin/main..HEAD -o patches/ -- \
  CMakeLists.txt CMakePresets.json pyproject.toml \
  cmake include plugins src python tests examples
```

If you prefer a single squashed diff instead of one patch per commit:

```bash
git diff origin/main..HEAD -- \
  CMakeLists.txt CMakePresets.json pyproject.toml \
  cmake include plugins src python tests examples \
  > patches/0001-my-fork.patch
```

> **Important (`pyquokkaSrc` fileset filtering):** Upstream
> [`flake.nix`](https://github.com/BenWibking/pyquokka/blob/main/flake.nix)
> builds the `pyquokka` package from a filtered source fileset containing only
> `CMakeLists.txt`, `CMakePresets.json`, `README.md`, `pyproject.toml`,
> `cmake/`, `include/`, `LICENSES/`, `plugins/`, `src/`, `python/`, `tests/`,
> and `examples/`. Files outside that set—such as `docs/`, `flake.nix`,
> `AGENTS.md`, or `.github/`—are **not present** in the unpacked build tree.
> Always scope `git format-patch` or `git diff` to the included paths; otherwise
> Nix's `patchPhase` will fail with `can't find file to patch`.

Record the upstream commit SHA you exported against in your repository's README
or commit messages.

### 2. Wrap the patches in a consumer-ready `flake.nix`

Create a lightweight repository (for example `pyquokka-my-fork`) containing
your `patches/` directory and a `flake.nix`:

```text
pyquokka-my-fork/
├── flake.nix
├── flake.lock
└── patches/
    └── 0001-my-change.patch
```

```nix
{
  description = "PyQuokka patch set for <your-fork-name>";

  inputs = {
    pyquokka.url = "github:BenWibking/pyquokka";
    # Follow upstream PyQuokka's nixpkgs so AMReX, MPICH, Python, and stdenv
    # hit https://pyquokka.cachix.org and https://cache.nixos.org.
    nixpkgs.follows = "pyquokka/nixpkgs";
  };

  outputs = { self, pyquokka, nixpkgs }:
    let
      lib = nixpkgs.lib;
      systems = [ "aarch64-darwin" "x86_64-linux" "aarch64-linux" ];
      forAllSystems = lib.genAttrs systems;

      patchFiles = [
        ./patches/0001-my-change.patch
      ];

      # Exported overlay: downstream users can compose this with other forks.
      overlay = pyquokka.lib.mkPatchOverlay {
        versionSuffix = "+myfork";
        patches = patchFiles;
      };

      perSystem = forAllSystems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [
              pyquokka.overlays.default
              overlay
            ];
          };
        in
        {
          packages = {
            inherit (pkgs) pyquokka;
            default = pkgs.pyquokka;
          }
          // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            inherit (pkgs.pyquokkaPackages) oci-image;
          };

          devShells.default = pkgs.mkShell {
            packages = [
              pkgs.pyquokkaPackages.pyEnv
              pkgs.pyquokkaPackages.mpi
            ];
          };
        });
    in
    {
      # Composable outputs for downstream simulation or paper flakes.
      overlays.default = overlay;
      lib.patchFiles = patchFiles;

      packages = forAllSystems (system: perSystem.${system}.packages);
      devShells = forAllSystems (system: perSystem.${system}.devShells);
    };
}
```

Key details in this template:

- **`nixpkgs.follows = "pyquokka/nixpkgs"`** keeps your evaluation locked to
  the exact same compiler, Python, MPICH, and AMReX store paths cached on
  `https://pyquokka.cachix.org`. Only `pyquokka` itself rebuilds locally.
- **`overlays = [ pyquokka.overlays.default overlay ]`** wires your patches
  automatically into `pkgs.pyquokka`, `pkgs.pyquokkaPackages.pyquokka-testing`,
  `pkgs.pyquokkaPackages.pyEnv` (patched `pyquokka` + cached `mpi4py`), and on
  Linux `pkgs.pyquokkaPackages.oci-image`.
- **Export `overlays.default` (and `lib.patchFiles`)** so downstream consumers
  can stack your fork with another group's overlay instead of choosing only one.
- **Stage all files with git:** Nix flakes ignore untracked files in a git
  working tree. Run `git add flake.nix patches/` before testing with
  `nix build` or `nix flake lock`, and commit `flake.lock` so consumers get an
  exact pinned build.

### 3. Add hermetic `checks` to verify your patches

Add a `checks` output to your fork flake so you (and CI) can verify that your
patches still apply cleanly and pass tests whenever you bump upstream
`pyquokka`.

Because `mkPatchOverlay` applies your patches and plugins to
`pkgs.pyquokkaPackages.pyquokka-testing` as well, Hypothesis kernel tests that
import `pyquokka._testing_1d` / `pyquokka._testing_2d` can build a test Python
environment directly from it:

```nix
testPythonEnv = pkgs.pyquokkaPackages.python.withPackages (ps: [
  pkgs.pyquokkaPackages.pyquokka-testing
  pkgs.pyquokkaPackages.mpi4py
  ps.pytest
  ps.hypothesis
]);
```

Run your fork's `pytest` or MPI smoke tests inside a `pkgs.stdenv.mkDerivation`
check (setting `__darwinAllowLocalNetworking = true` on macOS for MPI loopback,
matching upstream `flake.nix`).

### 4. Combining patches with external C++ source plugins

If your fork adds an out-of-tree C++ source plugin directory containing
`pyquokka-plugin.cmake` (see
[Adding an external plugin to a custom build](../plugin-authoring.md#adding-an-external-plugin-to-a-custom-build)),
pass `extraPluginDirs` (and optional `extraBuildInputs`) to `mkPatchOverlay`—
either standalone or combined with `.patch` files:

```nix
overlay = pyquokka.lib.mkPatchOverlay {
  versionSuffix = "+myplugin";
  patches = patchFiles; # omit if you only add an external plugin
  extraPluginDirs = [ ./my-plugin ];
  extraBuildInputs = pkgs: [ pkgs.gsl ]; # optional C++ library dependencies
};
```

Each path literal (`./my-plugin`) copies cleanly into `/nix/store` so the
sandboxed CMake build can read `pyquokka-plugin.cmake` and hash all plugin
`SOURCES` and `PROVENANCE_FILES` into the backend build identity. If a consumer
stacks two overlays that both set `extraPluginDirs`, `mkPatchOverlay` merges
them into a single semicolon-separated `PYQUOKKA_EXTRA_PLUGIN_DIRS` list rather
than overwriting the earlier plugin.

### 5. Patching AMReX (only if your fork modifies AMReX)

Avoid overriding AMReX unless your fork actually changes AMReX itself—any
change to AMReX misses the prebuilt AMReX binaries on
`https://pyquokka.cachix.org` and compiles AMReX from source once per machine.

When you do need a modified AMReX, choose one of two patterns:

- **Small AMReX `.patch` file (composable via `mkPatchOverlay`):** Pass
  `amrexPatches` in your overlay:

  ```nix
  overlay = pyquokka.lib.mkPatchOverlay {
    versionSuffix = "+amrexfix";
    amrexPatches = [ ./patches/amrex-0001-fix.patch ];
    patches = patchFiles; # optional PyQuokka patches
  };
  ```

  Because `overlays.default` wires `pyquokka`, `pyquokka-testing`, and
  `oci-image` through `final.pyquokkaPackages.amrex`, all of them automatically
  build and bundle against your patched AMReX.

- **AMReX git fork or branch:** Upstream `flake.nix` declares `amrex-src` as a
  flake input, so you can swap it directly with `follows`:

  ```nix
  inputs = {
    amrex-fork = {
      url = "github:<owner>/amrex/<branch-or-rev>";
      flake = false;
    };
    pyquokka = {
      url = "github:BenWibking/pyquokka";
      inputs.amrex-src.follows = "amrex-fork";
    };
    nixpkgs.follows = "pyquokka/nixpkgs";
  };
  ```

  This automatically rebuilds `amrex`, `pyquokka`, `devShells`, `checks`, and
  `oci-image` against your AMReX fork.

## For users: consuming Nix patches without upstream PRs

### Run a fork directly

Once a fork author publishes a patch flake, users can run it directly without
cloning PyQuokka or waiting for an upstream PR:

```bash
# Run a simulation case with the patched PyQuokka CLI
nix run github:<author>/pyquokka-my-fork -- run my_case.py

# Pin a specific tag or commit for reproducible runs
nix run github:<author>/pyquokka-my-fork/<tag-or-sha> -- run my_case.py

# Enter a shell with the patched pyquokka, mpi4py, and mpiexec
nix develop github:<author>/pyquokka-my-fork
mpiexec -n 2 pyquokka run my_case.py
```

### Pin and compose multiple independent forks in a simulation repo

A simulation or paper repository can pin upstream PyQuokka and stack multiple
independent fork overlays onto the **same** upstream revision:

```nix
{
  description = "Simulation cases for <paper-or-project>";

  inputs = {
    pyquokka.url = "github:BenWibking/pyquokka";
    nixpkgs.follows = "pyquokka/nixpkgs";

    # Two independent third-party patch flakes (neither merged upstream)
    fork-a = {
      url = "github:group-a/pyquokka-eos-patch";
      inputs.pyquokka.follows = "pyquokka";
    };
    fork-b = {
      url = "github:group-b/pyquokka-cooling-patch";
      inputs.pyquokka.follows = "pyquokka";
    };
  };

  outputs = { self, pyquokka, nixpkgs, fork-a, fork-b }:
    let
      lib = nixpkgs.lib;
      systems = [ "aarch64-darwin" "x86_64-linux" "aarch64-linux" ];
      forAllSystems = lib.genAttrs systems;
    in
    {
      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [
              pyquokka.overlays.default
              fork-a.overlays.default
              fork-b.overlays.default
            ];
          };
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.pyquokkaPackages.pyEnv
              pkgs.pyquokkaPackages.mpi
            ];
          };
        });
    };
}
```

- `inputs.pyquokka.follows = "pyquokka"` ensures all patch flakes evaluate
  against the single upstream PyQuokka revision pinned in your `flake.lock`.
- Both forks' `patches`, `amrexPatches`, `extraPluginDirs`, and
  `extraBuildInputs` combine automatically across `pkgs.pyquokka`,
  `pkgs.pyquokkaPackages.pyEnv`, `pkgs.pyquokkaPackages.pyquokka-testing`, and
  Linux `pkgs.pyquokkaPackages.oci-image`.
- If two patch sets edit overlapping lines, Nix fails loudly during
  `patchPhase` rather than silently overwriting code. Resolve the overlap by
  dropping the conflicting patch or vendoring a combined local patch.

### Consume an unmerged PR or single commit with `pkgs.fetchpatch`

When someone shares a single commit or an open pull request without creating a
patch flake, pass a `pkgs: [ ... ]` function to `pyquokka.lib.mkPatchOverlay`
using `pkgs.fetchpatch` and a pinned SRI hash:

```nix
prOverlay = pyquokka.lib.mkPatchOverlay {
  versionSuffix = "+custom";
  patches = pkgs: [
    (pkgs.fetchpatch {
      name = "feature-commit.patch";
      # Prefer an immutable commit URL over a mutable /pull/<N>.patch URL.
      url = "https://github.com/<owner>/pyquokka/commit/<full-40-char-sha>.patch";
      # Filter out edits to files excluded from pyquokkaSrc (such as docs/ or flake.nix).
      includes = [
        "CMakeLists.txt"
        "CMakePresets.json"
        "pyproject.toml"
        "cmake/*"
        "include/*"
        "plugins/*"
        "src/*"
        "python/*"
        "tests/*"
        "examples/*"
      ];
      hash = "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
    })
  ];
};
```

Set `hash = lib.fakeHash;` on the first build so Nix reports the exact
`got: sha256-...` digest to paste into `flake.nix`.

> **Reproducibility tip:** GitHub `/pull/<N>.patch` URLs change whenever the PR
> author pushes or rebases, which breaks the pinned hash. Use an immutable
> `/commit/<sha>.patch` URL—or vendor the `.patch` file into your repository—for
> runs you need to reproduce later.

### Build and deploy a patched HPC container (Apptainer)

On a Linux workstation or Linux CI runner (such as GitHub Actions
`ubuntu-latest`), build the fork's OCI archive and convert it into an Apptainer
`.sif` image:

```bash
nix build -o result-oci github:<author>/pyquokka-my-fork#oci-image
apptainer build pyquokka-my-fork.sif docker-archive://result-oci
```

Because `pkgs.pyquokkaPackages.oci-image` reuses upstream's dynamically linked
`amrex` and `mpi` (verified by upstream's `hpc-mpi-abi` check to use ELF
`DT_RUNPATH` and `libmpi.so`), you can copy `pyquokka-my-fork.sif` to an HPC
cluster and swap in the host's MPICH-ABI library (such as Cray MPICH) via
`LD_LIBRARY_PATH` and bind mounts exactly as described in
[HPC and containers (Apptainer)](../user/hpc-and-containers.md).

## Provenance, testing, and maintenance

### Build identity and checkpoint compatibility

PyQuokka's backend build identity hashes all public headers under
`include/pyquokka/`, **all** compiled plugin source files and
`PROVENANCE_FILES` (including comments), compiler version, AMReX version,
spatial dimension (`1D` and `2D`), precision, and backend. Checkpoints also
record the installed native-extension SHA-256, component catalog, and Execution
Plan hash.

- Any patch that edits C++ headers, compiled plugins, or native runtime code
  produces a distinct build identity. Checkpoints written by a patched build
  cannot be restarted with stock upstream PyQuokka (and vice versa).
- Always commit `flake.lock` alongside your simulation scripts and record
  `pyquokka components list --dimension <1|2>` and
  `pyquokka.build_identity(<1|2>)` in your run provenance.

### Testing patched physics operators

Shipping a fork outside upstream does not relax numerical correctness
requirements. If your patches add or modify a physics operator, include
property-based tests (positivity, local boundedness, flux consistency,
symmetry, admissibility, conservation, and box-decomposition invariance) and
accuracy/convergence tests against an independent reference in your fork's
`checks`, covering the supported 1D and 2D CPU backends. See
[Testing physics operators](../plugin-authoring.md#testing-physics-operators).

### Tracking upstream updates

To advance your patch flake to a newer upstream PyQuokka commit:

```bash
nix flake update pyquokka
nix flake check
```

If upstream changes conflict with a patch file, rebase your fork branch onto
the new upstream commit, re-run `git format-patch` (scoped to `pyquokkaSrc`
paths), and re-run `nix flake check`.

### Binary cache and disk hygiene

- **Keep `nixpkgs.follows = "pyquokka/nixpkgs"`:** Removing `follows` causes
  your fork to evaluate a different nixpkgs revision and miss
  `https://pyquokka.cachix.org`, rebuilding MPICH and AMReX from source.
- **Optional fork binary cache:** If a team shares a fork that patches AMReX or
  adds heavy C++ dependencies, the fork author can push builds to their own
  Cachix cache and instruct users to append it with `extra-substituters` and
  `extra-trusted-public-keys` (never bare `substituters =`, which overwrites
  `cache.nixos.org` and `pyquokka.cachix.org`).
- **Disk hygiene:** Run multiple commands inside a single `nix develop` shell
  rather than spawning a new shell per command, and keep
  `tmp_path_retention_policy = "failed"` in pytest configurations so repeated
  runs do not accumulate plotfiles under `/tmp`.
- **Advanced overrides:** If a fork needs derivation customizations beyond what
  `mkPatchOverlay` exposes (for example custom `postPatch` hooks or adding
  extra Python packages to `pyquokkaPackages.pyEnv`), add a standard nixpkgs
  overlay `final: prev: { ... }` right after `mkPatchOverlay` in your
  `overlays` list.
