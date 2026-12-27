# Distributing fork patches with Nix

Research groups often need custom PyQuokka changes—new physics operators, bug
fixes, or experimental schemes—that should be shared with collaborators or
archived for a paper **without** submitting upstream pull requests.

> **Prerequisite:** Complete the one-time
> [Nix and Lix setup (macOS and Linux)](../nix-setup.md) so `nix` works and the
> `pyquokka` binary cache is configured.

This guide is ordered from the simplest, most common workflows to the most
advanced:

| What you want to do | Section |
| --- | --- |
| Run someone else's fork or branch | [Run an existing fork](#run-an-existing-fork) |
| Apply a local `.patch` or unmerged commit in a simulation repo | [Apply a patch in a simulation repo](#apply-a-patch-in-a-simulation-repo) |
| Add new C++ physics without editing core PyQuokka | [Add an external C++ plugin](#add-an-external-c-plugin) |
| Share your fork so others can run or compose it | [Publish a reusable fork flake](#publish-a-reusable-fork-flake) |
| Stack two independent forks together | [Combine multiple forks](#combine-multiple-forks) |
| Deploy a patched build to an HPC cluster | [Build and deploy a patched HPC container (Apptainer)](#build-and-deploy-a-patched-hpc-container-apptainer) |
| Run automated tests on a fork | [Verify a fork with hermetic checks](#verify-a-fork-with-hermetic-checks) |
| Modify AMReX itself | [Patch or replace AMReX](#patch-or-replace-amrex) |
| Customize Nix derivations beyond `mkPatchOverlay` | [Custom nixpkgs overrides](#custom-nixpkgs-overrides) |

## Run an existing fork

If someone already published a fork flake (a repository containing a
`flake.nix` build recipe) or pushed a branch of a full git fork, you can run it
directly without cloning PyQuokka or writing any Nix files.

Nix installs every package into an isolated path like
`/nix/store/<hash>-amrex-26.08`, where `<hash>` is computed from all of its
inputs (source, compiler, libraries, flags). Before compiling anything, Nix
checks `https://cache.nixos.org` and `https://pyquokka.cachix.org` for that
exact hash—so AMReX, MPICH, and Python download as prebuilt binaries in
seconds, and only the patched `pyquokka` package compiles locally (without
affecting your other installs):

```bash
# Run a simulation case with the fork's PyQuokka CLI (everything after `--` goes to pyquokka)
nix run github:<author>/pyquokka-my-fork -- run my_case.py

# Pin a specific tag or commit SHA so future runs use the exact same version
nix run github:<author>/pyquokka-my-fork/<tag-or-sha> -- run my_case.py

# Open a shell with patched pyquokka, mpi4py, and mpiexec on PATH
nix develop github:<author>/pyquokka-my-fork
mpiexec -n 2 pyquokka run my_case.py
```

The same commands work on a full git fork branch
(`github:<owner>/pyquokka/<branch>`), though a full git fork replaces upstream
entirely and cannot easily be combined with another fork.

## Apply a patch in a simulation repo

To apply a small `.patch` file (a plain-text unified diff from `git diff` or
`git format-patch`) inside a simulation or paper repo, create a minimal
`flake.nix` next to your simulation scripts. A **flake** declares its `inputs`
(the pinned Git repositories it depends on) and `outputs` (the shells,
packages, or tests it provides):

- `nixpkgs.follows = "pyquokka/nixpkgs"` forces your flake to use the exact
  same `nixpkgs` (Nix's package collection) commit as upstream PyQuokka.
  **That single line keeps the binary cache working:** AMReX, MPICH, and Python
  keep identical `/nix/store` hashes and download from Cachix instead of
  rebuilding from source.
- An **overlay** is a layer of package overrides applied on top of `nixpkgs`.
  Upstream
  [`flake.nix`](https://github.com/BenWibking/pyquokka/blob/main/flake.nix)
  exports `pyquokka.overlays.default` (which adds `pkgs.pyquokka` and
  `pkgs.pyquokkaPackages`) and `pyquokka.lib.mkPatchOverlay` (which applies
  your `.patch` files to `pyquokka` and propagates the patched package into
  `pyEnv`, `pyquokka-testing`, and Linux `oci-image` automatically).
- `systems` and `forAllSystems` generate the same `devShell` for each platform
  PyQuokka supports (Apple Silicon macOS and Linux).

```nix
{
  inputs = {
    pyquokka.url = "github:BenWibking/pyquokka";
    # Match upstream's nixpkgs commit so AMReX, MPICH, and Python hit Cachix.
    nixpkgs.follows = "pyquokka/nixpkgs";
  };

  outputs = { pyquokka, nixpkgs, ... }:
    let
      systems = [ "aarch64-darwin" "x86_64-linux" "aarch64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [
              pyquokka.overlays.default
              (pyquokka.lib.mkPatchOverlay {
                versionSuffix = "+myfix";
                patches = [ ./0001-my-fix.patch ];
              })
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

Inside a Git repository, Nix flakes only see files tracked by Git (untracked
files are invisible to Nix), so stage new files before running `nix develop`:

```bash
git add flake.nix 0001-my-fix.patch
nix develop
```

The first run automatically creates a `flake.lock` file recording the exact Git
commit and checksum of every input (like `package-lock.json` or `Cargo.lock`);
commit `flake.lock` so collaborators (and future you) reproduce the exact same
build. During the build, Nix unpacks upstream PyQuokka into an isolated
temporary directory, applies each `.patch` file automatically (in Nix's
`patchPhase`), and compiles only the patched `pyquokka` package into
`/nix/store`.

### Pull an unmerged commit with `pkgs.fetchpatch`

If you want to try a single GitHub commit without saving a `.patch` file in
your repo, use `pkgs.fetchpatch`. Because Nix builds run in a sandbox with **no
network access**, Nix requires a SHA-256 content `hash` so it can download and
verify the patch before entering the sandbox. Pass `nixpkgs.lib.fakeHash` on
the first build—Nix will fail and print the exact `got: sha256-...` string to
paste in:

```nix
pyquokka.lib.mkPatchOverlay {
  versionSuffix = "+custom";
  # Using `pkgs: [ ... ]` gives access to `pkgs.fetchpatch` without tying the
  # overlay to a single OS or CPU architecture.
  patches = pkgs: [
    (pkgs.fetchpatch {
      name = "feature-commit.patch";
      # Use an immutable /commit/<sha>.patch URL; /pull/<N>.patch changes on force-push.
      url = "https://github.com/<owner>/pyquokka/commit/<full-40-char-sha>.patch";
      includes = [
        "CMakeLists.txt" "CMakePresets.json" "pyproject.toml"
        "cmake/*" "include/*" "plugins/*" "src/*" "python/*" "tests/*" "examples/*"
      ];
      hash = nixpkgs.lib.fakeHash; # replace with the sha256-... printed on first build
    })
  ];
}
```

> **Why `includes` matters (`pyquokkaSrc` filtering):** Upstream `flake.nix`
> copies only build-relevant files into the Nix store (`CMakeLists.txt`,
> `CMakePresets.json`, `README.md`, `pyproject.toml`, `cmake/`, `include/`,
> `LICENSES/`, `plugins/`, `src/`, `python/`, `tests/`, `examples/`). Files
> outside that set—such as `docs/`, `flake.nix`, `AGENTS.md`, or `.github/`—do
> not exist in the unpacked build tree, so a patch touching them fails with
> `can't find file to patch` unless filtered out.

## Add an external C++ plugin

If your changes only add new C++ operators, integrators, or diagnostics using
`pyquokka/source/v1` (see
[Adding an external plugin to a custom build](../plugin-authoring.md#adding-an-external-plugin-to-a-custom-build)),
prefer `extraPluginDirs` over `.patch` files. Because you never touch upstream
core files, there are no patch conflicts when upstream updates:

```nix
pyquokka.lib.mkPatchOverlay {
  versionSuffix = "+myplugin";
  extraPluginDirs = [ ./my-plugin ];      # directory containing pyquokka-plugin.cmake
  extraBuildInputs = pkgs: [ pkgs.gsl ];  # optional C++ library dependencies
  # patches = [ ... ];                    # optional: combine with core patches if needed
}
```

Nix copies the `./my-plugin` directory into the read-only `/nix/store` so the
sandboxed CMake build can compile it and hash its `SOURCES` and
`PROVENANCE_FILES` into PyQuokka's backend build identity. If two overlays both
set `extraPluginDirs`, `mkPatchOverlay` joins them with `;` into
`PYQUOKKA_EXTRA_PLUGIN_DIRS` automatically.

## Publish a reusable fork flake

When several people need your patches or plugins—or want to combine your fork
with another group's—put them in a small standalone repository:

```text
pyquokka-my-fork/
├── flake.nix
├── flake.lock
└── patches/
    └── 0001-my-change.patch
```

### 1. Export clean patches

In your PyQuokka git fork, scope `git format-patch` to the `pyquokkaSrc` paths
so excluded files (`docs/`, `flake.nix`, etc.) do not break patching:

```bash
git format-patch origin/main..HEAD -o patches/ -- \
  CMakeLists.txt CMakePresets.json pyproject.toml \
  cmake include plugins src python tests examples
```

For a single squashed diff instead of one patch per commit, use `git diff
origin/main..HEAD -- ... > patches/0001-my-fork.patch`.

### 2. Wrap them in `flake.nix`

A reusable fork flake exports three standard Nix outputs:
- `packages.default` — lets users run `nix run github:<author>/pyquokka-my-fork`
  (and `packages.oci-image` on Linux lets them build HPC containers).
- `devShells.default` — lets users run `nix develop github:<author>/pyquokka-my-fork`.
- `overlays.default` — lets other flakes layer your fork on top of their own
  pinned PyQuokka and combine it with other forks.

```nix
{
  description = "PyQuokka patch set for <your-fork-name>";

  inputs = {
    pyquokka.url = "github:BenWibking/pyquokka";
    nixpkgs.follows = "pyquokka/nixpkgs";
  };

  outputs = { pyquokka, nixpkgs, ... }:
    let
      lib = nixpkgs.lib;
      systems = [ "aarch64-darwin" "x86_64-linux" "aarch64-linux" ];
      forAllSystems = lib.genAttrs systems;

      overlay = pyquokka.lib.mkPatchOverlay {
        versionSuffix = "+myfork";
        patches = [ ./patches/0001-my-change.patch ];
        # extraPluginDirs = [ ./my-plugin ];
      };

      perSystem = forAllSystems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ pyquokka.overlays.default overlay ];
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
      overlays.default = overlay;
      packages = forAllSystems (system: perSystem.${system}.packages);
      devShells = forAllSystems (system: perSystem.${system}.devShells);
    };
}
```

Stage everything (`git add flake.nix patches/`), verify with `nix build`, and
commit `flake.lock`. Later, to move your fork onto a newer upstream PyQuokka
commit, rewrite `flake.lock` and re-test:

```bash
nix flake update pyquokka
nix flake check
```

If a patch stops applying cleanly after an update, rebase your fork branch onto
the new upstream commit, re-run `git format-patch`, and re-run
`nix flake check`.

## Combine multiple forks

Because overlays apply in list order to the same `pkgs` set, a simulation repo
can pin one upstream PyQuokka revision and stack multiple independent fork
overlays on top of it. Starting from the simulation `flake.nix` in
[Apply a patch in a simulation repo](#apply-a-patch-in-a-simulation-repo), add
the fork flakes under `inputs` and list their `overlays.default` in `overlays`:

```nix
  inputs = {
    pyquokka.url = "github:BenWibking/pyquokka";
    nixpkgs.follows = "pyquokka/nixpkgs";

    fork-a = {
      url = "github:group-a/pyquokka-eos-patch";
      inputs.pyquokka.follows = "pyquokka";
    };
    fork-b = {
      url = "github:group-b/pyquokka-cooling-patch";
      inputs.pyquokka.follows = "pyquokka";
    };
  };

  # In outputs = { pyquokka, nixpkgs, fork-a, fork-b, ... }:
  # pass all three overlays when importing nixpkgs:
  pkgs = import nixpkgs {
    inherit system;
    overlays = [
      pyquokka.overlays.default
      fork-a.overlays.default
      fork-b.overlays.default
    ];
  };
```

- `inputs.pyquokka.follows = "pyquokka"` forces every fork input to evaluate
  against the single upstream PyQuokka commit pinned in your `flake.lock`
  instead of pulling conflicting copies of upstream.
- `patches`, `amrexPatches`, `extraPluginDirs`, and `extraBuildInputs` merge
  automatically across `pyquokka`, `pyquokka-testing`, `pyEnv`, and Linux
  `oci-image`.
- If two patches edit overlapping lines, Nix fails loudly during `patchPhase`
  rather than silently overwriting code.

## Build and deploy a patched HPC container (Apptainer)

On a Linux machine or CI runner (such as GitHub Actions `ubuntu-latest`), build
the fork's `oci-image` output (`#oci-image` selects that named package from the
flake; `nix build -o result-oci` puts the container tarball in `/nix/store` and
creates a local `result-oci` symlink to it) and convert it into an Apptainer
`.sif` image:

```bash
nix build -o result-oci github:<author>/pyquokka-my-fork#oci-image
apptainer build pyquokka-my-fork.sif docker-archive://result-oci
```

Because `pkgs.pyquokkaPackages.oci-image` keeps upstream's dynamically linked
`amrex` and `mpi` (ELF `DT_RUNPATH` and `libmpi.so`), you can copy
`pyquokka-my-fork.sif` to an HPC cluster and swap in the host's MPICH-ABI
library (such as Cray MPICH) via `LD_LIBRARY_PATH` and bind mounts. See
[HPC and containers (Apptainer)](../user/hpc-and-containers.md).

## Verify a fork with hermetic checks

For a maintained fork, add a `checks` output to `flake.nix`. Running
`nix flake check` executes every check inside a clean, isolated (hermetic) Nix
sandbox—no network access and no leftover files from your machine—so CI catches
broken patches or failing tests on every `nix flake update pyquokka`.

Because `mkPatchOverlay` also patches `pkgs.pyquokkaPackages.pyquokka-testing`,
tests that import `pyquokka._testing_1d` or `pyquokka._testing_2d` can build a
test Python environment directly from it:

```nix
testPythonEnv = pkgs.pyquokkaPackages.python.withPackages (ps: [
  pkgs.pyquokkaPackages.pyquokka-testing
  pkgs.pyquokkaPackages.mpi4py
  ps.pytest
  ps.hypothesis
]);
```

Run `pytest` or `mpiexec` inside a Nix check derivation
(`pkgs.stdenv.mkDerivation`, setting `__darwinAllowLocalNetworking = true` on
macOS so MPI loopback works inside the sandbox, matching upstream `flake.nix`).

If your fork adds or modifies a physics operator, include property-based tests
(positivity, boundedness, flux consistency, symmetry, admissibility,
conservation, and box-decomposition invariance) and accuracy/convergence tests
against an independent reference for the supported 1D and 2D CPU backends. See
[Testing physics operators](../plugin-authoring.md#testing-physics-operators).

## Patch or replace AMReX

Avoid modifying AMReX unless your fork truly requires it: **any change to AMReX
changes its `/nix/store` hash, so it misses `https://pyquokka.cachix.org` and
compiles AMReX from source once per machine.**

When you do need a modified AMReX, choose one of two options:

- **Small AMReX patch (composable):** Pass `amrexPatches` to `mkPatchOverlay`.
  `pyquokka`, `pyquokka-testing`, and `oci-image` automatically link against
  the patched AMReX:

  ```nix
  pyquokka.lib.mkPatchOverlay {
    versionSuffix = "+amrexfix";
    amrexPatches = [ ./patches/amrex-0001-fix.patch ];
  }
  ```

- **AMReX git fork or branch:** Upstream `flake.nix` declares AMReX's source as
  a flake input named `amrex-src`, so you can swap it out with `follows`:

  ```nix
  inputs = {
    amrex-fork = {
      url = "github:<owner>/amrex/<branch-or-rev>";
      flake = false; # plain source repo, not a Nix flake itself
    };
    pyquokka = {
      url = "github:BenWibking/pyquokka";
      inputs.amrex-src.follows = "amrex-fork";
    };
    nixpkgs.follows = "pyquokka/nixpkgs";
  };
  ```

## Custom nixpkgs overrides

If you need build customizations that `mkPatchOverlay` does not expose—such as
a custom `postPatch` shell hook (commands run right after patches apply) or
extra Python packages in `pkgs.pyquokkaPackages.pyEnv`—append a standard
nixpkgs overlay (`final: prev: { ... }`) right after `mkPatchOverlay`. In an
overlay function, `prev` is the package set before your overlay and `final` is
the final package set after all overlays run (so referencing `final.pyquokka`
picks up your patches):

```nix
overlays = [
  pyquokka.overlays.default
  myPatchOverlay
  (final: prev: {
    pyquokkaPackages = prev.pyquokkaPackages // {
      pyEnv = prev.pyquokkaPackages.python.withPackages (ps: [
        final.pyquokka
        final.pyquokkaPackages.mpi4py
        ps.scipy
      ]);
    };
  })
];
```

## Reference and caveats

### `mkPatchOverlay` options

`pyquokka.lib.mkPatchOverlay` must be layered after `pyquokka.overlays.default`.
Every list option accepts either a plain list `[ ... ]` or a `pkgs: [ ... ]`
function (useful when referencing `pkgs.fetchpatch` or libraries like `pkgs.gsl`
without hardcoding a system).

| Option | Default | Effect |
| --- | --- | --- |
| `patches` | `[ ]` | `.patch` files or `pkgs.fetchpatch` derivations applied to `pyquokka` and `pyquokka-testing` |
| `extraPluginDirs` | `[ ]` | External plugin directories containing `pyquokka-plugin.cmake`, merged with `;` into `PYQUOKKA_EXTRA_PLUGIN_DIRS` |
| `extraBuildInputs` | `[ ]` | Extra C++ libraries added to `buildInputs` (e.g., `pkgs: [ pkgs.gsl ]`) |
| `amrexPatches` | `[ ]` | `.patch` files applied to `pyquokkaPackages.amrex` (triggers local AMReX rebuild) |
| `versionSuffix` | `""` | Appended to `pyquokka.version` (e.g., `"+myfork"`), keeping `pname = "pyquokka"` so `nix run` still finds `$out/bin/pyquokka` |

### Build identity and checkpoint compatibility

PyQuokka's backend build identity hashes all public headers under
`include/pyquokka/`, all compiled plugin sources and `PROVENANCE_FILES`
(including comments), compiler version, AMReX version, dimension (`1D`/`2D`),
precision, and backend. Checkpoints also record the native-extension SHA-256,
component catalog, and Execution Plan hash.

- Any patch touching C++ headers, plugins, or native runtime code produces a
  distinct build identity; checkpoints written by a patched build cannot be
  restarted with stock upstream PyQuokka (and vice versa).
- Commit `flake.lock` alongside simulation scripts and record
  `pyquokka components list --dimension <1|2>` and
  `pyquokka.build_identity(<1|2>)` in run provenance.

### Binary caches and disk hygiene

- **Keep `nixpkgs.follows = "pyquokka/nixpkgs"`:** Without it, your fork
  evaluates a different `nixpkgs` commit, produces different `/nix/store`
  hashes, and misses `https://pyquokka.cachix.org`.
- **Optional team binary cache:** If your fork patches AMReX or adds heavy C++
  dependencies, push builds to your own Cachix cache and tell users to append
  it with `extra-substituters` and `extra-trusted-public-keys` (never bare
  `substituters =`, which drops `cache.nixos.org` and `pyquokka.cachix.org`).
- **Disk hygiene:** Reuse one `nix develop` shell across multiple commands and
  keep `tmp_path_retention_policy = "failed"` in pytest configs so repeated
  runs do not fill `/tmp`.
