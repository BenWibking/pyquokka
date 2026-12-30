{
  description = "PyQuokka typed physics-graph compiler and native AMReX runtime";

  # Configure Cachix in the installer and CI, not here: Lix asks for
  # flake trust even when the daemon already has the same cache and key.
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    amrex-src = {
      url = "github:AMReX-Codes/amrex/26.08";
      flake = false;
    };
  };

  outputs = { self, nixpkgs, amrex-src }:
    let
      lib = nixpkgs.lib;
      systems = [ "aarch64-darwin" "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: lib.genAttrs systems (system: f system);

      pyquokkaFiles = lib.fileset.unions [
        ./CMakeLists.txt
        ./CMakePresets.json
        ./README.md
        ./pyproject.toml
        ./cmake
        ./include
        ./LICENSES
        ./plugins
        ./src
        ./python
        ./tests
        ./examples
      ];

      pyquokkaSrc = lib.fileset.toSource {
        root = ./.;
        fileset = pyquokkaFiles;
      };

      # The native tests compile the example in the plugin authoring guide.
      cppCheckSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          pyquokkaFiles
          ./docs/plugin-authoring.md
        ];
      };

      docsSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          ./book.toml
          ./docs
          ./README.md
          ./CONTEXT.md
          ./RISKS.md
        ];
      };

      pyquokkaOverlay = final: prev:
        let
          python = final.python312;
          pyPkgs = python.pkgs;

          # Work around a nixpkgs Darwin bug where mpich's postFixup only
          # matches `libmpi.dylib*` (missing versioned `libmpi.*.dylib` and
          # other dylibs), causing output cycles and breaking ad-hoc Mach-O
          # code signatures when run after signing. Running in preFixup strips
          # stray configure-line references before Darwin code signing.
          # Keep `pkgs.mpich` untouched on Linux so it pulls from cache.nixos.org.
          mpi =
            if prev.stdenv.hostPlatform.isDarwin then
              prev.mpich.overrideAttrs (old: {
                preFixup = (old.preFixup or "") + ''
                  remove-references-to \
                    -t "''${!outputBin}" \
                    -t "''${!outputDev}" \
                    -t "''${!outputDoc}" \
                    -t "''${!outputMan}" \
                    $(find "$out" -type f)
                  remove-references-to \
                    -t "''${!outputDev}" \
                    -t "''${!outputDoc}" \
                    -t "''${!outputMan}" \
                    $(find "$bin" -type f)
                '';
                postFixup = "";
              })
            else
              prev.mpich;

          mpi4py = (pyPkgs.mpi4py.override { mpi = final.pyquokkaPackages.mpi; }).overridePythonAttrs (_: {
            # Work around nixpkgs pythonMetadataCheckPhase failing with mpich 5.0.2
            dontCheckPythonMetadata = true;
          });

          amrex = final.stdenv.mkDerivation {
            pname = "amrex";
            version = "26.08";
            src = amrex-src;

            nativeBuildInputs = [
              final.cmake
              final.ninja
              final.pkg-config
            ];

            propagatedBuildInputs = [ final.pyquokkaPackages.mpi ];

            cmakeFlags = [
              "-DAMReX_SPACEDIM=1;2"
              "-DAMReX_MPI=ON"
              "-DAMReX_OMP=OFF"
              "-DAMReX_PRECISION=DOUBLE"
              "-DAMReX_FORTRAN=OFF"
              "-DAMReX_PIC=ON"
              "-DBUILD_SHARED_LIBS=ON"
              "-DAMReX_TINY_PROFILER=ON"
              "-DAMReX_BUILD_TUTORIALS=OFF"
              "-DAMReX_ENABLE_TESTS=OFF"
            ];

            meta = with lib; {
              description = "AMReX 1D/2D MPI double-precision library for PyQuokka";
              homepage = "https://amrex-codes.github.io/amrex/";
              license = licenses.bsd3;
              platforms = systems;
            };
          };

          mkPyQuokka = { withTestingModule ? false }:
            pyPkgs.buildPythonPackage {
              pname = "pyquokka";
              version = "0.1.0";
              pyproject = true;
              src = pyquokkaSrc;

              build-system = [
                pyPkgs.scikit-build-core
                pyPkgs.nanobind
              ];

              nativeBuildInputs = [
                final.cmake
                final.ninja
                final.pkg-config
                final.pyquokkaPackages.mpi
              ];

              buildInputs = [
                final.pyquokkaPackages.amrex
                final.pyquokkaPackages.mpi
                final.openssl
              ];

              dependencies = [
                pyPkgs.numpy
              ];

              dontUseCmakeConfigure = true;

              pypaBuildFlags = [
                "-Ccmake.define.PYQUOKKA_BUILD_TESTING_MODULE=${if withTestingModule then "ON" else "OFF"}"
              ];

              doCheck = false;

              pythonImportsCheck = [ "pyquokka" ];

              # AMReX state belongs to one backend per interpreter.
              postInstall = ''
                for dim in 1 2; do
                  PYTHONPATH="$out/${python.sitePackages}:$PYTHONPATH" \
                    ${python.interpreter} - "$dim" <<'PY'
                import importlib
                import sys
                import pyquokka as q

                dim = int(sys.argv[1])
                assert q.available_dimensions() == (1, 2)
                assert q.build_identity(dim)["dimension"] == dim
                if ${if withTestingModule then "True" else "False"}:
                    assert importlib.import_module(f"pyquokka._testing_{dim}d").spacedim == dim
                PY
                done
              '';
            };

          pyEnv = python.withPackages (_: [
            final.pyquokka
            final.pyquokkaPackages.mpi4py
          ]);

          oci-image = final.dockerTools.buildLayeredImage {
            name = "pyquokka";
            tag = "latest";
            contents = [
              final.pyquokkaPackages.pyEnv
              final.pyquokkaPackages.mpi
              final.pyquokkaPackages.amrex
              final.bashInteractive
              final.coreutils
              final.cacert
            ];
            config = {
              Env = [
                "PATH=/bin"
                "SSL_CERT_FILE=${final.cacert}/etc/ssl/certs/ca-bundle.crt"
              ];
              Cmd = [ "/bin/pyquokka" "--help" ];
            };
          };
        in
        {
          pyquokka = mkPyQuokka {};
          pyquokkaPackages = {
            inherit python mpi mpi4py amrex pyEnv;
            pyquokka = final.pyquokka;
            pyquokka-testing = mkPyQuokka { withTestingModule = true; };
          }
          // lib.optionalAttrs final.stdenv.hostPlatform.isLinux {
            inherit oci-image;
          };
        };

      # Build a composable nixpkgs overlay that patches PyQuokka (and optionally
      # AMReX or extra C++ source plugins) on top of `overlays.default`.
      # List arguments accept either a plain list or a `pkgs: [ ... ]` function
      # so downstream overlays stay system-independent.
      mkPatchOverlay =
        {
          patches ? [ ],
          amrexPatches ? [ ],
          extraPluginDirs ? [ ],
          extraBuildInputs ? [ ],
          versionSuffix ? "",
        }:
        final: prev:
        let
          resolveList = x: if builtins.isFunction x then x final else x;
          pyquokkaPatches = resolveList patches;
          amrexPatchList = resolveList amrexPatches;
          pluginDirs = resolveList extraPluginDirs;
          buildInputsExtra = resolveList extraBuildInputs;

          mergeExtraPluginDirs = oldFlags: newDirs:
            if newDirs == [ ] then
              oldFlags
            else
              let
                prefix = "-Ccmake.define.PYQUOKKA_EXTRA_PLUGIN_DIRS=";
                existing = lib.filter (lib.hasPrefix prefix) oldFlags;
                otherFlags = lib.filter (f: !(lib.hasPrefix prefix f)) oldFlags;
                prevDirs = lib.concatMap (f:
                  let
                    val = lib.removePrefix prefix f;
                  in
                  lib.optional (val != "") val
                ) existing;
                allDirs = prevDirs ++ (map (d: "${d}") newDirs);
              in
              otherFlags ++ [ "${prefix}${lib.concatStringsSep ";" allDirs}" ];

          patchPyQuokka = pkg:
            pkg.overridePythonAttrs (old:
              lib.optionalAttrs (versionSuffix != "") {
                version = "${old.version}${versionSuffix}";
              }
              // lib.optionalAttrs (pyquokkaPatches != [ ]) {
                patches = (old.patches or [ ]) ++ pyquokkaPatches;
              }
              // lib.optionalAttrs (pluginDirs != [ ]) {
                pypaBuildFlags = mergeExtraPluginDirs (old.pypaBuildFlags or [ ]) pluginDirs;
              }
              // lib.optionalAttrs (buildInputsExtra != [ ]) {
                buildInputs = (old.buildInputs or [ ]) ++ buildInputsExtra;
              }
            );

          patchAmrex = pkg:
            if amrexPatchList == [ ] then
              pkg
            else
              pkg.overrideAttrs (old: {
                patches = (old.patches or [ ]) ++ amrexPatchList;
              });
        in
        assert lib.assertMsg (prev ? pyquokka && prev ? pyquokkaPackages)
          "pyquokka.lib.mkPatchOverlay requires pyquokka.overlays.default earlier in the overlays list";
        {
          pyquokka = patchPyQuokka prev.pyquokka;
          pyquokkaPackages = prev.pyquokkaPackages // {
            amrex = patchAmrex prev.pyquokkaPackages.amrex;
            pyquokka = final.pyquokka;
            pyquokka-testing = patchPyQuokka prev.pyquokkaPackages.pyquokka-testing;
          };
        };

      perSystem = forAllSystems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ pyquokkaOverlay ];
          };
          inherit (pkgs) pyquokka;
          inherit (pkgs.pyquokkaPackages)
            python
            mpi
            mpi4py
            amrex
            pyquokka-testing
            ;

          docs = pkgs.stdenv.mkDerivation {
            pname = "pyquokka-docs";
            version = "0.1.0";
            src = docsSrc;
            nativeBuildInputs = [ pkgs.mdbook ];
            buildPhase = ''
              mdbook build --dest-dir "$out"
            '';
            dontInstall = true;
          };

          devPythonEnv = python.withPackages (ps: [
            ps.numpy
            mpi4py
            ps.nanobind
            ps.scikit-build-core
            ps.pip
            ps.pytest
            ps.pytest-cov
            ps.hypothesis
          ]);

          mkCppCheck = spacedim:
            pkgs.stdenv.mkDerivation {
              pname = "pyquokka-cpp-check-${toString spacedim}d";
              version = "0.1.0";
              src = cppCheckSrc;

              nativeBuildInputs = [
                pkgs.cmake
                pkgs.ninja
                pkgs.pkg-config
                pkgs.mpiCheckPhaseHook
                mpi
                devPythonEnv
              ];

              buildInputs = [
                amrex
                mpi
                pkgs.openssl
              ];

              __darwinAllowLocalNetworking = true;

              cmakeFlags = [
                "-GNinja"
                "-DCMAKE_BUILD_TYPE=Release"
                "-DPYQUOKKA_SPACEDIM=${toString spacedim}"
                "-DPYQUOKKA_BUILD_TESTING_MODULE=ON"
              ];

              buildPhase = ''
                runHook preBuild
                cmake --build . -j"$NIX_BUILD_CORES" --target pyquokka_cpp_tests
                runHook postBuild
              '';

              doCheck = true;
              checkPhase = ''
                runHook preCheck
                export HOME="$TMPDIR"
                ctest --output-on-failure
                runHook postCheck
              '';

              installPhase = ''
                touch "$out"
              '';
            };

          mkPythonCheck = spacedim:
            let
              testPythonEnv = python.withPackages (ps: [
                pyquokka-testing
                ps.numpy
                mpi4py
                ps.nanobind
                ps.scikit-build-core
                ps.pytest
                ps.pytest-cov
                ps.hypothesis
              ]);
            in
            pkgs.stdenv.mkDerivation {
              pname = "pyquokka-python-check-${toString spacedim}d";
              version = "0.1.0";
              src = pyquokkaSrc;

              nativeBuildInputs = [
                pkgs.cmake
                pkgs.ninja
                pkgs.pkg-config
                pkgs.mpiCheckPhaseHook
                mpi
                testPythonEnv
              ];

              buildInputs = [
                amrex
                mpi
                pkgs.openssl
              ];

              __darwinAllowLocalNetworking = true;

              dontConfigure = true;
              dontBuild = true;
              doCheck = true;

              checkPhase = ''
                runHook preCheck
                export HOME="$TMPDIR"
                export CMAKE_PREFIX_PATH="${amrex}:${mpi}:${pkgs.openssl}"
                python -c "import pyquokka as c; assert c.available_dimensions() == (1, 2); assert c.build_identity(${toString spacedim})['dimension'] == ${toString spacedim}, c.build_identity()"
                ${if spacedim == 1 then ''
                  python -m pytest -q --dimension 1
                  mpiexec -n 2 python tests/mpi_smoke.py
                  python tests/mpi_cli_smoke.py
                '' else ''
                  python -m pytest -q --dimension 2 tests/test_components.py
                  python -m pytest -q --dimension 2 tests/test_hydro.py tests/test_hydro_properties.py tests/test_runtime_properties.py \
                    tests/test_material_properties.py \
                    tests/test_mixture_hydro.py tests/test_mixture_properties.py \
                    tests/test_boundaries.py tests/test_boundary_ledger.py \
                    tests/test_gravity.py tests/test_lockstep.py
                ''}
                runHook postCheck
              '';

              installPhase = ''
                touch "$out"
              '';
            };
        in
        {
          packages = {
            inherit mpi amrex pyquokka docs;
            default = pyquokka;
          }
          // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            inherit (pkgs.pyquokkaPackages) oci-image;
          };

          devShells.default = pkgs.mkShell {
            packages = [
              pkgs.git
              pkgs.cmake
              pkgs.ninja
              pkgs.pkg-config
              pkgs.clang-tools
              pkgs.ccache
              pkgs.sccache
              pkgs.openssl
              mpi
              amrex
              devPythonEnv
              pkgs.mdbook
            ];

            CMAKE_PREFIX_PATH = lib.makeSearchPath "" [
              amrex
              mpi
              pkgs.openssl
            ];

            shellHook = ''
              # Only PyQuokka is installed locally. A new Nix Python environment
              # gets its own writable prefix, without touching a user's .venv.
              export VIRTUAL_ENV="$PWD/build/venv-${builtins.baseNameOf devPythonEnv}"
              if [ ! -x "$VIRTUAL_ENV/bin/python" ]; then
                ${devPythonEnv}/bin/python -m venv --system-site-packages --without-pip "$VIRTUAL_ENV"
              fi
              export PATH="$VIRTUAL_ENV/bin:$PATH"

              echo "PyQuokka dev shell (AMReX ${amrex.version}, MPICH ${mpi.version}, Python ${python.version})"
              echo "  Build: make (1D + 2D), make 1d or make 2d"
              echo "  Test:  python -m pytest -q"
              echo "  Docs:  mdbook serve --open"
            '';
          };

          checks = {
            inherit pyquokka docs;
            cpp-1d = mkCppCheck 1;
            cpp-2d = mkCppCheck 2;
            python-1d = mkPythonCheck 1;
            python-2d = mkPythonCheck 2;
          }
          // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            # Verify ELF DT_RUNPATH (not legacy DT_RPATH) and dynamic libmpi linkage
            # so HPC clusters can swap in Cray MPICH via LD_LIBRARY_PATH at runtime.
            hpc-mpi-abi = pkgs.runCommand "pyquokka-hpc-mpi-abi-check" {
              nativeBuildInputs = [ pkgs.binutils ];
            } ''
              check_elf() {
                local file="$1"
                echo "Checking ELF dynamic section: $file"
                local dyn
                dyn="$(readelf -d "$file")"
                if echo "$dyn" | grep -q "(RPATH)"; then
                  echo "ERROR: legacy DT_RPATH found in $file; blocks HPC LD_LIBRARY_PATH MPI swap" >&2
                  exit 1
                fi
                echo "$dyn" | grep -q "(RUNPATH)" || {
                  echo "ERROR: expected DT_RUNPATH in $file" >&2
                  exit 1
                }
                echo "$dyn" | grep -q "libmpi\.so" || {
                  echo "ERROR: expected dynamic libmpi.so dependency in $file" >&2
                  exit 1
                }
              }
              check_elf "${amrex}/lib/libamrex_1d.so"
              check_elf "${amrex}/lib/libamrex_2d.so"
              check_elf "${pyquokka}/${python.sitePackages}/pyquokka/"_native_1d*.so
              check_elf "${pyquokka}/${python.sitePackages}/pyquokka/"_native_2d*.so
              touch "$out"
            '';
          };
        });
    in
    {
      overlays.default = pyquokkaOverlay;
      lib = {
        inherit mkPatchOverlay;
      };
      packages = forAllSystems (system: perSystem.${system}.packages);
      devShells = forAllSystems (system: perSystem.${system}.devShells);
      checks = forAllSystems (system: perSystem.${system}.checks);
    };
}
