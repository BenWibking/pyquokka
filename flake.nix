{
  description = "PyQuokka typed physics-graph compiler and native AMReX runtime";

  nixConfig = {
    extra-substituters = [ "https://pyquokka.cachix.org" ];
    extra-trusted-public-keys = [
      "pyquokka.cachix.org-1:ll9b9JtBhOSIJXjIV24ok1W02HlYjvFW1h4po/da4ew="
    ];
  };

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

      pyquokkaSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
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

      perSystem = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          python = pkgs.python312;
          pyPkgs = python.pkgs;

          # Work around a nixpkgs Darwin bug where mpich's postFixup only
          # matches `libmpi.dylib*` (missing versioned `libmpi.*.dylib` and
          # other dylibs), causing output cycles and breaking ad-hoc Mach-O
          # code signatures when run after signing. Running in preFixup strips
          # stray configure-line references before Darwin code signing.
          # Keep `pkgs.mpich` untouched on Linux so it pulls from cache.nixos.org.
          mpi =
            if pkgs.stdenv.hostPlatform.isDarwin then
              pkgs.mpich.overrideAttrs (old: {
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
              pkgs.mpich;

          mpi4py = (pyPkgs.mpi4py.override { inherit mpi; }).overridePythonAttrs (_: {
            # Work around nixpkgs pythonMetadataCheckPhase failing with mpich 5.0.2
            dontCheckPythonMetadata = true;
          });

          amrex = pkgs.stdenv.mkDerivation {
            pname = "amrex";
            version = "26.08";
            src = amrex-src;

            nativeBuildInputs = [
              pkgs.cmake
              pkgs.ninja
              pkgs.pkg-config
            ];

            propagatedBuildInputs = [ mpi ];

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

          mkPyQuokka = { spacedim ? null, withTestingModule ? false }:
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
                pkgs.cmake
                pkgs.ninja
                pkgs.pkg-config
                mpi
              ];

              buildInputs = [
                amrex
                mpi
                pkgs.openssl
              ];

              dependencies = [
                pyPkgs.numpy
              ];

              dontUseCmakeConfigure = true;

              pypaBuildFlags = [
                "-Ccmake.define.PYQUOKKA_BUILD_TESTING_MODULE=${if withTestingModule then "ON" else "OFF"}"
              ] ++ lib.optional (spacedim != null)
                "-Ccmake.define.PYQUOKKA_SPACEDIM=${toString spacedim}";

              doCheck = false;

              pythonImportsCheck = [ "pyquokka" ];

              # AMReX state belongs to one backend per interpreter.
              postInstall = ''
                for dim in ${if spacedim == null then "1 2" else toString spacedim}; do
                  PYTHONPATH="$out/${python.sitePackages}:$PYTHONPATH" \
                    ${python.interpreter} - "$dim" <<'PY'
                import importlib
                import sys
                import pyquokka as q

                dim = int(sys.argv[1])
                assert q.build_identity(dim)["dimension"] == dim
                if ${if withTestingModule then "True" else "False"}:
                    assert importlib.import_module(f"pyquokka._testing_{dim}d").spacedim == dim
                PY
                done
              '';
            };

          pyquokka = mkPyQuokka {};
          pyquokka-testing = mkPyQuokka { withTestingModule = true; };
          pyquokka-1d = mkPyQuokka { spacedim = 1; };
          pyquokka-2d = mkPyQuokka { spacedim = 2; };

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

          mkOciImage = { spacedim, pkg }:
            let
              pyEnv = python.withPackages (_: [ pkg mpi4py ]);
            in
            pkgs.dockerTools.buildLayeredImage {
              name = "pyquokka-${toString spacedim}d";
              tag = "latest";
              contents = [
                pyEnv
                mpi
                amrex
                pkgs.bashInteractive
                pkgs.coreutils
                pkgs.cacert
              ];
              config = {
                Env = [
                  "PATH=/bin"
                  "PYQUOKKA_SPACEDIM=${toString spacedim}"
                  "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
                ];
                Cmd = [ "/bin/pyquokka" "--help" ];
              };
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
              src = pyquokkaSrc;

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
                export PYQUOKKA_SPACEDIM=${toString spacedim}
                python -c "import pyquokka as c; assert c.available_dimensions() == (1, 2); assert c.build_identity()['dimension'] == ${toString spacedim}, c.build_identity()"
                ${if spacedim == 1 then ''
                  python -m pytest -q
                  mpiexec -n 2 python tests/mpi_smoke.py
                  python tests/mpi_cli_smoke.py
                '' else ''
                  python -m pytest -q tests/test_components.py
                  python -m pytest -q tests/test_hydro.py tests/test_hydro_properties.py tests/test_runtime_properties.py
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
            inherit mpi amrex pyquokka pyquokka-1d pyquokka-2d docs;
            default = pyquokka;
          }
          // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            oci-image-1d = mkOciImage { spacedim = 1; pkg = pyquokka-1d; };
            oci-image-2d = mkOciImage { spacedim = 2; pkg = pyquokka-2d; };
          };

          devShells.default = pkgs.mkShell {
            packages = [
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
            '';
          };

          checks = {
            inherit pyquokka pyquokka-1d pyquokka-2d docs;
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
      packages = forAllSystems (system: perSystem.${system}.packages);
      devShells = forAllSystems (system: perSystem.${system}.devShells);
      checks = forAllSystems (system: perSystem.${system}.checks);
    };
}
