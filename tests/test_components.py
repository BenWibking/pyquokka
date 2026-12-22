from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from pyquokka.components import ComponentCatalog, build_identity


def test_base_components_are_compiled_into_the_installed_build() -> None:
    expected = {
        "org.pyquokka.advection:upwind",
        "org.pyquokka.gravity:constant",
        "org.pyquokka.gravity:constant_material_mixture",
        "org.pyquokka.hydro:euler_hllc",
        "org.pyquokka.hydro.material:stiffened_gas",
        "org.pyquokka.hydro.material:stiffened_gas_hllc",
        "org.pyquokka.hydro.material:stiffened_gas_llf",
        "org.pyquokka.hydro.material_mixture:stiffened_gas",
        "org.pyquokka.hydro.material_mixture:stiffened_gas_hllc",
        "org.pyquokka.hydro.material_mixture:stiffened_gas_llf",
        "org.pyquokka.integrator:subcycled_forward_euler",
        "org.pyquokka.integrator:ssprk2",
        "org.pyquokka.diagnostic:conserved_mass",
    }

    catalog = ComponentCatalog()
    assert set(catalog.components()) == expected
    assert {
        component_id
        for record in catalog.provenance_records()
        for component_id in record["components"]
    } == expected
    assert all(record["version"] == "0.1.0" for record in catalog.provenance_records())


def test_component_contracts_are_readonly_native_views() -> None:
    catalog = ComponentCatalog()
    contract = catalog.resolve("org.pyquokka.advection:upwind").contract
    assert type(contract).__module__ == catalog.backend.__name__
    assert contract.component_id == "org.pyquokka.advection:upwind"
    assert contract.kind == "operator"
    assert isinstance(contract.fields, tuple)
    assert isinstance(contract.tasks, tuple)
    assert isinstance(contract.semantic_types, tuple)
    assert contract.parameters["cfl"].mutable is True
    assert contract.parameters["cfl"].mutable_at == "AFTER_COARSE_STEP"
    with pytest.raises(AttributeError):
        contract.kind = "diagnostic"  # type: ignore[misc]

    hydro_contract = catalog.resolve("org.pyquokka.hydro:euler_hllc").contract
    semantics_by_id = {s.id: s for s in hydro_contract.semantic_types}
    density = semantics_by_id["org.pyquokka.hydro.mass_density.cell_average@1"]
    assert density.value_type == "float64"
    assert density.scalar_type == "float64"
    assert density.dimensions == "M*L^-3"
    assert density.dimension_exponents == {
        "mass": 1,
        "length": -3,
        "time": 0,
        "temperature": 0,
        "current": 0,
    }
    assert density.layout == "cell"
    assert density.centering == "cell"
    assert density.sampling == "cell_average"
    assert density.evolution == "conserved"
    assert density.conservation_role == "conserved"
    assert density.measure == "proper"
    assert density.frame == "none"

    energy = semantics_by_id[
        "org.pyquokka.hydro.total_energy_density.cell_average@1"
    ]
    assert energy.dimensions == "M*L^-1*T^-2"
    assert hydro_contract.fields[0].amr_policy == "conservative_cell_average"
    assert hydro_contract.fields[0].evolution == "conserved"


def test_build_identity_versions_the_source_interface_and_plugin_sources() -> None:
    identity = build_identity()
    assert identity["source_interface_version"] == 1
    assert identity["amrex_version"]
    assert list(identity) == sorted(identity)
    assert len(identity["build_id"]) == 64
    assert len(identity["plugin_source_sha256"]) == 64


def _configure_with_plugin(build: Path, plugin: Path) -> tuple[dict, dict]:
    subprocess.run(
        [
            "cmake",
            "-S",
            str(Path(__file__).resolve().parents[1]),
            "-B",
            str(build),
            "-G",
            "Ninja",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            f"-DPYQUOKKA_EXTRA_PLUGIN_DIRS={plugin}",
        ],
        check=True,
    )

    def identity(dim: str) -> dict:
        return json.loads(
            (build / dim / "build_identity.json").read_text(encoding="utf-8")
        )

    return identity("1d"), identity("2d")


def test_build_identity_is_independent_of_external_plugin_directory_path(
    tmp_path: Path,
) -> None:
    identities = []
    for name in ("aaa-plugin", "zzz-plugin"):
        plugin = tmp_path / name
        plugin.mkdir()
        (plugin / "dummy.cpp").write_text(
            "int dummy_plugin_symbol = 1;\n", encoding="utf-8"
        )
        (plugin / "pyquokka-plugin.cmake").write_text(
            "pyquokka_add_source_plugin("
            "SOURCE_INTERFACE 1 SOURCES ${CMAKE_CURRENT_LIST_DIR}/dummy.cpp)\n",
            encoding="utf-8",
        )
        identities.append(_configure_with_plugin(tmp_path / f"build-{name}", plugin))
    assert identities[0] == identities[1]
    one, two = identities[0]
    assert one["build_id"] != two["build_id"]
    assert one["plugin_source_sha256"] == two["plugin_source_sha256"]


def test_incompatible_source_interface_is_rejected_at_configure_time(
    tmp_path: Path,
) -> None:
    plugin = tmp_path / "incompatible-plugin"
    plugin.mkdir()
    (plugin / "pyquokka-plugin.cmake").write_text(
        "pyquokka_add_source_plugin("
        "SOURCE_INTERFACE 999 SOURCES ${CMAKE_CURRENT_LIST_FILE})\n",
        encoding="utf-8",
    )
    repository = Path(__file__).resolve().parents[1]
    configured = subprocess.run(
        [
            "cmake",
            "-S",
            str(repository),
            "-B",
            str(tmp_path / "build"),
            f"-DPYQUOKKA_EXTRA_PLUGIN_DIRS={plugin}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert configured.returncode != 0
    assert "source plugin requires interface 999" in (
        configured.stdout + configured.stderr
    )


def test_dimension_filter_applies_to_sources_and_provenance(tmp_path: Path) -> None:
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "only_2d.cpp").write_text("static_assert(AMREX_SPACEDIM == 2);\n")
    (plugin / "pyquokka-plugin.cmake").write_text(
        """pyquokka_add_source_plugin(SOURCE_INTERFACE 1 DIMENSIONS 2
          SOURCES ${CMAKE_CURRENT_LIST_DIR}/only_2d.cpp
          INCLUDE_DIRECTORIES ${CMAKE_CURRENT_LIST_DIR}/custom_include
          PROVENANCE_FILES ${CMAKE_CURRENT_LIST_DIR}/version.txt)
        """
    )
    build = tmp_path / "build"

    version = plugin / "version.txt"
    version.write_text("v1")
    one, two = _configure_with_plugin(build, plugin)
    commands = json.loads((build / "compile_commands.json").read_text())
    sources = [entry for entry in commands if entry["file"].endswith("only_2d.cpp")]
    assert len(sources) == 1
    assert "AMREX_SPACEDIM=2" in sources[0]["command"]
    assert "custom_include" in sources[0]["command"]
    assert all(
        "custom_include" not in entry["command"]
        for entry in commands
        if "AMREX_SPACEDIM=1" in entry["command"]
    )
    version.write_text("v2")
    updated_one, updated_two = _configure_with_plugin(build, plugin)
    assert one == updated_one
    assert two["plugin_source_sha256"] != updated_two["plugin_source_sha256"]
    assert two["build_id"] != updated_two["build_id"]
