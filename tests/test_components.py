from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from pyquokka.components import ComponentCatalog, build_identity


def test_base_components_are_compiled_into_the_installed_build() -> None:
    expected = {
        "org.pyquokka.advection:upwind",
        "org.pyquokka.hydro:euler_hllc",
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
    contract = ComponentCatalog().resolve("org.pyquokka.advection:upwind").contract
    assert type(contract).__module__ == "pyquokka._native"
    assert contract.component_id == "org.pyquokka.advection:upwind"
    assert contract.kind == "operator"
    assert isinstance(contract.fields, tuple)
    assert isinstance(contract.tasks, tuple)
    assert isinstance(contract.semantic_types, tuple)
    assert contract.parameters["cfl"].mutable is True
    assert contract.parameters["cfl"].mutable_at == "AFTER_COARSE_STEP"
    with pytest.raises(AttributeError):
        contract.kind = "diagnostic"  # type: ignore[misc]


def test_build_identity_versions_the_source_interface_and_plugin_sources() -> None:
    identity = build_identity()
    assert identity["source_interface_version"] == 1
    assert identity["amrex_version"]
    assert list(identity) == sorted(identity)
    assert len(identity["build_id"]) == 64
    assert len(identity["plugin_source_sha256"]) == 64


def test_build_identity_is_independent_of_external_plugin_directory_path(
    tmp_path: Path,
) -> None:
    repository = Path(__file__).resolve().parents[1]
    identities = []
    for name in ("aaa-plugin", "zzz-plugin"):
        plugin = tmp_path / name
        plugin.mkdir()
        (plugin / "dummy.cpp").write_text("int dummy_plugin_symbol = 1;\n", encoding="utf-8")
        (plugin / "pyquokka-plugin.cmake").write_text(
            "pyquokka_add_source_plugin("
            "SOURCE_INTERFACE 1 SOURCES ${CMAKE_CURRENT_LIST_DIR}/dummy.cpp)\n",
            encoding="utf-8",
        )
        build_dir = tmp_path / f"build-{name}"
        configured = subprocess.run(
            [
                "cmake",
                "-S",
                str(repository),
                "-B",
                str(build_dir),
                "-G",
                "Ninja",
                f"-DPYQUOKKA_EXTRA_PLUGIN_DIRS={plugin}",
            ],
            capture_output=True,
            text=True,
        )
        assert configured.returncode == 0, configured.stdout + configured.stderr
        identities.append(
            json.loads((build_dir / "build_identity.json").read_text(encoding="utf-8"))
        )
    assert identities[0]["plugin_source_sha256"] == identities[1]["plugin_source_sha256"]
    assert identities[0]["build_id"] == identities[1]["build_id"]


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
    )
    assert configured.returncode != 0
    assert "source plugin requires interface 999" in (
        configured.stdout + configured.stderr
    )
