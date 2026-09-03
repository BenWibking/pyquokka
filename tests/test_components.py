from __future__ import annotations

from pathlib import Path
import subprocess

from pyquokka.components import ComponentCatalog, build_identity


def test_base_components_are_compiled_into_the_installed_build() -> None:
    expected = {
        "org.pyquokka.advection:upwind",
        "org.pyquokka.hydro:euler_hllc",
        "org.pyquokka.integrator:subcycled_forward_euler",
        "org.pyquokka.diagnostic:conserved_mass",
    }
    if build_identity()["dimension"] == 2:
        expected.add("org.pyquokka.advection:vortex_godunov")

    catalog = ComponentCatalog()
    assert set(catalog.components()) == expected
    assert {
        component_id
        for record in catalog.provenance_records()
        for component_id in record["components"]
    } == expected
    assert all(record["version"] == "0.1.0" for record in catalog.provenance_records())


def test_build_identity_versions_the_source_interface_and_plugin_sources() -> None:
    identity = build_identity()
    assert identity["source_interface_version"] == 1
    assert len(identity["build_id"]) == 64
    assert len(identity["plugin_source_sha256"]) == 64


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
