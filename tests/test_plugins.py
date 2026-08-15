from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from pyquokka.errors import CompatibilityError
from pyquokka.plugins import (
    PluginDistribution,
    PluginManager,
    discover_plugin_distributions,
    load_plugin,
    read_embedded_manifest,
    sdk_identity,
    sdk_prefix,
)


def test_three_independent_plugin_distributions_load() -> None:
    distributions = discover_plugin_distributions()
    assert {item.distribution_name for item in distributions} == {
        "pyquokka-advection-upwind",
        "pyquokka-integrator-forward-euler",
        "pyquokka-diagnostic-conserved-mass",
    }
    manager = PluginManager()
    assert all(
        type(plugin._library_handle).__module__ == "pyquokka._native"
        for plugin in manager.load_all()
    )
    assert set(manager.components()) == {
        "org.pyquokka.advection:upwind",
        "org.pyquokka.integrator:subcycled_forward_euler",
        "org.pyquokka.diagnostic:conserved_mass",
    }
    assert all(
        record["sdk_build_id"] == sdk_identity()["sdk_build_id"]
        for record in manager.software_records()
    )


def test_incompatible_manifest_is_rejected_before_loading(tmp_path: Path) -> None:
    original = next(
        item
        for item in discover_plugin_distributions()
        if item.distribution_name == "pyquokka-advection-upwind"
    )
    raw = original.library.read_bytes()
    build_id = sdk_identity()["sdk_build_id"].encode("ascii")
    assert raw.count(build_id) >= 1
    incompatible = tmp_path / original.library.name
    incompatible.write_bytes(raw.replace(build_id, b"0" * len(build_id)))
    manifest = read_embedded_manifest(incompatible)
    assert manifest["sdk_build_id"] != sdk_identity()["sdk_build_id"]
    with pytest.raises(CompatibilityError, match="rejected before loading"):
        load_plugin(PluginDistribution("incompatible-fixture", incompatible))


def test_native_upwind_api_is_conservative() -> None:
    operator = PluginManager().resolve("org.pyquokka.advection:upwind")
    np = pytest.importorskip("numpy")
    old = np.array([4.0, 1.0, 2.0, 3.0, 4.0, 1.0])
    new, flux = operator.advance(old, dx=0.25, dt=0.1, velocity=1.0)
    np.testing.assert_allclose(flux, [4.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(new, [2.2, 1.6, 2.6, 3.6])
    assert new.sum() == pytest.approx(old[1:-1].sum())
    assert flux.shape == (5,)


def test_native_upwind_api_uses_right_state_for_negative_velocity() -> None:
    np = pytest.importorskip("numpy")
    operator = PluginManager().resolve("org.pyquokka.advection:upwind")
    old = np.array([4.0, 1.0, 2.0, 3.0, 4.0, 1.0])
    new, flux = operator.advance(old, dx=0.25, dt=0.1, velocity=-1.0)
    np.testing.assert_allclose(flux, [-1.0, -2.0, -3.0, -4.0, -1.0])
    np.testing.assert_allclose(new, [1.4, 2.4, 3.4, 2.8])
    assert new.sum() == pytest.approx(old[1:-1].sum())


def test_native_composite_mass_uses_amr_inclusion_mask() -> None:
    np = pytest.importorskip("numpy")
    diagnostic = PluginManager().resolve(
        "org.pyquokka.diagnostic:conserved_mass"
    )
    mass = diagnostic.composite_mass(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1, 0, 2, 0], dtype=np.uint8),
        cell_volume=0.25,
    )
    assert mass == pytest.approx(1.0)


def test_installed_cmake_package_rejects_modified_public_header(tmp_path: Path) -> None:
    copied_sdk = tmp_path / "site" / "pyquokka" / "_sdk"
    shutil.copytree(sdk_prefix(), copied_sdk)
    source = tmp_path / "consumer"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.25)
project(PyQuokkaHeaderCheck LANGUAGES C CXX)
if(DEFINED ENV{CONDA_PREFIX})
  list(PREPEND CMAKE_PREFIX_PATH \"$ENV{CONDA_PREFIX}\")
  set(ENV{PKG_CONFIG_PATH} \"$ENV{CONDA_PREFIX}/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}\")
endif()
find_package(PyQuokkaSDK 0.1.0 EXACT CONFIG REQUIRED)
""",
        encoding="utf-8",
    )
    environment = dict(os.environ)
    config = copied_sdk / "lib" / "cmake" / "PyQuokkaSDK"
    valid = subprocess.run(
        ["cmake", "-S", str(source), "-B", str(tmp_path / "valid"), f"-DPyQuokkaSDK_DIR={config}"],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert valid.returncode == 0, valid.stdout + valid.stderr
    header = copied_sdk / "include" / "pyquokka" / "contracts.hpp"
    header.write_text(header.read_text(encoding="utf-8") + "\n// incompatible\n")
    invalid = subprocess.run(
        ["cmake", "-S", str(source), "-B", str(tmp_path / "invalid"), f"-DPyQuokkaSDK_DIR={config}"],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode != 0
    assert "headers do not match the SDK identity" in invalid.stdout + invalid.stderr
