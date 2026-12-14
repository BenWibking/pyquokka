"""Exercise both installed backends without loading two AMReX runtimes together."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pyquokka as qk
import pytest
from pyquokka.errors import CheckpointMismatchError


def cli(*args: str, cwd: Path) -> dict:
    completed = subprocess.run(
        [sys.executable, "-m", "pyquokka.cli", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return json.loads(completed.stdout)


@pytest.mark.parametrize("dimension", [1, 2])
def test_case_selects_one_backend_and_checkpoint_reopens_it(
    tmp_path: Path, dimension: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if dimension not in qk.available_dimensions():
        pytest.skip(f"{dimension}D backend not installed")
    # Neither explicit case selection nor standalone verification should be
    # influenced by any PYQUOKKA_SPACEDIM environment variable.
    monkeypatch.setenv("PYQUOKKA_SPACEDIM", str(3 - dimension))
    monkeypatch.setenv("PYQUOKKA_TEST_DIMENSION", str(dimension))
    case = Path(__file__).with_name("backend_case.py")
    assert cli("run", "--json", str(case), cwd=tmp_path)["coarse_steps"] == 1
    checkpoint = tmp_path / "chk00001"
    verified = cli("checkpoint", "verify", str(checkpoint), cwd=tmp_path)
    manifest = verified["manifest"]
    assert manifest["dimension"] == dimension
    spec = find_spec(f"pyquokka._native_{dimension}d")
    assert spec is not None and spec.origin is not None
    with open(spec.origin, "rb") as extension:
        assert (
            manifest["native_extension_sha256"]
            == hashlib.file_digest(extension, "sha256").hexdigest()
        )
    component = cli(
        "components",
        "inspect",
        "org.pyquokka.advection:upwind",
        "--dimension",
        str(dimension),
        cwd=tmp_path,
    )
    assert component["build"]["build_id"] == manifest["build_id"]
    assert (
        cli("checkpoint", "verify", str(checkpoint), "--case", str(case), cwd=tmp_path)
        == verified
    )


@pytest.mark.parametrize("bad_dimension", [True, "1", 3, None])
def test_checkpoint_rejects_invalid_backend_before_field_io(tmp_path, bad_dimension):
    (tmp_path / "SoftwareManifest.json").write_text(
        json.dumps({"dimension": bad_dimension}), encoding="utf-8"
    )
    with pytest.raises(CheckpointMismatchError, match="field data were not read"):
        qk.verify_checkpoint(tmp_path)


def test_runtime_ignores_pyquokka_spacedim_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = qk.available_dimensions()
    if not installed:
        pytest.skip("no PyQuokka backend installed")
    monkeypatch.setenv("PYQUOKKA_SPACEDIM", "invalid")
    component = cli(
        "components", "inspect", "org.pyquokka.advection:upwind", cwd=tmp_path
    )
    assert component["build"]["dimension"] == installed[0]
