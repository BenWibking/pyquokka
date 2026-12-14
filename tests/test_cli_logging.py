"""Verify human-readable runtime logs, CLI output modes, and run metrics."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest


def _write_case(tmp_path: Path, *, with_steering: bool = False) -> Path:
    steering_block = ""
    if with_steering:
        steering_block = (
            "@sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)\n"
            "def steer(status):\n"
            "    if status.coarse_step == 2:\n"
            "        return [qk.RequestCheckpoint(), qk.RequestStop()]\n"
            "    return []\n"
        )
    case = tmp_path / "logging_case.py"
    case.write_text(
        "from pathlib import Path\n"
        "import pyquokka as qk\n\n"
        "sim = qk.Simulation(\n"
        "    dimension=1,\n"
        "    domain=qk.Domain(cells=32, lower=(0.0,), upper=(1.0,), periodic=(True,)),\n"
        "    amr=qk.AMR(max_level=0, refinement_ratio=2, subcycling=True, max_grid_size=16),\n"
        "    output_directory=Path('out'),\n"
        "    plot_interval=2,\n"
        ")\n"
        "op = sim.add('org.pyquokka.advection:upwind', velocity=(1.0,), cfl=0.5)\n"
        "sim.set_integrator('org.pyquokka.integrator:subcycled_forward_euler')\n"
        "sim.add_diagnostic('org.pyquokka.diagnostic:conserved_mass', field=op.scalar, every=2)\n\n"
        "@sim.initial_condition(op.scalar)\n"
        "def init(ctx):\n"
        "    for block in ctx.blocks():\n"
        "        block.array[...] = 1.0\n\n"
        f"{steering_block}\n"
        "sim.run(stop_time=0.075)\n",
        encoding="utf-8",
    )
    return case


def _run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pyquokka.cli", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_cli_run_default_human_logs(tmp_path: Path) -> None:
    case = _write_case(tmp_path)
    completed = _run_cli("run", str(case), cwd=tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    out = completed.stdout

    assert "PyQuokka 1D (double, CPU, 1 MPI rank)" in out
    assert f"Case:      {case}" in out
    assert "Domain:    32 on [0, 1] (periodic: T)" in out
    assert "AMR:       max_level=0, max_grid_size=16" in out
    assert "Physics:   org.pyquokka.advection:upwind" in out
    assert "Stepper:   org.pyquokka.integrator:subcycled_forward_euler" in out
    assert "Diag:      org.pyquokka.diagnostic:conserved_mass" in out
    assert "Output:    out (plot_interval=2)" in out
    assert "-> wrote out/plt00000 (step=0, t=0.000e+00)" in out
    assert out.index("Output:    out (plot_interval=2)") < out.index("-> wrote out/plt00000")
    assert out.index("-> wrote out/plt00000") < out.index("step     1 |")
    assert "step     1 |" in out
    assert "-> wrote out/plt00002" in out
    assert "Run complete (reached stop_time)" in out
    assert "wall time:" in out
    assert "plan_sha256:" in out


def test_cli_run_json_mode(tmp_path: Path) -> None:
    case = _write_case(tmp_path)
    completed = _run_cli("run", "--json", str(case), cwd=tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["coarse_steps"] == 5
    assert payload["final_time"] == pytest.approx(0.075)
    assert payload["cell_updates"] == 5 * 32
    assert payload["wall_time_seconds"] >= 0.0
    assert payload["stopped_by_steering"] is False
    assert len(payload["plotfiles"]) == 3
    assert [Path(path).name for path in payload["plotfiles"]] == [
        "plt00000",
        "plt00002",
        "plt00004",
    ]
    assert payload["checkpoints"] == []
    assert len(payload["plan_sha256"]) == 64


def test_cli_run_quiet_mode(tmp_path: Path) -> None:
    case = _write_case(tmp_path)
    completed = _run_cli("run", "--quiet", str(case), cwd=tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout == ""


def test_cli_run_verbose_and_log_interval(tmp_path: Path) -> None:
    case = _write_case(tmp_path)
    verbose = _run_cli("run", "--verbose", str(case), cwd=tmp_path)
    assert verbose.returncode == 0, verbose.stdout + verbose.stderr
    step_lines = [
        line for line in verbose.stdout.splitlines() if line.startswith("step ")
    ]
    assert len(step_lines) == 5
    assert "limit=org.pyquokka.advection:upwind@L0" in verbose.stdout
    assert "limit=stop_time" in verbose.stdout
    assert "-> diagnostic org.pyquokka.diagnostic:conserved_mass" in verbose.stdout
    assert "state L0:" in verbose.stdout

    interval = _run_cli("run", "--log-interval", "2", str(case), cwd=tmp_path)
    assert interval.returncode == 0, interval.stdout + interval.stderr
    logged_steps = [
        int(match.group(1))
        for line in interval.stdout.splitlines()
        if (match := re.match(r"^step\s+(\d+)\s+\|", line))
    ]
    assert logged_steps == [1, 2, 4, 5]

    invalid = _run_cli("run", "--log-interval", "0", str(case), cwd=tmp_path)
    assert invalid.returncode != 0


def test_cli_run_steering_checkpoint_and_restart_logs(tmp_path: Path) -> None:
    case = _write_case(tmp_path, with_steering=True)
    first = _run_cli("run", str(case), cwd=tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "-> wrote out/plt00000 (step=0, t=0.000e+00)" in first.stdout
    assert "-> wrote out/plt00002" in first.stdout
    assert "-> steering (step=2," in first.stdout
    assert "checkpoint requested" in first.stdout
    assert "stop requested" in first.stdout
    assert "-> wrote checkpoint out/chk00002" in first.stdout
    assert "Run complete (stopped by steering)" in first.stdout

    restarted = _run_cli(
        "run", str(case), "--restart", str(tmp_path / "out" / "chk00002"), cwd=tmp_path
    )
    assert restarted.returncode == 0, restarted.stdout + restarted.stderr
    assert "Restored checkpoint" in restarted.stdout
    assert "start step=2" in restarted.stdout
    assert "plt00000" not in restarted.stdout
    assert "plt00002" not in restarted.stdout
    assert "-> wrote out/plt00004" in restarted.stdout
    assert "Run complete (reached stop_time)" in restarted.stdout


def test_cli_run_profile_flag(tmp_path: Path) -> None:
    case = _write_case(tmp_path)
    completed = _run_cli("run", "--quiet", "--profile", str(case), cwd=tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Profile summary" in completed.stdout
    assert "advance" in completed.stdout
    assert "select_timestep" in completed.stdout
