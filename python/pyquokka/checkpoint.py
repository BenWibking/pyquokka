from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .canonical import canonical_json, sha256_file, sha256_json
from .errors import CheckpointMismatchError
from .plugins import PluginManager, runtime_library_path, sdk_identity

if TYPE_CHECKING:
    from .graph.compiler import CompiledSimulation
    from .runtime import AMRState
    from .simulation import Simulation


def simulation_script_sha256(
    simulation: "Simulation", compiled: "CompiledSimulation"
) -> str:
    if simulation._script_path is not None and simulation._script_path.is_file():
        return sha256_file(simulation._script_path)
    return sha256_json(
        {
            "source": "interactive",
            "semantic_graph": compiled.semantic_graph.canonical(),
        }
    )


def software_manifest(
    simulation: "Simulation", compiled: "CompiledSimulation"
) -> dict[str, Any]:
    identity = sdk_identity()
    try:
        pyamrex_version = importlib.metadata.version("pyamrex")
    except importlib.metadata.PackageNotFoundError:
        import amrex.space1d as amr

        pyamrex_version = amr.__version__
    return {
        "sdk_build_id": identity["sdk_build_id"],
        "sdk_header_sha256": identity["header_sha256"],
        "runtime_dso_sha256": sha256_file(runtime_library_path()),
        "pyquokka_python_distribution": importlib.metadata.version("pyquokka-sdk"),
        "pyamrex_version": pyamrex_version,
        "amrex_version": identity["amrex_version"],
        "dimension": simulation.dimension,
        "precision": identity["real_precision"],
        "backend": identity["backend"],
        "simulation_script_sha256": simulation_script_sha256(simulation, compiled),
        "simulation_plan_sha256": compiled.plan_hash,
        "plugins": compiled.plugin_manager.software_records(),
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_checkpoint(
    path: str | Path,
    *,
    simulation: "Simulation",
    compiled: "CompiledSimulation",
    state: "AMRState",
    coarse_step: int,
    time: float,
    initial_mass: float,
    diagnostics: list[dict[str, Any]],
    steering_log: list[dict[str, Any]],
) -> Path:
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=False)
    level_zero = destination / "Level_0"
    level_zero.mkdir()
    np.save(level_zero / "CellState_old.npy", state.coarse, allow_pickle=False)
    _write_json(
        level_zero / "metadata.json",
        {"cells": state.coarse.size, "ghost_cells": 1, "time_slot": "old"},
    )
    if state.fine is not None:
        level_one = destination / "Level_1"
        level_one.mkdir()
        np.save(level_one / "CellState_old.npy", state.fine, allow_pickle=False)
        _write_json(
            level_one / "metadata.json",
            {
                "cells": state.fine.size,
                "coarse_bounds": list(state.fine_coarse_bounds),
                "ghost_cells": 1,
                "time_slot": "old",
            },
        )
    _write_json(
        destination / "Header.json",
        {
            "schema": 1,
            "checkpoint_safe_point": "AFTER_COARSE_STEP",
            "coarse_step": coarse_step,
            "time": time,
            "initial_mass": initial_mass,
            "mesh_epoch": 0,
            "hierarchy_synchronized": True,
            "flux_debt": 0,
        },
    )
    _write_json(destination / "SoftwareManifest.json", software_manifest(simulation, compiled))
    _write_json(destination / "SimulationPlan.json", compiled.resolved_plan.canonical())
    _write_json(destination / "Diagnostics.json", diagnostics)
    with (destination / "SteeringLog.jsonl").open("w", encoding="utf-8") as stream:
        for event in steering_log:
            stream.write(canonical_json(event) + "\n")
    return destination


def _compare(expected: Any, actual: Any, path: str, mismatches: list[str]) -> None:
    if expected != actual:
        mismatches.append(f"{path}: checkpoint={actual!r}, current={expected!r}")


def verify_checkpoint(
    path: str | Path,
    *,
    simulation: "Simulation" | None = None,
    compiled: "CompiledSimulation" | None = None,
    plugin_manager: PluginManager | None = None,
) -> dict[str, Any]:
    checkpoint = Path(path)
    manifest_path = checkpoint / "SoftwareManifest.json"
    if not manifest_path.is_file():
        raise CheckpointMismatchError(f"checkpoint has no {manifest_path.name}")
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
    identity = sdk_identity()
    plugins = plugin_manager or (compiled.plugin_manager if compiled else PluginManager())
    current_plugins = plugins.software_records()
    mismatches: list[str] = []
    _compare(identity["sdk_build_id"], recorded.get("sdk_build_id"), "sdk_build_id", mismatches)
    _compare(
        identity["header_sha256"],
        recorded.get("sdk_header_sha256"),
        "sdk_header_sha256",
        mismatches,
    )
    _compare(
        sha256_file(runtime_library_path()),
        recorded.get("runtime_dso_sha256"),
        "runtime_dso_sha256",
        mismatches,
    )
    _compare(current_plugins, recorded.get("plugins"), "plugins", mismatches)
    if simulation is not None and compiled is not None:
        _compare(
            compiled.plan_hash,
            recorded.get("simulation_plan_sha256"),
            "simulation_plan_sha256",
            mismatches,
        )
        _compare(
            simulation_script_sha256(simulation, compiled),
            recorded.get("simulation_script_sha256"),
            "simulation_script_sha256",
            mismatches,
        )
    if mismatches:
        raise CheckpointMismatchError(
            "checkpoint identity mismatch; field data were not read:\n  - "
            + "\n  - ".join(mismatches)
        )
    return recorded


def load_checkpoint(
    path: str | Path,
    *,
    simulation: "Simulation",
    compiled: "CompiledSimulation",
) -> dict[str, Any]:
    checkpoint = Path(path)
    verify_checkpoint(checkpoint, simulation=simulation, compiled=compiled)
    header = json.loads((checkpoint / "Header.json").read_text(encoding="utf-8"))
    coarse = np.load(checkpoint / "Level_0" / "CellState_old.npy", allow_pickle=False)
    fine_path = checkpoint / "Level_1" / "CellState_old.npy"
    fine = np.load(fine_path, allow_pickle=False) if fine_path.is_file() else None
    fine_bounds: tuple[int, int] | None = None
    if fine is not None:
        metadata = json.loads(
            (checkpoint / "Level_1" / "metadata.json").read_text(encoding="utf-8")
        )
        fine_bounds = tuple(int(item) for item in metadata["coarse_bounds"])
    steering_log = [
        json.loads(line)
        for line in (checkpoint / "SteeringLog.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    diagnostics_path = checkpoint / "Diagnostics.json"
    diagnostics = (
        json.loads(diagnostics_path.read_text(encoding="utf-8"))
        if diagnostics_path.is_file()
        else []
    )
    return {
        "header": header,
        "coarse": coarse,
        "fine": fine,
        "fine_bounds": fine_bounds,
        "steering_log": steering_log,
        "diagnostics": diagnostics,
    }
