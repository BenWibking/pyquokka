from __future__ import annotations

import importlib.metadata
import importlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .canonical import canonical_json, sha256_file, sha256_json
from .errors import CheckpointMismatchError
from .components import ComponentCatalog, build_identity

if TYPE_CHECKING:
    from .graph.compiler import CompiledSimulation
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
    identity = build_identity()
    from . import _native

    native_path = Path(_native.__file__).resolve()
    try:
        pyamrex_version = importlib.metadata.version("pyamrex")
    except importlib.metadata.PackageNotFoundError:
        amr = importlib.import_module(f"amrex.space{simulation.dimension}d")

        pyamrex_version = amr.__version__
    return {
        "build_id": identity["build_id"],
        "source_interface_version": identity["source_interface_version"],
        "native_extension_sha256": sha256_file(native_path),
        "pyquokka_python_distribution": importlib.metadata.version("pyquokka"),
        "pyamrex_version": pyamrex_version,
        "amrex_version": identity["amrex_version"],
        "dimension": simulation.dimension,
        "precision": identity["real_precision"],
        "backend": identity["backend"],
        "simulation_script_sha256": simulation_script_sha256(simulation, compiled),
        "simulation_plan_sha256": compiled.plan_hash,
        "compiled_components": compiled.component_catalog.provenance_records(),
    }


def checkpoint_identity(
    simulation: "Simulation",
    compiled: "CompiledSimulation",
) -> tuple[str, str]:
    return (
        canonical_json(software_manifest(simulation, compiled)),
        canonical_json(compiled.execution_plan.canonical()),
    )


def verify_checkpoint(
    path: str | Path,
    *,
    simulation: "Simulation" | None = None,
    compiled: "CompiledSimulation" | None = None,
    component_catalog: ComponentCatalog | None = None,
) -> dict[str, Any]:
    checkpoint = Path(path)
    if simulation is not None and compiled is not None:
        from . import _native

        manifest_json, plan_json = checkpoint_identity(simulation, compiled)
        try:
            _native.inspect_checkpoint(str(checkpoint), manifest_json, plan_json)
        except _native.NativeCheckpointMismatchError as exc:
            raise CheckpointMismatchError(str(exc)) from exc
        return json.loads(
            (checkpoint / "SoftwareManifest.json").read_text(encoding="utf-8")
        )

    manifest_path = checkpoint / "SoftwareManifest.json"
    identity = build_identity()
    components = component_catalog or (
        compiled.component_catalog if compiled else ComponentCatalog()
    )
    from . import _native

    try:
        _native.verify_checkpoint_identity(
            str(checkpoint),
            identity["build_id"],
            sha256_file(Path(_native.__file__).resolve()),
            canonical_json(components.provenance_records()),
        )
    except _native.NativeCheckpointMismatchError as exc:
        raise CheckpointMismatchError(str(exc)) from exc
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_checkpoint(
    path: str | Path,
    *,
    simulation: "Simulation",
    compiled: "CompiledSimulation",
) -> dict[str, Any]:
    checkpoint = Path(path)
    from . import _native

    manifest_json, plan_json = checkpoint_identity(simulation, compiled)
    try:
        record = _native.inspect_checkpoint(str(checkpoint), manifest_json, plan_json)
    except _native.NativeCheckpointMismatchError as exc:
        raise CheckpointMismatchError(str(exc)) from exc
    header = json.loads(record["header_json"])
    fine_bounds: tuple[int, int] | None = None
    fine_metadata = checkpoint / "Level_1" / "metadata.json"
    if fine_metadata.is_file():
        metadata = json.loads(
            fine_metadata.read_text(encoding="utf-8")
        )
        fine_bounds = tuple(int(item) for item in metadata["coarse_bounds"])
    steering_log = [
        json.loads(line)
        for line in record["steering_log_jsonl"].splitlines()
        if line.strip()
    ]
    diagnostics = json.loads(record["diagnostics_json"])
    diagnostic_state = json.loads(record["diagnostic_state_json"])
    return {
        "header": header,
        "fine_bounds": fine_bounds,
        "steering_log": steering_log,
        "diagnostics": diagnostics,
        "diagnostic_state": diagnostic_state,
    }
