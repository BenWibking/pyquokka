from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .components import ComponentCatalog, build_identity
from .errors import CheckpointMismatchError, ContractError

if TYPE_CHECKING:
    from .graph.compiler import CompiledSimulation
    from .simulation import Simulation


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def simulation_script_sha256(
    simulation: "Simulation", compiled: "CompiledSimulation"
) -> str:
    if simulation._script_path is not None and simulation._script_path.is_file():
        return _sha256_file(simulation._script_path)
    return _sha256_json(
        {
            "source": "interactive",
            "semantic_graph": compiled.semantic_graph.canonical(),
        }
    )


def software_manifest(
    simulation: "Simulation", compiled: "CompiledSimulation"
) -> dict[str, Any]:
    identity = build_identity(simulation.dimension)
    native_path = Path(compiled.backend.__file__).resolve()
    return {
        "build_id": identity["build_id"],
        "source_interface_version": identity["source_interface_version"],
        "native_extension_sha256": _sha256_file(native_path),
        "pyquokka_python_distribution": importlib.metadata.version("pyquokka"),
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
) -> tuple[dict[str, Any], dict[str, Any]]:
    return software_manifest(simulation, compiled), compiled.execution_plan.canonical()


def verify_checkpoint(
    path: str | Path,
    *,
    simulation: "Simulation" | None = None,
    compiled: "CompiledSimulation" | None = None,
    component_catalog: ComponentCatalog | None = None,
) -> dict[str, Any]:
    checkpoint = Path(path)
    if simulation is not None and compiled is not None:
        manifest, plan = checkpoint_identity(simulation, compiled)
        try:
            record = compiled.backend.inspect_checkpoint(str(checkpoint), manifest, plan)
        except compiled.backend.NativeCheckpointMismatchError as exc:
            raise CheckpointMismatchError(str(exc)) from exc
        return dict(record["software_manifest"])

    # The dimension is only a routing hint. C++ independently validates it and
    # the build ID, extension hash, and plugin records before accepting the file.
    try:
        metadata = (checkpoint / "SoftwareManifest.json").read_text(encoding="utf-8")
        dimension = json.loads(metadata)["dimension"]
        if type(dimension) is not int or dimension not in (1, 2):
            raise ValueError("invalid checkpoint dimension")
        identity = build_identity(dimension)
    except (OSError, ValueError, KeyError, TypeError, ContractError) as exc:
        raise CheckpointMismatchError(
            f"Cannot select checkpoint backend: {exc}; field data were not read"
        ) from exc
    components = component_catalog or (
        compiled.component_catalog if compiled else ComponentCatalog(dimension)
    )
    backend = components.backend
    try:
        manifest = backend.verify_checkpoint_identity(
            str(checkpoint),
            identity["build_id"],
            _sha256_file(Path(backend.__file__).resolve()),
            components.provenance_records(),
        )
    except backend.NativeCheckpointMismatchError as exc:
        raise CheckpointMismatchError(str(exc)) from exc
    return dict(manifest)


def load_checkpoint(
    path: str | Path,
    *,
    simulation: "Simulation",
    compiled: "CompiledSimulation",
) -> dict[str, Any]:
    checkpoint = Path(path)
    manifest, plan = checkpoint_identity(simulation, compiled)
    try:
        record = compiled.backend.inspect_checkpoint(str(checkpoint), manifest, plan)
    except compiled.backend.NativeCheckpointMismatchError as exc:
        raise CheckpointMismatchError(str(exc)) from exc
    levels = record["levels"]
    fine_bounds = levels[1].get("coarse_bounds") if len(levels) > 1 else None
    return {
        "header": record["header"],
        "fine_bounds": tuple(fine_bounds) if fine_bounds is not None else None,
        "steering_log": record["steering_log"],
        "diagnostics": record["diagnostics"],
        "diagnostic_state": record["diagnostic_state"],
        "boundary_outflow": record["boundary_outflow"],
    }
