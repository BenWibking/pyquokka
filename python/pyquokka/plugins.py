from __future__ import annotations

import importlib.metadata
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .contracts import ComponentContract, ComponentKind
from .errors import CompatibilityError, PluginError

_MANIFEST_BEGIN = b"PYQUOKKA_MANIFEST_V1_BEGIN\n"
_MANIFEST_END = b"\nPYQUOKKA_MANIFEST_V1_END"


@dataclass(frozen=True)
class PluginDistribution:
    distribution_name: str
    library: Path


def sdk_prefix() -> Path:
    from . import _native

    return Path(_native.__file__).resolve().parent / "_sdk"


def sdk_identity() -> dict[str, Any]:
    from . import _native

    return json.loads(_native.runtime_identity_json())


def runtime_library_path() -> Path:
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    path = sdk_prefix() / "lib" / f"libpyquokka_runtime{suffix}"
    if not path.is_file():
        raise PluginError(f"PyQuokka runtime library is missing: {path}")
    return path


def read_embedded_manifest(path: str | Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    starts = []
    offset = 0
    while (found := raw.find(_MANIFEST_BEGIN, offset)) >= 0:
        starts.append(found)
        offset = found + len(_MANIFEST_BEGIN)
    if len(starts) != 1:
        raise PluginError(
            f"{path} must contain exactly one pre-load PyQuokka manifest; found {len(starts)}"
        )
    start = starts[0] + len(_MANIFEST_BEGIN)
    end = raw.find(_MANIFEST_END, start)
    if end < 0:
        raise PluginError(f"{path} has a truncated PyQuokka manifest")
    try:
        manifest = json.loads(raw[start:end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PluginError(f"{path} contains an invalid PyQuokka manifest: {exc}") from exc
    if manifest.get("manifest_schema") != 1:
        raise PluginError(f"unsupported plugin manifest schema in {path}")
    return manifest


@dataclass
class NativeComponent:
    contract: ComponentContract
    api_pointer: int
    plugin_id: str
    dso_sha256: str
    _plugin_handle: Any = None
    _native_contract: ComponentContract | None = None

    def dt_constraint(self, dx: float, velocity: float, cfl: float) -> float:
        if self.contract.kind is not ComponentKind.OPERATOR:
            raise PluginError("dt_constraint is only available on operators")
        from . import _native

        return float(
            _native.operator_dt_constraint(
                self.api_pointer, dx, velocity, cfl
            )
        )

    def advance(
        self,
        old_with_ghosts: np.ndarray,
        dx: float,
        dt: float,
        velocity: float,
        ghost_cells: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        old = np.ascontiguousarray(old_with_ghosts, dtype=np.float64)
        cells = old.size - 2 * ghost_cells
        if cells <= 0:
            raise ValueError("old state does not contain a positive valid region")
        from . import _native

        status, new, flux = _native.advance_1d(
            self.api_pointer,
            old,
            ghost_cells,
            dx,
            dt,
            velocity,
        )
        if status != 0:
            raise PluginError(f"native advance failed with status {status}")
        return new, flux

    def advance_multifab(
        self,
        old_state: Any,
        next_state: Any,
        face_flux: Any,
        dx: float,
        dt: float,
        velocity: float,
    ) -> None:
        if self.contract.kind is not ComponentKind.OPERATOR:
            raise PluginError("advance_multifab is only available on operators")
        from . import _native

        _native.advance_multifab_1d(
            self.api_pointer,
            old_state,
            next_state,
            face_flux,
            dx,
            dt,
            velocity,
        )

    def expand_integrator(
        self, max_level: int, refinement_ratio: int, subcycling: bool
    ) -> list[dict[str, Any]]:
        if self.contract.kind is not ComponentKind.INTEGRATOR:
            raise PluginError("expand_integrator is only available on integrators")
        from . import _native

        try:
            return list(
                _native.expand_integrator_v2(
                    self.api_pointer, max_level, refinement_ratio, subcycling
                )
            )
        except RuntimeError as exc:
            raise PluginError(str(exc)) from None

    def composite_mass(
        self, values: np.ndarray, included: np.ndarray, cell_volume: float
    ) -> float:
        if self.contract.kind is not ComponentKind.DIAGNOSTIC:
            raise PluginError("composite_mass is only available on diagnostics")
        data = np.ascontiguousarray(values, dtype=np.float64)
        mask = np.ascontiguousarray(included, dtype=np.int32)
        if data.shape != mask.shape:
            raise ValueError("diagnostic data and inclusion mask must have the same shape")
        from . import _native

        return float(
            _native.composite_mass_1d(self.api_pointer, data, mask, cell_volume)
        )

    def composite_mass_multifab(self, state: Any, cell_volume: float) -> float:
        if self.contract.kind is not ComponentKind.DIAGNOSTIC:
            raise PluginError(
                "composite_mass_multifab is only available on diagnostics"
            )
        from . import _native

        return float(
            _native.composite_mass_multifab_1d(
                self.api_pointer, state, cell_volume
            )
        )

    def composite_mass_two_levels(
        self,
        coarse_state: Any,
        fine_state: Any,
        coarse_geometry: Any,
        refinement_ratio: int,
        coarse_cell_volume: float,
    ) -> float:
        if self.contract.kind is not ComponentKind.DIAGNOSTIC:
            raise PluginError(
                "composite_mass_two_levels is only available on diagnostics"
            )
        from . import _native

        return float(
            _native.composite_mass_two_levels_1d(
                self.api_pointer,
                coarse_state,
                fine_state,
                coarse_geometry,
                refinement_ratio,
                coarse_cell_volume,
            )
        )


@dataclass
class LoadedPlugin:
    distribution: PluginDistribution
    manifest: dict[str, Any]
    dso_sha256: str
    components: dict[str, NativeComponent]
    _library_handle: Any


def discover_plugin_distributions() -> list[PluginDistribution]:
    entry_points = importlib.metadata.entry_points(group="pyquokka.plugins")
    found: list[PluginDistribution] = []
    for entry_point in sorted(entry_points, key=lambda item: (item.name, item.value)):
        descriptor_factory: Callable[[], PluginDistribution] = entry_point.load()
        descriptor = descriptor_factory()
        if not isinstance(descriptor, PluginDistribution):
            raise PluginError(f"entry point {entry_point.name} returned an invalid descriptor")
        found.append(
            PluginDistribution(
                distribution_name=descriptor.distribution_name,
                library=Path(descriptor.library).resolve(),
            )
        )
    return found


def load_plugin(distribution: PluginDistribution) -> LoadedPlugin:
    if not distribution.library.is_file():
        raise PluginError(
            f"plugin distribution {distribution.distribution_name} has no DSO at "
            f"{distribution.library}"
        )
    mpi_size = max(
        int(os.environ.get(name, "1"))
        for name in ("PMI_SIZE", "PMIX_SIZE", "OMPI_COMM_WORLD_SIZE")
    )
    if mpi_size > 1:
        # This initializes MPI before the native loader performs rank agreement.
        from mpi4py import MPI  # noqa: F401

    from . import _native

    try:
        loaded = _native.load_plugin_v2(
            distribution.distribution_name, os.fspath(distribution.library)
        )
    except RuntimeError as exc:
        if "rejected before loading" in str(exc) or "MPI ranks" in str(exc):
            raise CompatibilityError(str(exc)) from None
        raise PluginError(str(exc)) from None
    manifest = json.loads(loaded.manifest_json)
    registered: dict[str, NativeComponent] = {}
    for record in loaded.component_records:
        component_id = str(record["component_id"])
        contract = ComponentContract.from_dict(component_id, record["contract"])
        registered[component_id] = NativeComponent(
            contract=contract,
            api_pointer=int(record["api_pointer"]),
            plugin_id=str(manifest["plugin_id"]),
            dso_sha256=str(loaded.dso_sha256),
            _plugin_handle=loaded,
            _native_contract=contract,
        )
    return LoadedPlugin(
        distribution, manifest, str(loaded.dso_sha256), registered, loaded
    )


class PluginManager:
    def __init__(self) -> None:
        self._loaded: list[LoadedPlugin] | None = None

    def load_all(self) -> list[LoadedPlugin]:
        if self._loaded is None:
            distributions = discover_plugin_distributions()
            self._loaded = [load_plugin(item) for item in distributions]
        return list(self._loaded)

    def components(self) -> dict[str, NativeComponent]:
        by_id: dict[str, NativeComponent] = {}
        for plugin in self.load_all():
            for component_id, component in plugin.components.items():
                if component_id in by_id:
                    raise PluginError(
                        f"component {component_id} is provided by multiple distributions"
                    )
                by_id[component_id] = component
        return by_id

    def resolve(self, component_id: str) -> NativeComponent:
        components = self.components()
        if component_id not in components:
            installed = ", ".join(sorted(components)) or "none"
            raise PluginError(
                f"component {component_id!r} is not installed; available components: {installed}"
            )
        return components[component_id]

    def software_records(self) -> list[dict[str, Any]]:
        return [
            {
                "plugin_id": plugin.manifest["plugin_id"],
                "plugin_version": plugin.manifest["plugin_version"],
                "distribution": plugin.distribution.distribution_name,
                "dso_sha256": plugin.dso_sha256,
                "sdk_build_id": plugin.manifest["sdk_build_id"],
            }
            for plugin in sorted(
                self.load_all(), key=lambda item: str(item.manifest["plugin_id"])
            )
        ]
