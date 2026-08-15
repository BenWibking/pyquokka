from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .canonical import sha256_file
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


_DT_FN = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double)
_EXPAND_FN = ctypes.CFUNCTYPE(
    ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
)


class _AdvectionAPI(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("dt_constraint", _DT_FN),
        ("advance", ctypes.c_void_p),
    ]


class _IntegratorAPI(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("expand", _EXPAND_FN),
    ]


class _DiagnosticAPI(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("composite_mass", ctypes.c_void_p),
    ]


class _CComponent(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("component_id", ctypes.c_char_p),
        ("contract_json", ctypes.c_char_p),
        ("component_api", ctypes.c_void_p),
    ]


_REGISTER_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_CComponent)
)


class _CRegistry(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("context", ctypes.c_void_p),
        ("register_component", _REGISTER_CB),
    ]


@dataclass
class NativeComponent:
    contract: ComponentContract
    api_pointer: int
    plugin_id: str
    dso_sha256: str

    def _api(self, api_type: type[ctypes.Structure]) -> Any:
        if not self.api_pointer:
            raise PluginError(f"{self.contract.component_id} registered a null API")
        api = ctypes.cast(self.api_pointer, ctypes.POINTER(api_type)).contents
        if api.api_version != 1 or api.struct_size < ctypes.sizeof(api_type):
            raise PluginError(f"{self.contract.component_id} has an incompatible API table")
        return api

    def dt_constraint(self, dx: float, velocity: float, cfl: float) -> float:
        if self.contract.kind is not ComponentKind.OPERATOR:
            raise PluginError("dt_constraint is only available on operators")
        return float(self._api(_AdvectionAPI).dt_constraint(dx, velocity, cfl))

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
        encoded = self._api(_IntegratorAPI).expand(
            max_level, refinement_ratio, int(subcycling)
        )
        if not encoded:
            raise PluginError("native integrator rejected the requested hierarchy")
        return list(json.loads(encoded.decode("utf-8"))["nodes"])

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
    _library_handle: ctypes.CDLL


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
    manifest = read_embedded_manifest(distribution.library)
    current_identity = sdk_identity()
    if manifest.get("sdk_build_id") != current_identity["sdk_build_id"]:
        raise CompatibilityError(
            f"plugin {manifest.get('plugin_id')} was built for SDK "
            f"{manifest.get('sdk_build_id')}; runtime requires "
            f"{current_identity['sdk_build_id']} (rejected before loading)"
        )
    dso_hash = sha256_file(distribution.library)

    mpi_size = max(
        int(os.environ.get(name, "1"))
        for name in ("PMI_SIZE", "PMIX_SIZE", "OMPI_COMM_WORLD_SIZE")
    )
    if mpi_size > 1:
        from mpi4py import MPI

        local_artifact = (
            str(manifest["plugin_id"]),
            dso_hash,
            str(manifest["sdk_build_id"]),
        )
        artifacts = MPI.COMM_WORLD.allgather(local_artifact)
        if len(set(artifacts)) != 1:
            raise CompatibilityError(
                f"MPI ranks see different bytes or identities for {manifest['plugin_id']}: "
                f"{artifacts} (rejected before loading)"
            )

    ctypes.CDLL(
        os.fspath(runtime_library_path()),
        mode=getattr(ctypes, "RTLD_GLOBAL", 0),
    )
    library = ctypes.CDLL(os.fspath(distribution.library))
    try:
        register = library.pyquokka_register_plugin_v1
    except AttributeError as exc:
        raise PluginError(
            f"{distribution.library} does not export pyquokka_register_plugin_v1"
        ) from exc

    registered: dict[str, NativeComponent] = {}

    @_REGISTER_CB
    def accept(_context: int, component_ptr: Any) -> int:
        try:
            component = component_ptr.contents
            if component.struct_size < ctypes.sizeof(_CComponent):
                return 2
            if component.api_version != 1:
                return 3
            component_id = component.component_id.decode("utf-8")
            if component_id in registered:
                return 4
            contract_raw = json.loads(component.contract_json.decode("utf-8"))
            contract = ComponentContract.from_dict(component_id, contract_raw)
            expected_kind = {
                1: ComponentKind.OPERATOR,
                2: ComponentKind.INTEGRATOR,
                3: ComponentKind.DIAGNOSTIC,
            }.get(component.kind)
            if expected_kind is None or contract.kind is not expected_kind:
                return 5
            registered[component_id] = NativeComponent(
                contract=contract,
                api_pointer=int(component.component_api or 0),
                plugin_id=str(manifest["plugin_id"]),
                dso_sha256=dso_hash,
            )
            return 0
        except Exception:
            return 1

    registry = _CRegistry(
        struct_size=ctypes.sizeof(_CRegistry),
        api_version=1,
        context=None,
        register_component=accept,
    )
    register.argtypes = [ctypes.POINTER(_CRegistry)]
    register.restype = ctypes.c_int
    status = register(ctypes.byref(registry))
    if status != 0:
        raise PluginError(
            f"plugin {manifest['plugin_id']} registration failed with status {status}"
        )
    if not registered:
        raise PluginError(f"plugin {manifest['plugin_id']} registered no components")
    return LoadedPlugin(distribution, manifest, dso_hash, registered, library)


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
