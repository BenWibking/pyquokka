from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from .graph.compiler import CompiledSimulation, GraphCompiler
from .steering import SafePoint, SteeringRegistration


class Boundary(str, Enum):
    """What lies beyond one side of a non-periodic axis."""

    OUTFLOW = "outflow"
    REFLECTING = "reflecting"


@dataclass(frozen=True)
class Domain:
    cells: int | tuple[int, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    periodic: tuple[bool, ...]
    # (lower, upper) for each axis, or None for a periodic axis.
    boundaries: tuple[tuple[Boundary, Boundary] | None, ...] | None = None

    def cells_tuple(self, dimension: int) -> tuple[int, ...]:
        values = (self.cells,) if isinstance(self.cells, int) else tuple(self.cells)
        if len(values) != dimension:
            raise ValueError("domain cell counts do not match the simulation dimension")
        return tuple(int(value) for value in values)

    def validate(self, dimension: int) -> None:
        cells = self.cells_tuple(dimension)
        if any(value <= 0 for value in cells):
            raise ValueError("domain cell counts must be positive")
        for name, values in (
            ("lower", self.lower),
            ("upper", self.upper),
            ("periodic", self.periodic),
        ):
            if len(values) != dimension:
                raise ValueError(f"domain {name} does not match dimension {dimension}")
        if any(high <= low for low, high in zip(self.lower, self.upper)):
            raise ValueError("domain upper bounds must exceed lower bounds")
        self.boundary_names(dimension)

    def boundary_names(self, dimension: int) -> list[tuple[str, str]]:
        """Kinds for the compiler; empty when every axis is periodic."""
        pairs = (None,) * dimension if self.boundaries is None else self.boundaries
        if not isinstance(pairs, (tuple, list)) or len(pairs) != dimension:
            raise ValueError(f"domain boundaries does not match dimension {dimension}")
        names = []
        for axis, (periodic, pair) in enumerate(zip(self.periodic, pairs)):
            if periodic:
                if pair is not None:
                    raise ValueError(f"axis {axis} is periodic, so its boundaries must be None")
                names.append(("periodic", "periodic"))
                continue
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(
                    f"axis {axis} is not periodic, so it needs a (lower, upper) "
                    "pair of qk.Boundary values"
                )
            names.append((Boundary(pair[0]).value, Boundary(pair[1]).value))
        return [] if all(self.periodic) else names


@dataclass(frozen=True)
class AMR:
    max_level: int
    refinement_ratio: int
    subcycling: bool
    max_grid_size: int
    regrid_interval: int | None = None

    def validate(self) -> None:
        if self.max_level not in range(21):
            raise ValueError("PyQuokka supports max_level from 0 through 20")
        if self.refinement_ratio != 2 and self.max_level:
            raise ValueError("the prototype fine level requires refinement ratio 2")
        if self.regrid_interval is not None and self.regrid_interval <= 0:
            raise ValueError("regrid_interval must be positive when enabled")


@dataclass(frozen=True)
class FieldRef:
    owner_instance_id: str
    name: str


@dataclass
class _ComponentSpec:
    component_id: str
    instance_id: str
    role: str
    parameters: dict[str, Any]


class ComponentHandle:
    def __init__(self, spec: _ComponentSpec) -> None:
        self._spec = spec

    @property
    def instance_id(self) -> str:
        return self._spec.instance_id

    @property
    def component_id(self) -> str:
        return self._spec.component_id

    def __getattr__(self, name: str) -> FieldRef:
        if name.startswith("_"):
            raise AttributeError(name)
        return FieldRef(self.instance_id, name)

    def __repr__(self) -> str:
        return f"ComponentHandle({self.instance_id})"


class Simulation:
    def __init__(
        self,
        *,
        dimension: int,
        domain: Domain,
        amr: AMR,
        output_directory: str | Path = ".",
        plot_interval: int | None = None,
    ) -> None:
        if dimension not in (1, 2):
            raise ValueError("PyQuokka currently supports 1D and 2D builds")
        domain.validate(dimension)
        amr.validate()
        self.dimension = dimension
        self.domain = domain
        self.amr = amr
        self.output_directory = Path(output_directory)
        if plot_interval is not None and plot_interval <= 0:
            raise ValueError("plot_interval must be positive when enabled")
        self.plot_interval = plot_interval
        self._component_specs: list[_ComponentSpec] = []
        self._initial_conditions: list[tuple[FieldRef, Callable[..., Any]]] = []
        self._refinement_policy: Callable[..., Any] | None = None
        self._refinement_field: FieldRef | None = None
        self._steering_handlers: list[SteeringRegistration] = []
        self._compiled: CompiledSimulation | None = None
        self._script_path: Path | None = None
        self._case_label: str | None = None
        self._requested_run: dict[str, Any] | None = None

    def _add_component(
        self, component_id: str, role: str, parameters: dict[str, Any]
    ) -> ComponentHandle:
        ordinal = sum(
            item.component_id == component_id for item in self._component_specs
        )
        spec = _ComponentSpec(
            component_id=component_id,
            instance_id=f"{component_id}#{ordinal}",
            role=role,
            parameters=dict(parameters),
        )
        self._component_specs.append(spec)
        self._compiled = None
        return ComponentHandle(spec)

    def add(self, component_id: str, **parameters: Any) -> ComponentHandle:
        return self._add_component(component_id, "operator", parameters)

    def set_integrator(self, component_id: str, **parameters: Any) -> ComponentHandle:
        if any(item.role == "integrator" for item in self._component_specs):
            raise ValueError("the simulation already has an integrator")
        return self._add_component(component_id, "integrator", parameters)

    def add_diagnostic(self, component_id: str, **parameters: Any) -> ComponentHandle:
        return self._add_component(component_id, "diagnostic", parameters)

    def initial_condition(
        self, field: FieldRef
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        if not isinstance(field, FieldRef):
            raise TypeError("initial_condition expects a semantic field reference")

        def register(callback: Callable[..., Any]) -> Callable[..., Any]:
            self._initial_conditions.append((field, callback))
            self._compiled = None
            return callback

        return register

    def refinement_policy(
        self,
        callback: Callable[..., Any] | None = None,
        *,
        field: FieldRef | None = None,
    ):
        if field is not None and not isinstance(field, FieldRef):
            raise TypeError("refinement_policy field must be a semantic field reference")

        def register(candidate: Callable[..., Any]) -> Callable[..., Any]:
            if self._refinement_policy is not None:
                raise ValueError("the simulation already has a refinement policy")
            self._refinement_policy = candidate
            self._refinement_field = field
            self._compiled = None
            return candidate

        if callback is not None:
            return register(callback)
        return register

    def on_safe_point(
        self, safe_point: SafePoint
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        if safe_point is not SafePoint.AFTER_COARSE_STEP:
            raise ValueError("the MVP permits callbacks only at AFTER_COARSE_STEP")

        def register(callback: Callable[..., Any]) -> Callable[..., Any]:
            self._steering_handlers.append(SteeringRegistration(safe_point, callback))
            self._compiled = None
            return callback

        return register

    def compile(self, *, force: bool = False) -> CompiledSimulation:
        if self._compiled is None or force:
            self._compiled = GraphCompiler().compile(self)
        return self._compiled

    def run(
        self,
        *,
        stop_time: float,
        restart: str | Path | None = None,
        log_level: str = "normal",
        log_interval: int | None = None,
        profile: bool = False,
    ):
        if log_level not in ("quiet", "normal", "verbose"):
            raise ValueError("log_level must be 'quiet', 'normal', or 'verbose'")
        if log_interval is not None and log_interval <= 0:
            raise ValueError("log_interval must be positive when enabled")
        if os.environ.get("PYQUOKKA_LOADING_CASE") == "1":
            self._requested_run = {
                "stop_time": stop_time,
                "restart": restart,
                "log_level": log_level,
                "log_interval": log_interval,
                "profile": profile,
            }
            return None
        if self._script_path is None:
            main = sys.modules.get("__main__")
            candidate = getattr(main, "__file__", None)
            if candidate:
                self._script_path = Path(candidate).resolve()
        from .runtime import ExecutionRuntime

        return ExecutionRuntime(self, self.compile()).run(
            stop_time=stop_time,
            restart=restart,
            log_level=log_level,
            log_interval=log_interval,
            profile=profile,
        )
