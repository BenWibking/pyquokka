from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import enum
import math
import numbers
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from ..components import ComponentCatalog, NativeComponent
from ..errors import ContractError, GraphValidationError

if TYPE_CHECKING:
    from ..simulation import FieldRef, Simulation


@dataclass
class ResolvedComponentInstance:
    instance_id: str
    native: NativeComponent
    parameters: dict[str, Any]
    role: str

    @property
    def contract(self):
        return self.native.contract


@dataclass
class CompiledSimulation:
    semantic_graph: Any
    resolved_plan: Any
    execution_plan: Any
    components: dict[str, ResolvedComponentInstance]
    initial_conditions: dict[str, Any]
    refinement_policy: Any
    refinement_field: str | None
    steering_handlers: tuple[Any, ...]
    component_catalog: ComponentCatalog

    @property
    def backend(self) -> ModuleType:
        return self.component_catalog.backend

    @property
    def plan_hash(self) -> str:
        return self.execution_plan.sha256


class GraphCompiler:
    """Deterministic semantic-to-execution compiler for the prototype graph."""

    def compile(self, simulation: "Simulation") -> CompiledSimulation:
        catalog = ComponentCatalog(simulation.dimension)
        instances = self._instantiate_components(simulation, catalog)
        callbacks = self._callback_bindings(simulation, instances)
        backend = catalog.backend

        try:
            native = backend.compile_graph(
                self._native_compile_input(simulation, instances, callbacks)
            )
        except backend.NativeContractError as exc:
            raise ContractError(str(exc)) from None
        except backend.NativeGraphValidationError as exc:
            raise GraphValidationError(str(exc)) from None
        by_instance = {item.instance_id: item for item in instances}
        for param in native.execution_plan.parameters:
            if param.kind == "family_real":
                by_instance[param.instance_id].parameters[param.name] = {
                    str(key): float(val) for key, val in param.value
                }
        return CompiledSimulation(
            semantic_graph=native.semantic_graph,
            resolved_plan=native.resolved_plan,
            execution_plan=native.execution_plan,
            components=by_instance,
            initial_conditions=callbacks,
            refinement_policy=simulation._refinement_policy,
            refinement_field=(
                str(
                    self._field_ref_semantic_type(
                        simulation._refinement_field,
                        by_instance,
                    )
                )
                if simulation._refinement_field is not None
                else None
            ),
            steering_handlers=tuple(simulation._steering_handlers),
            component_catalog=catalog,
        )

    def _callback_bindings(
        self,
        simulation: "Simulation",
        instances: list[ResolvedComponentInstance],
    ) -> dict[str, Any]:
        by_instance = {item.instance_id: item for item in instances}
        callbacks: dict[str, Any] = {}
        for field_ref, callback in simulation._initial_conditions:
            semantic_type_id = self._field_ref_semantic_type(field_ref, by_instance)
            key = str(semantic_type_id)
            if key in callbacks:
                raise ContractError(f"multiple initial conditions registered for {key}")
            callbacks[key] = callback
        return callbacks

    def _native_compile_input(
        self,
        simulation: "Simulation",
        instances: list[ResolvedComponentInstance],
        callbacks: dict[str, Any],
    ) -> dict[str, Any]:
        from ..simulation import FieldRef

        by_instance = {item.instance_id: item for item in instances}

        def parameter_value(value: Any) -> Any:
            if isinstance(value, FieldRef):
                return self._field_ref_semantic_type(value, by_instance)
            if isinstance(value, enum.Enum):
                return parameter_value(value.value)
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, Mapping):
                return {
                    str(key): parameter_value(item)
                    for key, item in value.items()
                }
            if isinstance(value, (tuple, list)):
                return [parameter_value(item) for item in value]
            return value

        def family_mapping_value(
            instance_id: str, param_name: str, value: Any
        ) -> list[list[Any]]:
            if not isinstance(value, Mapping):
                raise ContractError(
                    f"{instance_id}.{param_name} must be a non-empty ordered "
                    "mapping from member name to finite real value"
                )
            if len(value) == 0:
                raise ContractError(
                    f"{instance_id}.{param_name} must be a non-empty ordered "
                    "mapping from member name to finite real value"
                )
            entries: list[list[Any]] = []
            for key, item in value.items():
                if not isinstance(key, str) or not key:
                    raise ContractError(
                        f"{instance_id}.{param_name} member names must be "
                        f"non-empty strings, got {key!r}"
                    )
                if isinstance(item, bool) or not isinstance(item, numbers.Real):
                    raise ContractError(
                        f"{instance_id}.{param_name}[{key!r}] must be numeric"
                    )
                try:
                    numeric = float(item)
                except OverflowError as exc:
                    raise ContractError(
                        f"{instance_id}.{param_name}[{key!r}] overflows float"
                    ) from exc
                if not math.isfinite(numeric):
                    raise ContractError(
                        f"{instance_id}.{param_name}[{key!r}] must be finite"
                    )
                entries.append([key, numeric])
            return entries

        component_inputs = []
        for instance, spec in zip(instances, simulation._component_specs):
            supplied: dict[str, Any] = {}
            for name, value in spec.parameters.items():
                policy = instance.contract.parameters.get(name)
                if policy is not None and policy.kind == "family_real":
                    supplied[name] = family_mapping_value(
                        instance.instance_id, name, value
                    )
                else:
                    supplied[name] = parameter_value(value)
            component_inputs.append({
                "instance_id": instance.instance_id,
                "component_id": instance.contract.component_id,
                "role": instance.role,
                "supplied_parameters": supplied,
            })
        return {
            "dimension": simulation.dimension,
            "mesh": {
                "lower": list(simulation.domain.lower),
                "upper": list(simulation.domain.upper),
                "base_cells": list(
                    simulation.domain.cells_tuple(simulation.dimension)
                ),
                "max_grid_size": simulation.amr.max_grid_size,
                "max_level": simulation.amr.max_level,
                "refinement_ratio": simulation.amr.refinement_ratio,
                "regrid_interval": (
                    simulation.amr.regrid_interval
                    if simulation.amr.regrid_interval is not None
                    else -1
                ),
                "subcycling": simulation.amr.subcycling,
                "periodic": [int(value) for value in simulation.domain.periodic],
                "boundaries": simulation.domain.boundary_names(simulation.dimension),
            },
            "components": component_inputs,
            "initial_conditions": {
                semantic_type_id: f"{callback.__module__}.{callback.__qualname__}"
                for semantic_type_id, callback in callbacks.items()
            },
            "refinement_policy": (
                f"{simulation._refinement_policy.__module__}."
                f"{simulation._refinement_policy.__qualname__}"
                if simulation._refinement_policy is not None
                else None
            ),
            "refinement_field": (
                str(self._field_ref_semantic_type(simulation._refinement_field, by_instance))
                if simulation._refinement_field is not None
                else None
            ),
            "steering_handlers": [
                {
                    "safe_point": registration.safe_point.value,
                    "callback": (
                        f"{registration.callback.__module__}."
                        f"{registration.callback.__qualname__}"
                    ),
                }
                for registration in simulation._steering_handlers
            ],
        }

    def _instantiate_components(
        self, simulation: "Simulation", catalog: ComponentCatalog
    ) -> list[ResolvedComponentInstance]:
        result: list[ResolvedComponentInstance] = []
        for spec in simulation._component_specs:
            native = catalog.resolve(spec.component_id)
            parameters = {
                name: policy.default for name, policy in native.contract.parameters.items()
            }
            parameters.update(spec.parameters)
            result.append(
                ResolvedComponentInstance(
                    instance_id=spec.instance_id,
                    native=native,
                    parameters=parameters,
                    role=spec.role,
                )
            )
        return result

    def _field_ref_semantic_type(
        self,
        field_ref: "FieldRef",
        by_instance: dict[str, ResolvedComponentInstance],
    ) -> str:
        try:
            instance = by_instance[field_ref.owner_instance_id]
            return instance.contract.exposed_fields[field_ref.name]
        except KeyError as exc:
            raise ContractError(
                f"{field_ref.owner_instance_id} exposes no field named {field_ref.name!r}"
            ) from exc
