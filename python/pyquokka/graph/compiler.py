from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..canonical import canonical_value
from ..errors import ContractError, GraphValidationError
from ..plugins import NativeComponent, PluginManager
from ..semantics import SemanticId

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
    plugin_manager: PluginManager

    @property
    def plan_hash(self) -> str:
        return self.execution_plan.sha256


class GraphCompiler:
    """Deterministic semantic-to-execution compiler for the prototype graph."""

    def __init__(self, plugin_manager: PluginManager | None = None) -> None:
        self.plugins = plugin_manager or PluginManager()

    def compile(self, simulation: "Simulation") -> CompiledSimulation:
        instances = self._instantiate_components(simulation)
        callbacks = self._callback_bindings(simulation, instances)
        from .. import _native

        try:
            native = _native.compile_graph(
                self._native_compile_input(simulation, instances, callbacks)
            )
        except _native.NativeContractError as exc:
            raise ContractError(str(exc)) from None
        except _native.NativeGraphValidationError as exc:
            raise GraphValidationError(str(exc)) from None
        return CompiledSimulation(
            semantic_graph=native.semantic_graph,
            resolved_plan=native.resolved_plan,
            execution_plan=native.execution_plan,
            components={item.instance_id: item for item in instances},
            initial_conditions=callbacks,
            refinement_policy=simulation._refinement_policy,
            refinement_field=(
                str(
                    self._field_ref_semantic(
                        simulation._refinement_field,
                        {item.instance_id: item for item in instances},
                    )
                )
                if simulation._refinement_field is not None
                else None
            ),
            steering_handlers=tuple(simulation._steering_handlers),
            plugin_manager=self.plugins,
        )

    def _callback_bindings(
        self,
        simulation: "Simulation",
        instances: list[ResolvedComponentInstance],
    ) -> dict[str, Any]:
        by_instance = {item.instance_id: item for item in instances}
        callbacks: dict[str, Any] = {}
        for field_ref, callback in simulation._initial_conditions:
            semantic_id = self._field_ref_semantic(field_ref, by_instance)
            key = str(semantic_id)
            if key in callbacks:
                raise ContractError(f"multiple initial conditions registered for {key}")
            callbacks[key] = callback
        return callbacks

    @staticmethod
    def _contract_record(instance: ResolvedComponentInstance) -> dict[str, Any]:
        contract = instance.contract
        return {
            "component_id": contract.component_id,
            "kind": contract.kind.value,
            "semantics": [
                {
                    "id": str(item.id),
                    "scalar_type": item.scalar_type,
                    "shape": list(item.shape),
                    "dimensions": item.dimensions,
                    "centering": item.centering.value,
                    "sampling": item.sampling,
                    "persistence": item.persistence.value,
                    "conservation_role": item.conservation_role,
                }
                for item in contract.semantics
            ],
            "fields": [
                {
                    "semantic_id": str(item.semantic_id),
                    "centering": item.centering.value,
                    "components": item.components,
                    "scalar_type": item.scalar_type,
                    "persistence": item.persistence.value,
                    "checkpoint_policy": item.checkpoint_policy,
                    "transfer_policy": item.transfer_policy,
                }
                for item in contract.fields
            ],
            "owns": [str(item) for item in contract.owns],
            "provides": list(contract.provides),
            "requires": list(contract.requires),
            "create_authority": list(contract.create_authority),
            "contribute_authority": list(contract.contribute_authority),
            "tasks": [
                {
                    "id": item.id,
                    "reads": list(item.reads),
                    "creates": list(item.creates),
                    "contributes": list(item.contributes),
                    "footprint_lower": item.footprint[0],
                    "footprint_upper": item.footprint[1],
                    "scope": item.scope,
                    "requires_synchronized_hierarchy": (
                        item.requires_synchronized_hierarchy
                    ),
                }
                for item in contract.tasks
            ],
            "parameters": {
                name: {
                    "kind": policy.kind,
                    "default": canonical_value(policy.default),
                    "mutable_at": policy.mutable_at,
                }
                for name, policy in contract.parameters.items()
            },
            "exposed_fields": {
                name: str(semantic_id)
                for name, semantic_id in contract.exposed_fields.items()
            },
        }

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
                return str(self._field_ref_semantic(value, by_instance))
            return canonical_value(value)

        component_inputs = []
        for instance, spec in zip(instances, simulation._component_specs):
            component_input = {
                "instance_id": instance.instance_id,
                "component_id": instance.contract.component_id,
                "role": instance.role,
                "api_pointer": instance.native.api_pointer,
                "supplied_parameters": {
                    name: parameter_value(value)
                    for name, value in spec.parameters.items()
                },
            }
            if (
                instance.native._plugin_handle is not None
                and instance.native._native_contract == instance.native.contract
            ):
                component_input["native_plugin"] = instance.native._plugin_handle
            else:
                # Test adapters and deliberately modified contracts use the same
                # native compiler through an explicit copied-contract input.
                component_input["contract"] = self._contract_record(instance)
            component_inputs.append(component_input)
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
            },
            "components": component_inputs,
            "initial_conditions": {
                semantic_id: f"{callback.__module__}.{callback.__qualname__}"
                for semantic_id, callback in callbacks.items()
            },
            "refinement_policy": (
                f"{simulation._refinement_policy.__module__}."
                f"{simulation._refinement_policy.__qualname__}"
                if simulation._refinement_policy is not None
                else None
            ),
            "refinement_field": (
                str(self._field_ref_semantic(simulation._refinement_field, by_instance))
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
            "plugin_artifacts": self.plugins.software_records(),
        }

    def _instantiate_components(
        self, simulation: "Simulation"
    ) -> list[ResolvedComponentInstance]:
        result: list[ResolvedComponentInstance] = []
        for spec in simulation._component_specs:
            native = self.plugins.resolve(spec.component_id)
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

    def _field_ref_semantic(
        self,
        field_ref: "FieldRef",
        by_instance: dict[str, ResolvedComponentInstance],
    ) -> SemanticId:
        try:
            instance = by_instance[field_ref.owner_instance_id]
            return instance.contract.exposed_fields[field_ref.name]
        except KeyError as exc:
            raise ContractError(
                f"{field_ref.owner_instance_id} exposes no field named {field_ref.name!r}"
            ) from exc
