from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..canonical import canonical_value
from ..contracts import ComponentKind
from ..errors import ContractError, GraphValidationError
from ..plugins import NativeComponent, PluginManager
from ..semantics import Persistence, SemanticDescriptor, SemanticId
from .execution_ir import ExecutionPlan, StorageBinding
from .resolved_ir import ResolvedNode, ResolvedPlan
from .semantic_ir import SemanticComponent, SemanticGraph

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
    semantic_graph: SemanticGraph
    resolved_plan: ResolvedPlan
    execution_plan: ExecutionPlan
    components: dict[str, ResolvedComponentInstance]
    initial_conditions: dict[str, Any]
    refinement_policy: Any
    steering_handlers: tuple[Any, ...]
    plugin_manager: PluginManager

    @property
    def plan_hash(self) -> str:
        return self.resolved_plan.sha256


class GraphCompiler:
    """Deterministic semantic-to-execution compiler for the prototype graph."""

    def __init__(self, plugin_manager: PluginManager | None = None) -> None:
        self.plugins = plugin_manager or PluginManager()

    def compile(self, simulation: "Simulation") -> CompiledSimulation:
        instances = self._instantiate_components(simulation)
        semantics, fields = self._register_semantics(instances)
        self._resolve_contracts(instances)
        callbacks = self._resolve_initial_conditions(simulation, instances, fields)
        storage = self._plan_storage(instances, fields)
        semantic_graph = self._semantic_graph(simulation, instances, fields, callbacks)
        nodes = self._expand_integrator(simulation, instances)
        self._validate_dependencies(nodes, instances)
        component_records = tuple(
            {
                "instance_id": item.instance_id,
                "component_id": item.contract.component_id,
                "kind": item.contract.kind.value,
                "parameters": canonical_value(item.parameters),
            }
            for item in instances
        )
        field_records = tuple(
            {
                "semantic_id": str(field.semantic_id),
                "centering": field.centering.value,
                "components": field.components,
                "scalar_type": field.scalar_type,
                "persistence": field.persistence.value,
                "checkpoint_policy": field.checkpoint_policy,
                "transfer_policy": field.transfer_policy,
                "storage": next(
                    binding.canonical()
                    for binding in storage
                    if binding.semantic_id == str(field.semantic_id)
                ),
            }
            for field in sorted(fields.values(), key=lambda item: str(item.semantic_id))
        )
        safe_points = tuple(
            node.metadata["safe_point"]
            for node in nodes
            if node.kind == "SteeringSafePoint" and node.metadata is not None
        )
        resolved = ResolvedPlan(
            dimension=simulation.dimension,
            mesh_epoch=0,
            components=component_records,
            fields=field_records,
            nodes=tuple(nodes),
            safe_points=safe_points,
            plugin_artifacts=tuple(self.plugins.software_records()),
        )
        scratch = (
            {
                "id": "AdvectionFaceFlux",
                "centering": "face",
                "components": 1,
                "lifetime": "operator_launch",
                "pool_slots": 1,
            },
        )
        execution = ExecutionPlan(
            mesh_epoch=0,
            resolved=resolved,
            storage=tuple(storage),
            scratch=scratch,
            nodes=tuple(nodes),
        )
        return CompiledSimulation(
            semantic_graph=semantic_graph,
            resolved_plan=resolved,
            execution_plan=execution,
            components={item.instance_id: item for item in instances},
            initial_conditions=callbacks,
            refinement_policy=simulation._refinement_policy,
            steering_handlers=tuple(simulation._steering_handlers),
            plugin_manager=self.plugins,
        )

    def _instantiate_components(
        self, simulation: "Simulation"
    ) -> list[ResolvedComponentInstance]:
        result: list[ResolvedComponentInstance] = []
        for spec in simulation._component_specs:
            native = self.plugins.resolve(spec.component_id)
            if native.contract.kind.value != spec.role:
                raise ContractError(
                    f"{spec.component_id} is a {native.contract.kind.value}, not {spec.role}"
                )
            unknown = sorted(set(spec.parameters) - set(native.contract.parameters))
            if unknown:
                raise ContractError(
                    f"unknown parameters for {spec.component_id}: {', '.join(unknown)}"
                )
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
        integrators = [item for item in result if item.role == "integrator"]
        if len(integrators) != 1:
            raise ContractError(
                f"a simulation requires exactly one integrator; found {len(integrators)}"
            )
        return result

    def _register_semantics(
        self, instances: list[ResolvedComponentInstance]
    ) -> tuple[dict[SemanticId, SemanticDescriptor], dict[SemanticId, Any]]:
        semantics: dict[SemanticId, SemanticDescriptor] = {}
        fields: dict[SemanticId, Any] = {}
        for instance in instances:
            for descriptor in instance.contract.semantics:
                previous = semantics.get(descriptor.id)
                if previous is not None and previous != descriptor:
                    raise ContractError(
                        f"incompatible descriptors registered for {descriptor.id}"
                    )
                semantics[descriptor.id] = descriptor
            for field in instance.contract.fields:
                previous = fields.get(field.semantic_id)
                if previous is not None and previous != field:
                    raise ContractError(
                        f"incompatible field schemas registered for {field.semantic_id}"
                    )
                fields[field.semantic_id] = field
                if field.semantic_id not in semantics:
                    raise ContractError(
                        f"field {field.semantic_id} has no semantic descriptor"
                    )
        return semantics, fields

    def _resolve_contracts(self, instances: list[ResolvedComponentInstance]) -> None:
        owners: dict[SemanticId, list[str]] = {}
        providers: dict[str, list[str]] = {}
        for instance in instances:
            for owned in instance.contract.owns:
                owners.setdefault(owned, []).append(instance.instance_id)
            for capability in instance.contract.provides:
                providers.setdefault(capability, []).append(instance.instance_id)
        for semantic_id, candidates in owners.items():
            if len(candidates) != 1:
                raise ContractError(
                    f"{semantic_id} must have one owner; found {', '.join(candidates)}"
                )
        for instance in instances:
            for requirement in instance.contract.requires:
                candidates = providers.get(requirement, [])
                if len(candidates) != 1:
                    raise ContractError(
                        f"{instance.instance_id} requires {requirement}, but found "
                        f"{len(candidates)} providers"
                    )
            for task in instance.contract.tasks:
                undeclared_create = sorted(
                    set(task.creates) - set(instance.contract.create_authority)
                )
                undeclared_contribute = sorted(
                    set(task.contributes) - set(instance.contract.contribute_authority)
                )
                if undeclared_create or undeclared_contribute:
                    details = undeclared_create + undeclared_contribute
                    raise ContractError(
                        f"task {task.id} exceeds {instance.instance_id} authority: "
                        f"{', '.join(details)}"
                    )
                if instance.contract.kind is ComponentKind.DIAGNOSTIC and (
                    task.creates or task.contributes
                ):
                    raise ContractError(
                        f"diagnostic {instance.instance_id} requests state write access"
                    )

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

    def _resolve_initial_conditions(
        self,
        simulation: "Simulation",
        instances: list[ResolvedComponentInstance],
        fields: dict[SemanticId, Any],
    ) -> dict[str, Any]:
        by_instance = {item.instance_id: item for item in instances}
        callbacks: dict[str, Any] = {}
        for field_ref, callback in simulation._initial_conditions:
            semantic_id = self._field_ref_semantic(field_ref, by_instance)
            key = str(semantic_id)
            if key in callbacks:
                raise ContractError(f"multiple initial conditions registered for {key}")
            callbacks[key] = callback
        persistent = {
            str(field.semantic_id)
            for field in fields.values()
            if field.persistence is Persistence.CHECKPOINTED
        }
        missing = sorted(persistent - set(callbacks))
        if missing:
            raise ContractError(
                "missing Python initial condition for persistent fields: "
                + ", ".join(missing)
            )
        return callbacks

    def _plan_storage(
        self,
        instances: list[ResolvedComponentInstance],
        fields: dict[SemanticId, Any],
    ) -> list[StorageBinding]:
        result: list[StorageBinding] = []
        groups: dict[tuple[str, str, str], int] = {}
        for semantic_id, field in sorted(fields.items(), key=lambda item: str(item[0])):
            footprint = 0
            reason = "no stencil consumers"
            creates_next = False
            for instance in instances:
                for task in instance.contract.tasks:
                    if str(semantic_id) in task.reads:
                        width = max(abs(task.footprint[0]), abs(task.footprint[1]))
                        if width > footprint:
                            footprint = width
                            reason = (
                                f"{task.id} reads offsets "
                                f"[{task.footprint[0]},{task.footprint[1]}]"
                            )
                    creates_next |= f"next:{semantic_id}" in task.creates
            group = (field.centering.value, field.scalar_type, field.persistence.value)
            offset = groups.get(group, 0)
            groups[group] = offset + field.components
            bundle = (
                "cell_state"
                if field.centering.value == "cell"
                and field.persistence is Persistence.CHECKPOINTED
                else f"{field.centering.value}_{field.persistence.value}"
            )
            result.append(
                StorageBinding(
                    semantic_id=str(semantic_id),
                    bundle=bundle,
                    component_offset=offset,
                    components=field.components,
                    time_slots=("old", "new") if creates_next else ("old",),
                    ghost_cells=footprint,
                    reason=reason,
                )
            )
        return result

    def _semantic_graph(
        self,
        simulation: "Simulation",
        instances: list[ResolvedComponentInstance],
        fields: dict[SemanticId, Any],
        callbacks: dict[str, Any],
    ) -> SemanticGraph:
        components = tuple(
            SemanticComponent(
                instance_id=item.instance_id,
                component_id=item.contract.component_id,
                kind=item.contract.kind.value,
                parameters=canonical_value(item.parameters),
                owns=tuple(str(value) for value in item.contract.owns),
                provides=item.contract.provides,
                requires=item.contract.requires,
            )
            for item in instances
        )
        field_records = tuple(
            {
                "semantic_id": str(field.semantic_id),
                "owner": next(
                    item.instance_id
                    for item in instances
                    if field.semantic_id in item.contract.owns
                ),
            }
            for field in sorted(fields.values(), key=lambda value: str(value.semantic_id))
        )
        initial = tuple(
            {
                "semantic_id": semantic_id,
                "callback": f"{callback.__module__}.{callback.__qualname__}",
            }
            for semantic_id, callback in sorted(callbacks.items())
        )
        return SemanticGraph(
            components=components,
            fields=field_records,
            initial_conditions=initial,
            refinement_policy=(
                f"{simulation._refinement_policy.__module__}."
                f"{simulation._refinement_policy.__qualname__}"
                if simulation._refinement_policy is not None
                else None
            ),
            steering_handlers=tuple(
                {
                    "safe_point": registration.safe_point.value,
                    "callback": (
                        f"{registration.callback.__module__}."
                        f"{registration.callback.__qualname__}"
                    ),
                }
                for registration in simulation._steering_handlers
            ),
        )

    def _expand_integrator(
        self,
        simulation: "Simulation",
        instances: list[ResolvedComponentInstance],
    ) -> list[ResolvedNode]:
        integrator = next(item for item in instances if item.role == "integrator")
        template = integrator.native.expand_integrator(
            simulation.amr.max_level,
            simulation.amr.refinement_ratio,
            simulation.amr.subcycling,
        )
        return [
            ResolvedNode(
                index=index,
                kind=str(raw["kind"]),
                level=(int(raw["level"]) if raw.get("level") is not None else None),
                reads=tuple(str(item) for item in raw.get("reads", ())),
                creates=tuple(str(item) for item in raw.get("creates", ())),
                contributes=tuple(str(item) for item in raw.get("contributes", ())),
                requires=tuple(str(item) for item in raw.get("requires", ())),
                produces=tuple(str(item) for item in raw.get("produces", ())),
                time=(str(raw["time"]) if raw.get("time") is not None else None),
                dt=(str(raw["dt"]) if raw.get("dt") is not None else None),
                metadata=dict(raw.get("metadata", {})),
            )
            for index, raw in enumerate(template)
        ]

    def _validate_dependencies(
        self,
        nodes: list[ResolvedNode],
        instances: list[ResolvedComponentInstance],
    ) -> None:
        kinds = [node.kind for node in nodes]
        has_fine_level = any(node.level == 1 for node in nodes)
        required_kinds = ["Diagnostics", "SteeringSafePoint", "CommitCoarseStep"]
        if has_fine_level:
            required_kinds.extend(["ZeroFluxRegister", "Reflux", "AverageDown"])
        for required in required_kinds:
            if required not in kinds:
                raise GraphValidationError(f"integrator graph omits required node {required}")
        diagnostics = kinds.index("Diagnostics")
        steering = kinds.index("SteeringSafePoint")
        commit = kinds.index("CommitCoarseStep")
        average_down = -1
        if has_fine_level:
            reflux = kinds.index("Reflux")
            average_down = kinds.index("AverageDown")
            if not reflux < average_down < diagnostics:
                raise GraphValidationError(
                    "synchronized diagnostics must run after reflux and average-down"
                )
        checkpoint_indices = [
            index for index, kind in enumerate(kinds) if kind == "OptionalCheckpoint"
        ]
        if len(checkpoint_indices) != 1 or not diagnostics < steering < checkpoint_indices[0] < commit:
            raise GraphValidationError(
                "control nodes must order diagnostics, steering, checkpoint, then commit"
            )
        if has_fine_level and any(index < average_down for index in checkpoint_indices):
            raise GraphValidationError(
                "checkpoints are only legal at synchronized coarse-step boundaries"
            )
        flux_debt = 0
        for node in nodes:
            if node.kind == "ZeroFluxRegister":
                flux_debt = 0
            elif node.kind == "Advance" and node.contributes:
                flux_debt += 1
            elif node.kind == "Reflux":
                if flux_debt == 0:
                    raise GraphValidationError("reflux has no accumulated flux contributions")
                flux_debt = 0
            elif node.kind in {"Diagnostics", "OptionalCheckpoint"} and flux_debt:
                raise GraphValidationError(
                    f"{node.kind} is scheduled while flux-register debt is live"
                )
        diagnostic_contracts = [
            task
            for instance in instances
            if instance.contract.kind is ComponentKind.DIAGNOSTIC
            for task in instance.contract.tasks
        ]
        if any(task.requires_synchronized_hierarchy for task in diagnostic_contracts):
            if has_fine_level and diagnostics < average_down:
                raise GraphValidationError("diagnostic requires a synchronized hierarchy")
