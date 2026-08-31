# ABOUTME: Tests for the native graph compiler's plan forms and validation failures.
# ABOUTME: Covers bound-node derivation, parameter/contract rejection, and ghost inference.
from __future__ import annotations

import dataclasses

import pytest

from pyquokka.errors import ContractError
from pyquokka.graph.compiler import GraphCompiler
from pyquokka.graph.inspect import inspect_compiled
from pyquokka.components import ComponentCatalog

from .helpers import make_simulation


class _ComponentFixture:
    def __init__(self, components, records):
        self._components = components
        self._records = records

    def resolve(self, component_id):
        return self._components[component_id]

    def provenance_records(self):
        return self._records


def test_compiler_derives_subcycled_graph_and_ghost_width(tmp_path) -> None:
    compiled = make_simulation(tmp_path).compile()
    assert type(compiled.semantic_graph).__module__ == "pyquokka._native"
    assert type(compiled.resolved_plan).__module__ == "pyquokka._native"
    assert type(compiled.execution_plan).__module__ == "pyquokka._native"
    assert compiled.plan_hash == make_simulation(tmp_path / "other").compile().plan_hash
    assert compiled.plan_hash != make_simulation(
        tmp_path / "different-mesh", cells=128
    ).compile().plan_hash
    canonical = compiled.execution_plan.canonical()
    assert "scratch" not in canonical
    assert "nodes" not in canonical
    assert canonical["mesh"]["base_cells"] == [64]
    assert [node.kind for node in compiled.resolved_plan.nodes] == [
        "BeginCoarseStep",
        "MaybeRegrid",
        "ZeroFluxRegister",
        "FillGhosts",
        "Advance",
        "FillPatch",
        "Advance",
        "CommitFineSubstep",
        "FillPatch",
        "Advance",
        "CommitFineSubstep",
        "Reflux",
        "AverageDown",
        "Diagnostics",
        "SteeringSafePoint",
        "OptionalCheckpoint",
        "CommitCoarseStep",
    ]
    storage = compiled.execution_plan.storage[0]
    assert storage.ghost_cells == 1
    assert "UpwindAdvance reads offsets [-1,1]" in storage.reason
    assert "after Reflux and AverageDown" in inspect_compiled(compiled, "memory")


def test_execution_plan_binds_node_opcodes_and_time_scales(tmp_path) -> None:
    compiled = make_simulation(tmp_path).compile()
    bound = compiled.execution_plan.bound_nodes
    assert [node.op for node in bound] == [
        "BeginCoarseStep",
        "MaybeRegrid",
        "ZeroFluxRegister",
        "FillGhosts",
        "Advance",
        "FillPatch",
        "Advance",
        "CommitFineSubstep",
        "FillPatch",
        "Advance",
        "CommitFineSubstep",
        "Reflux",
        "AverageDown",
        "Diagnostics",
        "SteeringSafePoint",
        "OptionalCheckpoint",
        "CommitCoarseStep",
    ]
    fill_patches = [node for node in bound if node.op == "FillPatch"]
    assert fill_patches[0].level == 1
    assert fill_patches[0].time_offset is None
    assert fill_patches[0].coarse_temporal_interpolation is False
    assert fill_patches[1].time_offset is None
    assert fill_patches[1].coarse_temporal_interpolation is False
    advances = [node for node in bound if node.op == "Advance"]
    assert [(node.level, node.dt_scale) for node in advances] == [
        (0, 1.0),
        (1, 0.5),
        (1, 0.5),
    ]
    invocation = advances[0].invocations[0]
    assert invocation.instance_id.endswith("advection:upwind#0")
    assert invocation.task_id == "UpwindAdvance"
    assert invocation.reads[0].semantic_type_id.endswith("cell_average@1")
    assert invocation.reads[0].bundle == "cell_state"
    assert invocation.reads[0].component_offset == 0
    assert invocation.creates[0].bundle == "cell_state"
    assert invocation.contributes[0].bundle == "face_flux"
    diagnostics = [node for node in bound if node.op == "Diagnostics"]
    assert diagnostics[0].invocations[0].instance_id.endswith(
        "diagnostic:conserved_mass#0"
    )
    assert diagnostics[0].invocations[0].reads[0].bundle == "cell_state"
    assert diagnostics[0].invocations[0].reads[0].semantic_type_id == (
        invocation.reads[0].semantic_type_id
    )
    assert diagnostics[0].invocations[0].task_id == "ConservedMass"
    steering = [node for node in bound if node.op == "SteeringSafePoint"]
    assert steering[0].safe_point == "AFTER_COARSE_STEP"
    ghosts = [node for node in bound if node.op == "FillGhosts"]
    assert ghosts[0].level == 0
    assert ghosts[0].time_offset is None


def test_unknown_component_parameter_is_rejected_by_native_compiler(tmp_path) -> None:
    simulation = make_simulation(tmp_path)
    simulation._component_specs[0].parameters["not_a_parameter"] = 1
    with pytest.raises(ContractError, match="unknown parameters"):
        simulation.compile(force=True)


def test_component_parameter_kind_is_validated_by_native_compiler(tmp_path) -> None:
    simulation = make_simulation(tmp_path)
    simulation._component_specs[0].parameters["cfl"] = "fast"
    with pytest.raises(ContractError, match="cfl.*declared kind real"):
        simulation.compile(force=True)


def test_missing_initial_condition_fails_before_allocation(tmp_path) -> None:
    simulation = make_simulation(tmp_path)
    simulation._initial_conditions.clear()
    with pytest.raises(ContractError, match="missing Python initial condition"):
        simulation.compile(force=True)


def test_duplicate_field_owner_is_rejected(tmp_path) -> None:
    simulation = make_simulation(tmp_path)
    simulation.add("org.pyquokka.advection:upwind")
    with pytest.raises(ContractError, match="must have one owner"):
        simulation.compile(force=True)


def test_integrator_is_not_coupled_to_operator_specific_capabilities(tmp_path) -> None:
    manager = ComponentCatalog()
    components = manager.components()
    operator = components["org.pyquokka.advection:upwind"]
    contract = dataclasses.replace(
        operator.contract,
        provides=tuple(
            item
            for item in operator.contract.provides
            if not item.startswith("dt_constraint:")
        ),
    )
    components = dict(components)
    components[operator.contract.component_id] = dataclasses.replace(
        operator, contract=contract
    )
    simulation = make_simulation(tmp_path)
    compiled = GraphCompiler(
        _ComponentFixture(components, manager.provenance_records())
    ).compile(simulation)
    assert compiled.execution_plan.bound_nodes


def test_unsupported_runtime_field_storage_is_rejected(tmp_path) -> None:
    manager = ComponentCatalog()
    components = manager.components()
    operator = components["org.pyquokka.advection:upwind"]
    field = dataclasses.replace(operator.contract.fields[0], scalar_type="float32")
    contract = dataclasses.replace(operator.contract, fields=(field,))
    components = dict(components)
    components[operator.contract.component_id] = dataclasses.replace(
        operator, contract=contract
    )
    simulation = make_simulation(tmp_path)
    with pytest.raises(ContractError, match="checkpointed float64 cell fields only"):
        GraphCompiler(_ComponentFixture(components, manager.provenance_records())).compile(
            simulation
        )


@pytest.mark.parametrize(
    ("change", "value"),
    [("checkpoint_policy", "on_change"), ("transfer_policy", "linear")],
)
def test_unimplemented_field_policy_is_rejected(tmp_path, change, value) -> None:
    manager = ComponentCatalog()
    components = manager.components()
    operator = components["org.pyquokka.advection:upwind"]
    field = dataclasses.replace(operator.contract.fields[0], **{change: value})
    contract = dataclasses.replace(operator.contract, fields=(field,))
    components = dict(components)
    components[operator.contract.component_id] = dataclasses.replace(
        operator, contract=contract
    )
    with pytest.raises(ContractError, match="does not implement field policy"):
        GraphCompiler(
            _ComponentFixture(components, manager.provenance_records())
        ).compile(make_simulation(tmp_path))
