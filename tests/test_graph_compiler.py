# ABOUTME: Tests for the native graph compiler's plan forms and validation failures.
# ABOUTME: Covers bound-node derivation, parameter/contract rejection, and ghost inference.
from __future__ import annotations

import hashlib
import pytest

from pyquokka._backend import native_backend
from pyquokka.errors import ContractError
from pyquokka.graph.inspect import canonical_plan_json, inspect_compiled

from .helpers import make_simulation


def capture_compile_request(tmp_path, monkeypatch):
    _native = native_backend(1)

    requests = []
    compile_graph = _native.compile_graph
    monkeypatch.setattr(
        _native,
        "compile_graph",
        lambda request: requests.append(request) or compile_graph(request),
    )
    make_simulation(tmp_path).compile()
    assert len(requests) == 1
    return requests[0], compile_graph


def test_compiler_derives_subcycled_graph_and_ghost_width(tmp_path) -> None:
    compiled = make_simulation(tmp_path).compile()
    assert type(compiled.semantic_graph).__module__ == compiled.backend.__name__
    assert type(compiled.resolved_plan).__module__ == compiled.backend.__name__
    assert type(compiled.execution_plan).__module__ == compiled.backend.__name__
    assert compiled.plan_hash == make_simulation(tmp_path / "other").compile().plan_hash
    assert (
        hashlib.sha256(canonical_plan_json(compiled).encode("utf-8")).hexdigest()
        == compiled.plan_hash
    )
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
        "BeginSubcycle",
        "FillPatch",
        "Advance",
        "CommitFineSubstep",
        "EndSubcycle",
        "Reflux",
        "AverageDown",
        "Diagnostics",
        "SteeringSafePoint",
        "OptionalCheckpoint",
        "CommitCoarseStep",
    ]
    advances = [
        node for node in compiled.resolved_plan.nodes if node.kind == "Advance"
    ]
    assert [(node.time, node.dt) for node in advances] == [
        (0.0, "dt"),
        (0.0, "dt/2"),
    ]
    steering = next(
        node
        for node in compiled.resolved_plan.nodes
        if node.kind == "SteeringSafePoint"
    )
    assert steering.metadata == {"safe_point": "AFTER_COARSE_STEP"}
    assert steering.canonical() == {
        "contributes": [],
        "creates": [],
        "establishes": [],
        "forbids": [],
        "index": 13,
        "invalidates": [],
        "kind": "SteeringSafePoint",
        "level": None,
        "metadata": {"safe_point": "AFTER_COARSE_STEP"},
        "produces": [],
        "reads": [],
        "requires": [],
    }
    storage = compiled.execution_plan.storage[0]
    assert storage.ghost_cells == 1
    assert storage.ghost_axes == (1,)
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
        "BeginSubcycle",
        "FillPatch",
        "Advance",
        "CommitFineSubstep",
        "EndSubcycle",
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
    assert len(fill_patches) == 1
    assert bound[5].repeat_count == 2
    advances = [node for node in bound if node.op == "Advance"]
    assert [(node.level, node.dt_scale) for node in advances] == [
        (0, 1.0),
        (1, 0.5),
    ]
    assert [node.time_offset for node in advances] == [0.0, 0.0]
    assert all(node.stage_index == 0 for node in advances)
    assert all(node.stage_count == 1 for node in advances)
    assert all(node.flux_weight == 1.0 for node in advances)
    invocation = advances[0].invocations[0]
    assert invocation.instance_id.endswith("advection:upwind#0")
    assert invocation.task_id == "UpwindAdvance"
    assert invocation.reads[0].semantic_type_id.endswith("cell_average@1")
    assert invocation.reads[0].bundle == "cell_state"
    assert invocation.reads[0].component_offset == 0
    assert invocation.creates == []
    assert invocation.flux_contributions[0].bundle == "face_flux"
    assert invocation.source_contributions == []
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


def test_ssprk2_lowers_stage_algebra_and_flux_weights(tmp_path) -> None:
    compiled = make_simulation(
        tmp_path,
        max_level=0,
        integrator="org.pyquokka.integrator:ssprk2",
    ).compile()
    advances = [
        node for node in compiled.execution_plan.bound_nodes if node.op == "Advance"
    ]
    assert len(advances) == 2
    assert [node.stage_index for node in advances] == [0, 1]
    assert [node.stage_count for node in advances] == [2, 2]
    assert [node.time_offset for node in advances] == [0.0, 1.0]
    assert [node.start_weight for node in advances] == [0.0, 0.5]
    assert [node.input_weight for node in advances] == [1.0, 0.5]
    assert [node.rhs_weight for node in advances] == [1.0, 0.5]
    assert [node.flux_weight for node in advances] == [0.5, 0.5]
    resolved = [node for node in compiled.resolved_plan.nodes if node.kind == "Advance"]
    assert resolved[0].reads == ["state:level=0:step_start"]
    assert resolved[0].creates == ["state:level=0:stage=1"]
    assert resolved[1].reads == [
        "state:level=0:stage=1",
        "state:level=0:step_start",
    ]
    assert resolved[1].creates == ["state:level=0:next"]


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


def test_compile_request_carries_only_component_identity_and_parameters(
    tmp_path, monkeypatch
) -> None:
    _native = native_backend(1)

    request, _ = capture_compile_request(tmp_path, monkeypatch)
    assert "compiled_components" not in request
    for component in request["components"]:
        assert set(component) == {
            "component_id",
            "instance_id",
            "role",
            "supplied_parameters",
        }
    contracts = _native.compiled_component_contracts()
    assert contracts
    assert all(
        not hasattr(contract, "api_pointer")
        for contract in contracts.values()
    )


@pytest.mark.parametrize("forged_key", ["contract", "api_pointer"])
def test_native_catalog_rejects_forged_component_implementation(
    tmp_path, monkeypatch, forged_key
) -> None:
    _native = native_backend(1)

    request, compile_graph = capture_compile_request(tmp_path, monkeypatch)
    request["components"][0][forged_key] = 0

    with pytest.raises(
        _native.NativeContractError,
        match="resolved by the native catalog",
    ):
        compile_graph(request)


def test_native_catalog_rejects_unknown_component_identity(
    tmp_path, monkeypatch
) -> None:
    _native = native_backend(1)

    request, compile_graph = capture_compile_request(tmp_path, monkeypatch)
    request["components"][0]["component_id"] = "org.example:unknown"

    with pytest.raises(
        _native.NativeContractError,
        match="not present in the native compiled catalog",
    ):
        compile_graph(request)


@pytest.mark.parametrize("method,stages", [("subcycled_forward_euler", 1), ("ssprk2", 2)])
@pytest.mark.parametrize("max_level,trace", [
    (0, "A0"),
    (1, "A0 A1 C1 A1 C1 R0 D0"),
    (2, "A0 A1 A2 C2 A2 C2 R1 D1 C1 A1 A2 C2 A2 C2 R1 D1 C1 R0 D0"),
])
def test_integrators_preserve_subcycling_and_synchronization(tmp_path, method, stages,
                                                            max_level, trace):
    plan = make_simulation(
        tmp_path, max_level=max_level, integrator=f"org.pyquokka.integrator:{method}"
    ).compile().execution_plan
    # Independently expand only these small plans to compare with the original
    # unrolled traces, including nested commits and coarse/fine synchronization.
    nodes = []
    loops = []
    for node in plan.bound_nodes:
        if node.op == "BeginSubcycle":
            loops.append((node, len(nodes)))
        elif node.op == "EndSubcycle":
            begin, index = loops.pop()
            assert begin.level == node.level and begin.repeat_count == 2
            nodes.extend(nodes[index:])
        else:
            nodes.append(node)
    assert not loops
    symbols = {"Advance": "A", "CommitFineSubstep": "C", "Reflux": "R", "AverageDown": "D"}
    actual = [f"{symbols[node.op]}{node.level}" for node in nodes
              if node.op in symbols and (node.op != "Advance" or node.stage_index == 0)]
    assert actual == trace.split()
    assert nodes[0].op == "BeginCoarseStep"
    assert [node.op for node in nodes[-4:]] == [
        "Diagnostics", "SteeringSafePoint", "OptionalCheckpoint", "CommitCoarseStep"
    ]
    for level in range(max_level + 1):
        advances = [node for node in nodes if node.op == "Advance" and node.level == level]
        assert len(advances) == stages * 2**level
        assert [node.stage_index for node in advances] == list(range(stages)) * 2**level
        assert all(node.dt_scale == 1 / 2**level for node in advances)
        assert all(node.stage_count == stages for node in advances)
        assert all(node.flux_weight == 1 / stages for node in advances)


@pytest.mark.parametrize("method", ["subcycled_forward_euler", "ssprk2"])
@pytest.mark.parametrize("key,value", [("max_level", 21), ("refinement_ratio", 4),
                                       ("subcycling", False)])
def test_shared_amr_schedule_rejects_unsupported_hierarchies(tmp_path, monkeypatch,
                                                           method, key, value):
    request, compile_graph = capture_compile_request(tmp_path, monkeypatch)
    request["components"][1]["component_id"] = f"org.pyquokka.integrator:{method}"
    request["mesh"][key] = value
    with pytest.raises(RuntimeError, match="native integrator rejected the requested hierarchy"):
        compile_graph(request)


@pytest.mark.parametrize("method,stages", [("subcycled_forward_euler", 1), ("ssprk2", 2)])
@pytest.mark.parametrize("depth", [3, 10, 19, 20])
def test_deep_subcycles_have_linear_static_size(tmp_path, method, stages, depth):
    compiled = make_simulation(
        tmp_path, max_level=depth, integrator=f"org.pyquokka.integrator:{method}"
    ).compile()
    resolved = compiled.resolved_plan.nodes
    bound = compiled.execution_plan.bound_nodes
    assert len(resolved) == len(bound) == 6 + stages + (8 + stages) * depth
    assert [n.kind for n in resolved] == [n.op for n in bound]
    assert [n.repeat_count for n in resolved] == [n.repeat_count for n in bound]
    assert [n.level for n in bound if n.op == "BeginSubcycle"] == list(range(1, depth + 1))
    assert [n.level for n in bound if n.op == "EndSubcycle"] == list(range(depth, 0, -1))
    assert [n.dt_scale for n in bound if n.op == "Advance"] == [
        2.0 ** -level for level in range(depth + 1) for _ in range(stages)
    ]
    canonical = compiled.execution_plan.canonical()["bound_nodes"]
    assert [n["repeat_count"] for n in canonical if n["op"] == "BeginSubcycle"] == [2] * depth
    assert hashlib.sha256(canonical_plan_json(compiled).encode()).hexdigest() == compiled.plan_hash


@pytest.mark.parametrize("method,stages", [("subcycled_forward_euler", 1), ("ssprk2", 2)])
@pytest.mark.parametrize("max_level", range(21))
def test_stock_integrators_compile_at_every_level(tmp_path, method, stages, max_level):
    # max_level is bounded at 20, so compiling every level count establishes
    # schedule validity for all of them; no level is covered by extrapolation.
    compiled = make_simulation(
        tmp_path, max_level=max_level, integrator=f"org.pyquokka.integrator:{method}"
    ).compile()
    bound = compiled.execution_plan.bound_nodes
    assert len(bound) == 6 + stages + (8 + stages) * max_level
    assert {n.level for n in bound if n.op == "Advance"} == set(range(max_level + 1))
    for node in bound:
        if node.op == "Advance" and node.stage_index == 0:
            assert node.requires_predicates == (f"GhostsValid(level={node.level})",)
            assert node.invalidates_predicates == (f"GhostsValid(level={node.level})",)
        if node.op == "FillPatch":
            assert node.requires_predicates == (
                f"CandidateValidated(level={node.level - 1})",
            )
    diagnostics = next(node for node in bound if node.op == "Diagnostics")
    assert diagnostics.requires_predicates == ("CandidateValidated(level=0)",)
    span = "0" if max_level == 1 else f"0..{max_level - 1}"
    fine = "1" if max_level == 1 else f"1..{max_level}"
    assert diagnostics.forbids_predicates == (() if max_level == 0 else (
        f"CandidateValidated(level={fine})",
        f"FluxDebtLive(level={span})",
        f"AverageDownPending(level={span})",
    ))
    assert hashlib.sha256(canonical_plan_json(compiled).encode()).hexdigest() == compiled.plan_hash


def test_refined_index_overflow_rejected_before_mesh_allocation(tmp_path):
    with pytest.raises(ContractError, match="integer index range"):
        make_simulation(tmp_path, max_level=20, cells=2048).compile()
