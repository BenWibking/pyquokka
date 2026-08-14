from __future__ import annotations

import json

from ..canonical import canonical_json
from .compiler import CompiledSimulation


def inspect_compiled(compiled: CompiledSimulation, stage: str) -> str:
    if stage == "semantic":
        return json.dumps(compiled.semantic_graph.canonical(), indent=2, sort_keys=True)
    if stage == "resolved":
        return json.dumps(compiled.resolved_plan.canonical(), indent=2, sort_keys=True)
    if stage == "execution":
        return json.dumps(compiled.execution_plan.canonical(), indent=2, sort_keys=True)
    if stage == "memory":
        lines: list[str] = []
        for binding in compiled.execution_plan.storage:
            lines.extend(
                [
                    f"Field {binding.semantic_id}",
                    f"  storage: {binding.bundle} component {binding.component_offset}",
                    f"  time slots: {', '.join(binding.time_slots)}",
                    f"  allocated ghosts: {binding.ghost_cells}",
                    f"  reason: {binding.reason}",
                ]
            )
        lines.extend(
            [
                "",
                "Diagnostic ConservedMass",
                "  scheduled: after Reflux and AverageDown",
                "  reason: requires SynchronizedAMRHierarchy",
                f"  plan sha256: {compiled.plan_hash}",
            ]
        )
        return "\n".join(lines)
    raise ValueError(f"unknown inspection stage {stage!r}")


def canonical_plan_json(compiled: CompiledSimulation) -> str:
    return canonical_json(compiled.resolved_plan.canonical())

