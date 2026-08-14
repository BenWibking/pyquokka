from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .resolved_ir import ResolvedNode, ResolvedPlan


@dataclass(frozen=True)
class StorageBinding:
    semantic_id: str
    bundle: str
    component_offset: int
    components: int
    time_slots: tuple[str, ...]
    ghost_cells: int
    reason: str

    def canonical(self) -> dict[str, Any]:
        return {
            "semantic_id": self.semantic_id,
            "bundle": self.bundle,
            "component_offset": self.component_offset,
            "components": self.components,
            "time_slots": list(self.time_slots),
            "ghost_cells": self.ghost_cells,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExecutionPlan:
    mesh_epoch: int
    resolved: ResolvedPlan
    storage: tuple[StorageBinding, ...]
    scratch: tuple[dict[str, Any], ...]
    nodes: tuple[ResolvedNode, ...]

    def canonical(self) -> dict[str, Any]:
        return {
            "mesh_epoch": self.mesh_epoch,
            "resolved_plan_sha256": self.resolved.sha256,
            "storage": [item.canonical() for item in self.storage],
            "scratch": list(self.scratch),
            "nodes": [node.canonical() for node in self.nodes],
        }

