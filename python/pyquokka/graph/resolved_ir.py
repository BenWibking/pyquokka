from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..canonical import sha256_json


@dataclass(frozen=True)
class ResolvedNode:
    index: int
    kind: str
    level: int | None
    reads: tuple[str, ...] = ()
    creates: tuple[str, ...] = ()
    contributes: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    time: str | None = None
    dt: str | None = None
    metadata: dict[str, Any] | None = None

    def canonical(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "index": self.index,
            "kind": self.kind,
            "level": self.level,
            "reads": list(self.reads),
            "creates": list(self.creates),
            "contributes": list(self.contributes),
            "requires": list(self.requires),
            "produces": list(self.produces),
        }
        if self.time is not None:
            result["time"] = self.time
        if self.dt is not None:
            result["dt"] = self.dt
        if self.metadata:
            result["metadata"] = self.metadata
        return result


@dataclass(frozen=True)
class ResolvedPlan:
    dimension: int
    mesh_epoch: int
    components: tuple[dict[str, Any], ...]
    fields: tuple[dict[str, Any], ...]
    nodes: tuple[ResolvedNode, ...]
    safe_points: tuple[str, ...]
    plugin_artifacts: tuple[dict[str, Any], ...]

    def canonical(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "dimension": self.dimension,
            "mesh_epoch": self.mesh_epoch,
            "components": list(self.components),
            "fields": list(self.fields),
            "nodes": [node.canonical() for node in self.nodes],
            "safe_points": list(self.safe_points),
            "plugin_artifacts": list(self.plugin_artifacts),
        }

    @property
    def sha256(self) -> str:
        return sha256_json(self.canonical())

