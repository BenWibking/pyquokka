from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SemanticComponent:
    instance_id: str
    component_id: str
    kind: str
    parameters: dict[str, Any]
    owns: tuple[str, ...]
    provides: tuple[str, ...]
    requires: tuple[str, ...]


@dataclass(frozen=True)
class SemanticGraph:
    components: tuple[SemanticComponent, ...]
    fields: tuple[dict[str, Any], ...]
    initial_conditions: tuple[dict[str, str], ...]
    refinement_policy: str | None
    steering_handlers: tuple[dict[str, str], ...]

    def canonical(self) -> dict[str, Any]:
        return {
            "components": [
                {
                    "instance_id": item.instance_id,
                    "component_id": item.component_id,
                    "kind": item.kind,
                    "parameters": item.parameters,
                    "owns": list(item.owns),
                    "provides": list(item.provides),
                    "requires": list(item.requires),
                }
                for item in self.components
            ],
            "fields": list(self.fields),
            "initial_conditions": list(self.initial_conditions),
            "refinement_policy": self.refinement_policy,
            "steering_handlers": list(self.steering_handlers),
        }

