from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

from .semantics import FieldSchema, SemanticDescriptor, SemanticId


class ComponentKind(str, enum.Enum):
    OPERATOR = "operator"
    INTEGRATOR = "integrator"
    DIAGNOSTIC = "diagnostic"


@dataclass(frozen=True)
class TaskContract:
    id: str
    reads: tuple[str, ...]
    creates: tuple[str, ...]
    contributes: tuple[str, ...]
    footprint: tuple[int, int]
    scope: str
    requires_synchronized_hierarchy: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TaskContract":
        footprint = raw.get("footprint", (0, 0))
        return cls(
            id=str(raw["id"]),
            reads=tuple(str(item) for item in raw.get("reads", ())),
            creates=tuple(str(item) for item in raw.get("creates", ())),
            contributes=tuple(str(item) for item in raw.get("contributes", ())),
            footprint=(int(footprint[0]), int(footprint[1])),
            scope=str(raw.get("scope", "level")),
            requires_synchronized_hierarchy=bool(
                raw.get("requires_synchronized_hierarchy", False)
            ),
        )


@dataclass(frozen=True)
class ParameterPolicy:
    kind: str
    default: Any
    mutable_at: str | None

    @property
    def mutable(self) -> bool:
        return self.mutable_at is not None


@dataclass(frozen=True)
class ComponentContract:
    component_id: str
    kind: ComponentKind
    semantics: tuple[SemanticDescriptor, ...]
    fields: tuple[FieldSchema, ...]
    owns: tuple[SemanticId, ...]
    provides: tuple[str, ...]
    requires: tuple[str, ...]
    create_authority: tuple[str, ...]
    contribute_authority: tuple[str, ...]
    tasks: tuple[TaskContract, ...]
    parameters: dict[str, ParameterPolicy]
    exposed_fields: dict[str, SemanticId]

    @classmethod
    def from_dict(cls, component_id: str, raw: dict[str, Any]) -> "ComponentContract":
        authority = raw.get("authority", {})
        parameters = {
            str(name): ParameterPolicy(
                kind=str(definition["kind"]),
                default=definition.get("default"),
                mutable_at=(
                    str(definition["mutable_at"])
                    if definition.get("mutable_at") is not None
                    else None
                ),
            )
            for name, definition in raw.get("parameters", {}).items()
        }
        return cls(
            component_id=component_id,
            kind=ComponentKind(str(raw["kind"])),
            semantics=tuple(
                SemanticDescriptor.from_dict(item)
                for item in raw.get("semantics", ())
            ),
            fields=tuple(FieldSchema.from_dict(item) for item in raw.get("fields", ())),
            owns=tuple(SemanticId(str(item)) for item in raw.get("owns", ())),
            provides=tuple(str(item) for item in raw.get("provides", ())),
            requires=tuple(str(item) for item in raw.get("requires", ())),
            create_authority=tuple(str(item) for item in authority.get("create", ())),
            contribute_authority=tuple(
                str(item) for item in authority.get("contribute", ())
            ),
            tasks=tuple(TaskContract.from_dict(item) for item in raw.get("tasks", ())),
            parameters=parameters,
            exposed_fields={
                str(name): SemanticId(str(value))
                for name, value in raw.get("exposed_fields", {}).items()
            },
        )
