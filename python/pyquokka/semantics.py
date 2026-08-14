from __future__ import annotations

import enum
import re
from dataclasses import dataclass

from .errors import ContractError

_SEMANTIC_ID = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*(?:\.[a-z0-9_-]+)+@[1-9][0-9]*$")


class Centering(str, enum.Enum):
    CELL = "cell"
    FACE = "face"


class Persistence(str, enum.Enum):
    CHECKPOINTED = "checkpointed"
    TRANSIENT = "transient"


class AccessMode(str, enum.Enum):
    READ = "read"
    CREATE = "create"
    CONTRIBUTE = "contribute"


@dataclass(frozen=True, order=True)
class SemanticId:
    value: str

    def __post_init__(self) -> None:
        if not _SEMANTIC_ID.fullmatch(self.value):
            raise ContractError(
                f"semantic ID {self.value!r} is not a stable versioned ID"
            )

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class SemanticDescriptor:
    id: SemanticId
    scalar_type: str
    shape: tuple[int, ...]
    dimensions: str
    centering: Centering
    sampling: str
    persistence: Persistence
    conservation_role: str

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "SemanticDescriptor":
        return cls(
            id=SemanticId(str(raw["id"])),
            scalar_type=str(raw["scalar_type"]),
            shape=tuple(int(item) for item in raw.get("shape", ())),
            dimensions=str(raw.get("dimensions", "dimensionless")),
            centering=Centering(str(raw["centering"])),
            sampling=str(raw["sampling"]),
            persistence=Persistence(str(raw["persistence"])),
            conservation_role=str(raw["conservation_role"]),
        )


@dataclass(frozen=True)
class FieldSchema:
    semantic_id: SemanticId
    centering: Centering
    components: int
    scalar_type: str
    persistence: Persistence
    checkpoint_policy: str
    transfer_policy: str

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "FieldSchema":
        return cls(
            semantic_id=SemanticId(str(raw["semantic_id"])),
            centering=Centering(str(raw["centering"])),
            components=int(raw["components"]),
            scalar_type=str(raw["scalar_type"]),
            persistence=Persistence(str(raw["persistence"])),
            checkpoint_policy=str(raw["checkpoint_policy"]),
            transfer_policy=str(raw["transfer_policy"]),
        )


ADVECTED_SCALAR = SemanticId("org.pyquokka.test.advected_scalar.cell_average@1")
CONSTANT_VELOCITY = SemanticId(
    "org.pyquokka.test.constant_advection_velocity@1"
)
ADVECTED_SCALAR_FLUX = SemanticId(
    "org.pyquokka.test.advected_scalar.face_flux@1"
)
CONSERVED_MASS = SemanticId("org.pyquokka.test.conserved_mass@1")

