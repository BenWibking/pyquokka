from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any


class SafePoint(str, enum.Enum):
    BEFORE_COARSE_STEP = "BEFORE_COARSE_STEP"
    AFTER_COARSE_STEP = "AFTER_COARSE_STEP"
    BEFORE_DIAGNOSTICS = "BEFORE_DIAGNOSTICS"
    BEFORE_CHECKPOINT = "BEFORE_CHECKPOINT"
    AFTER_CHECKPOINT = "AFTER_CHECKPOINT"


@dataclass(frozen=True)
class Status:
    coarse_step: int
    time: float
    safe_point: SafePoint


@dataclass(frozen=True)
class SetParameter:
    component: Any
    name: str
    value: Any


@dataclass(frozen=True)
class SetDiagnosticInterval:
    diagnostic: Any
    every: int


@dataclass(frozen=True)
class RequestCheckpoint:
    pass


@dataclass(frozen=True)
class RequestStop:
    pass


@dataclass(frozen=True)
class SteeringRegistration:
    safe_point: SafePoint
    callback: Any

