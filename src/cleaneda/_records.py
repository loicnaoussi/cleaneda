"""Shared record types used to build the unified transformation log."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TransformationRecord:
    """One logged transformation applied to a column (or the whole dataset).

    Instances of this class are what `CleanEDA.log_` and `to_config()` are
    built from: each transformer step appends records describing exactly
    what it did, so the full pipeline run can be inspected or replayed.
    """

    step: str
    column: str | None
    action: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "column": self.column,
            "action": self.action,
            "details": self.details,
        }
