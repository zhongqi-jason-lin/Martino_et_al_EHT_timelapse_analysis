"""Schema and validation for the annotation store."""
from __future__ import annotations
from dataclasses import dataclass

REVIEW_STATUS = ("confirmed", "auto", "unresolved")
FATE = ("active", "lost", "delaminated")   # a division is an edge, not a fate
DECISION_SOURCE = ("human", "algo")
EVENT_TYPES = ("enroll", "confirm", "join", "split", "division", "merge_track",
               "remove_track", "reset_all", "fate", "undo", "redo")

IDENTITY_STATES_COLS = ("lineage_id", "branch_id", "frame", "object_label",
                        "z", "y", "x", "review_status", "fate",
                        "decision_source", "confidence", "revision")
LINEAGE_EDGES_COLS = ("event_id", "event_type", "lineage_id",
                      "parent_branch_id", "child_branch_id",
                      "parent_last_frame", "child_first_frame",
                      "confirmed_by", "note")


@dataclass(frozen=True)
class StateRow:
    lineage_id: str
    branch_id: str
    frame: int
    object_label: int
    z: float
    y: float
    x: float
    review_status: str
    fate: str
    decision_source: str
    confidence: float
    revision: int

    def validate(self) -> "StateRow":
        if self.review_status not in REVIEW_STATUS:
            raise ValueError(f"bad review_status {self.review_status!r}")
        if self.fate not in FATE:
            raise ValueError(f"bad fate {self.fate!r}")
        if self.decision_source not in DECISION_SOURCE:
            raise ValueError(f"bad decision_source {self.decision_source!r}")
        if self.frame < 0:
            raise ValueError("frame must be >= 0")
        return self

    def as_record(self) -> dict:
        return {c: getattr(self, c) for c in IDENTITY_STATES_COLS}


@dataclass(frozen=True)
class EdgeRow:
    event_id: str
    event_type: str
    lineage_id: str
    parent_branch_id: str
    child_branch_id: str
    parent_last_frame: int
    child_first_frame: int
    confirmed_by: str
    note: str = ""

    def validate(self) -> "EdgeRow":
        if self.event_type not in EVENT_TYPES:
            raise ValueError(f"bad event_type {self.event_type!r}")
        if self.child_first_frame != self.parent_last_frame + 1:
            raise ValueError("child_first_frame must be parent_last_frame + 1")
        return self

    def as_record(self) -> dict:
        return {c: getattr(self, c) for c in LINEAGE_EDGES_COLS}
