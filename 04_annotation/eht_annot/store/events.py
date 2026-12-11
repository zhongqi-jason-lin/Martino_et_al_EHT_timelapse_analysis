"""Append-only event log with a revision counter."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


class EventLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def read_all(self) -> list:
        out = []
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def next_revision(self) -> int:
        return len(self.read_all()) + 1

    def append(self, event: dict) -> int:
        rev = self.next_revision()
        rec = dict(event)
        rec["revision"] = rev
        with self.path.open("a") as f:
            f.write(json.dumps(rec, sort_keys=True, default=_json_default) + "\n")
        return rev
