"""Proposal sets for the mask annotator (`python -m eht_annot.app.run --proposals DIR`).

A proposal moves a set of voxels on one frame from `from_id` to `to_id`. DIR holds `index.json` and
one `<item_id>.npz` per item. `index.json` has "schema" ("eht-proposals/1" or "eht-proposals/1.1"),
"base_sha256" (the full hash in the store's source_sha256.txt) and "proposals", a list of items with
"item_id", "frame" (t index of the TZYX volume), "from_id", "to_id", "n_voxels", "region_hash" and,
optionally, "reason", "empties_source_on_frame" and "empties_source_entirely". Each npz holds "bbox"
(z0, z1, y0, y1, x0, x1, half-open) and "mask" (bool, the bbox shape, n_voxels set). "region_hash" is
`store.masks.hash_array` of the frame inside bbox when the item was made. Only voxels still owned by
`from_id` move; an item whose region changed, or a set made for another base volume, is refused.
Optional "generated_against_events" and "generated_against_store_sha256" (the store's event count
and hash when the set was made) are only printed.

Proposal sets come from in-house quality checks that are not part of this repository; any tool
that writes this format can feed the annotator.
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eht_annot.store.masks import hash_array, make_patch

SUPPORTED = {"eht-proposals/1", "eht-proposals/1.1"}


@dataclass(frozen=True)
class Proposal:
    item_id: str
    frame: int
    from_id: int
    to_id: int
    n_voxels: int
    reason: str
    region_hash: str
    empties_source_on_frame: bool
    empties_source_entirely: bool
    bbox: tuple
    mask: np.ndarray

    @property
    def headline(self) -> str:
        return (f"frame {self.frame}: move {self.n_voxels} voxels "
                f"from {self.from_id} to {self.to_id}")

    @property
    def warning(self) -> str | None:
        if self.empties_source_entirely:
            return f"accepting removes id {self.from_id} from the movie (no voxels on other frames)"
        if self.empties_source_on_frame:
            return f"accepting removes id {self.from_id} from this frame"
        return None


def load_set(path, expect_base_sha: str | None = None) -> list[Proposal]:
    """Read a proposals directory. Refuses a set built against a different base."""
    path = Path(path)
    index_path = path / "index.json"
    if not index_path.exists():
        raise SystemExit(f"no index.json in {path}")
    idx = json.loads(index_path.read_text())
    if idx.get("schema") not in SUPPORTED:
        raise SystemExit(f"unsupported proposals schema {idx.get('schema')!r}; "
                         f"supported: {sorted(SUPPORTED)}")
    got = idx.get("base_sha256", "")
    if expect_base_sha and got != expect_base_sha:
        raise SystemExit(f"proposal set made for base {got[:16]}, but this store's base is "
                         f"{expect_base_sha[:16]}")

    gen_ev = idx.get("generated_against_events")
    gen_sha = idx.get("generated_against_store_sha256")
    if gen_ev is not None:
        print(f"[proposals] set made against {gen_ev} store events"
              + (f" (sha {str(gen_sha)[:16]})" if gen_sha else "")
              + "; items whose region changed since are refused.")

    out = []
    for rec in idx.get("proposals", []):
        z = np.load(path / f"{rec['item_id']}.npz", allow_pickle=False)
        bbox = tuple(int(v) for v in z["bbox"])
        mask = np.asarray(z["mask"], dtype=bool)
        extents = (bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4])
        if mask.shape != extents:
            raise SystemExit(f"{rec['item_id']}: mask shape {mask.shape} != bbox extents {extents}")
        n = int(mask.sum())
        if n != int(rec["n_voxels"]):
            raise SystemExit(f"{rec['item_id']}: n_voxels {rec['n_voxels']} != mask.sum() {n}")
        out.append(Proposal(
            item_id=rec["item_id"], frame=int(rec["frame"]),
            from_id=int(rec["from_id"]), to_id=int(rec["to_id"]),
            n_voxels=n, reason=rec.get("reason", ""), region_hash=rec["region_hash"],
            empties_source_on_frame=bool(rec.get("empties_source_on_frame", False)),
            empties_source_entirely=bool(rec.get("empties_source_entirely", False)),
            bbox=bbox, mask=mask))
    return out


def region_of(frame_zyx: np.ndarray, bbox) -> np.ndarray:
    z0, z1, y0, y1, x0, x1 = bbox
    return frame_zyx[z0:z1, y0:y1, x0:x1]


def is_stale(frame_zyx: np.ndarray, p: Proposal) -> bool:
    """True when the region changed since the proposal was generated."""
    return hash_array(region_of(frame_zyx, p.bbox)) != p.region_hash


def build_patch(frame_zyx: np.ndarray, p: Proposal):
    """Return (patch, n_moved) for one proposal, or (None, 0) if nothing moves."""
    before_sub = np.ascontiguousarray(region_of(frame_zyx, p.bbox))
    move = p.mask & (before_sub == p.from_id)      # only voxels still owned by from_id
    n_moved = int(move.sum())
    if n_moved == 0:
        return None, 0
    after = before_sub.copy()
    after[move] = p.to_id
    return make_patch(p.frame, p.bbox, frame_zyx, after), n_moved
