"""Mask edits stored as bounding-box patches over a read-only base label volume."""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
import numpy as np


def hash_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@dataclass(frozen=True)
class MaskPatch:
    frame: int
    bbox: tuple            # (z0, z1, y0, y1, x0, x1)
    data: np.ndarray       # new labels for the sub-volume; shape == bbox extents
    before_hash: str
    after_hash: str


def make_patch(frame: int, bbox: tuple, before_volume: np.ndarray,
               after_data: np.ndarray) -> MaskPatch:
    """before_volume is the full ZYX frame before the edit; after_data the new labels in bbox."""
    z0, z1, y0, y1, x0, x1 = bbox
    before_sub = np.ascontiguousarray(before_volume[z0:z1, y0:y1, x0:x1])
    after_data = np.ascontiguousarray(after_data)
    if after_data.shape != before_sub.shape:
        raise ValueError(f"after_data shape {after_data.shape} != bbox {before_sub.shape}")
    return MaskPatch(frame=int(frame), bbox=tuple(int(v) for v in bbox), data=after_data,
                     before_hash=hash_array(before_sub), after_hash=hash_array(after_data))


def apply_patch(volume: np.ndarray, patch: MaskPatch) -> np.ndarray:
    """Apply patch in place to a single-frame ZYX volume; return it."""
    z0, z1, y0, y1, x0, x1 = patch.bbox
    volume[z0:z1, y0:y1, x0:x1] = patch.data
    return volume


def materialize_frame(base_frame: np.ndarray, patches) -> np.ndarray:
    """Apply patches in order to a copy of base_frame."""
    out = np.array(base_frame, copy=True)
    for p in patches:
        apply_patch(out, p)
    return out


def save_patch(path, patch: MaskPatch) -> None:
    np.savez(path, frame=patch.frame, bbox=np.asarray(patch.bbox, dtype=np.int64),
             data=patch.data, before_hash=patch.before_hash, after_hash=patch.after_hash)


def load_patch(path) -> MaskPatch:
    z = np.load(path, allow_pickle=False)
    return MaskPatch(frame=int(z["frame"]), bbox=tuple(int(v) for v in z["bbox"]),
                     data=z["data"], before_hash=str(z["before_hash"]),
                     after_hash=str(z["after_hash"]))
