"""Link per-frame cell masks over time by Hungarian matching on IoU, with a centroid fallback."""
from __future__ import annotations
from collections import deque
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from iou_matching import compute_overlap_matrix


def _centroid_and_volume(mask: np.ndarray, label: int) -> tuple[float, float, float, int]:
    coords = np.argwhere(mask == label)
    if len(coords) == 0:
        return (0.0, 0.0, 0.0, 0)
    z, y, x = coords.mean(axis=0)
    return (float(z), float(y), float(x), int(len(coords)))


def _frame_centroids(frame: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """(N, 3) z, y, x centroids of `labels` in `frame`."""
    if labels.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    out = np.zeros((len(labels), 3), dtype=np.float64)
    for i, lab in enumerate(labels):
        coords = np.argwhere(frame == int(lab))
        if coords.size:
            out[i] = coords.mean(axis=0)
    return out


INF = 1e9  # finite: linear_sum_assignment rejects inf


def _hungarian_against_past(
    frame_prev: np.ndarray,
    frame_t: np.ndarray,
    prev_label_to_cellid: dict[int, int],
    claimed_cellids: set[int],
    unmapped_curr: set[int],
    iou_threshold: float,
    max_centroid_dist_xy: float,
    max_centroid_dist_z: float,
) -> dict[int, int]:
    """Match unclaimed past tracks to unmapped current labels; returns {curr_label: cell_id}."""
    O, prev_labels_raw, cur_labels_raw, prev_sizes, cur_sizes = compute_overlap_matrix(
        frame_prev, frame_t
    )
    n_prev, n_cur = len(prev_labels_raw), len(cur_labels_raw)
    if n_prev == 0 or n_cur == 0:
        return {}

    active_prev_idx = [i for i, lab in enumerate(prev_labels_raw)
                     if int(lab) in prev_label_to_cellid
                     and prev_label_to_cellid[int(lab)] not in claimed_cellids]
    active_cur_idx = [j for j, lab in enumerate(cur_labels_raw)
                     if int(lab) in unmapped_curr]
    if not active_prev_idx or not active_cur_idx:
        return {}
    active_prev_idx = np.asarray(active_prev_idx, dtype=int)
    active_cur_idx = np.asarray(active_cur_idx, dtype=int)

    iou = np.where(
        (prev_sizes[:, None] + cur_sizes[None, :] - O) > 0,
        O / np.maximum(prev_sizes[:, None] + cur_sizes[None, :] - O, 1),
        0.0,
    )
    sub_iou = iou[np.ix_(active_prev_idx, active_cur_idx)]

    prev_c = _frame_centroids(frame_prev, prev_labels_raw[active_prev_idx])
    cur_c = _frame_centroids(frame_t, cur_labels_raw[active_cur_idx])

    # cost 1 - IoU above the IoU threshold, else 1 + scaled XY distance when the centroids are close
    cost = np.full(sub_iou.shape, INF, dtype=np.float64)
    iou_pos = sub_iou > iou_threshold
    cost[iou_pos] = 1.0 - sub_iou[iou_pos]
    zero = ~iou_pos
    if zero.any():
        dz = np.abs(prev_c[:, 0:1] - cur_c[None, :, 0])
        dxy = np.sqrt(
            (prev_c[:, 1:2] - cur_c[None, :, 1]) ** 2
            + (prev_c[:, 2:3] - cur_c[None, :, 2]) ** 2
        )
        near = (dxy <= max_centroid_dist_xy) & (dz <= max_centroid_dist_z) & zero
        cost[near] = 1.0 + (dxy[near] / max_centroid_dist_xy)

    if not np.isfinite(cost.min()) or cost.min() >= INF:
        return {}

    rows_idx, cols_idx = linear_sum_assignment(cost)
    new_pairings: dict[int, int] = {}
    for ri, ci in zip(rows_idx, cols_idx):
        if cost[ri, ci] < INF:
            prev_lab = int(prev_labels_raw[active_prev_idx[ri]])
            cur_lab = int(cur_labels_raw[active_cur_idx[ci]])
            new_pairings[cur_lab] = prev_label_to_cellid[prev_lab]
    return new_pairings


def track_masks(
    stack: np.ndarray,
    *,
    iou_threshold: float,
    max_centroid_dist_xy: float,
    max_centroid_dist_z: float,
    max_frame_gap: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Track a TZYX mask stack; returns (relabeled uint32 stack, tracks DataFrame).

    A pair links on IoU > iou_threshold, otherwise only if its centroids are within max_centroid_dist_xy
    (px) and max_centroid_dist_z (planes); an unmatched label is compared with up to max_frame_gap earlier frames.
    """
    assert stack.ndim == 4, f"stack must be TZYX, got {stack.shape}"
    assert max_frame_gap >= 1, f"max_frame_gap must be >= 1, got {max_frame_gap}"
    T = stack.shape[0]

    relabeled = np.zeros(stack.shape, dtype=np.uint32)
    rows: list[dict] = []
    next_cell_id = 1
    history: deque[dict] = deque(maxlen=max_frame_gap)

    for t in range(T):
        frame_t = stack[t]
        labels_t = np.unique(frame_t)
        labels_t = labels_t[labels_t > 0]

        cur_map: dict[int, int] = {}

        if not history:
            for lab in labels_t:
                lab = int(lab)
                cur_map[lab] = next_cell_id
                next_cell_id += 1
        else:
            unmapped_curr = set(int(l) for l in labels_t)
            claimed_cellids: set[int] = set()
            for entry in reversed(history):  # most recent first
                if not unmapped_curr:
                    break
                pairings = _hungarian_against_past(
                    entry["frame"], frame_t, entry["map"],
                    claimed_cellids, unmapped_curr,
                    iou_threshold, max_centroid_dist_xy, max_centroid_dist_z,
                )
                for cur_lab, cid in pairings.items():
                    cur_map[cur_lab] = cid
                    claimed_cellids.add(cid)
                    unmapped_curr.discard(cur_lab)
            # unmatched -> new cell_id
            for lab in labels_t:
                lab = int(lab)
                if lab not in cur_map:
                    cur_map[lab] = next_cell_id
                    next_cell_id += 1

        for lab in labels_t:
            lab = int(lab)
            cid = cur_map[lab]
            relabeled[t][frame_t == lab] = cid
            z, y, x, v = _centroid_and_volume(frame_t, lab)
            rows.append({"cell_id": cid, "t": t, "parent_id": None,
                         "z": z, "y": y, "x": x, "volume_vox": v})

        # push empty frames too, so the window counts frames
        history.append({"frame": frame_t, "map": cur_map})

    tracks = pd.DataFrame(rows, columns=["cell_id", "t", "parent_id",
                                          "z", "y", "x", "volume_vox"])
    return relabeled, tracks
