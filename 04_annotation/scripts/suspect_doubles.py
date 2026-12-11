"""Rank single-seed Cellpose blobs by how likely they are to hold two cells.

Ranking uses the membrane ridge: a bright wall inside the blob along its long axis.
"""
from __future__ import annotations

import numpy as np


def _axis_profile(mask: np.ndarray, membrane: np.ndarray,
                  xy_um: float, z_um: float, nbins: int = 12):
    """Mean membrane intensity along the blob's long axis. (profile, bin_centres_um)."""
    zz, yy, xx = np.nonzero(mask)
    if len(zz) < 30:
        return None, None
    pts = np.column_stack([zz * z_um, yy * xy_um, xx * xy_um]).astype(np.float32)
    pts -= pts.mean(axis=0)
    # principal axis of the blob; for these flat cells it is the in-plane long axis
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    proj = pts @ vt[0]
    lo, hi = proj.min(), proj.max()
    if hi - lo < 1e-6:
        return None, None
    edges = np.linspace(lo, hi, nbins + 1)
    which = np.clip(np.digitize(proj, edges) - 1, 0, nbins - 1)
    vals = membrane[zz, yy, xx].astype(np.float32)
    prof = np.array([vals[which == b].mean() if (which == b).any() else np.nan
                     for b in range(nbins)])
    return prof, 0.5 * (edges[:-1] + edges[1:])


def ridge_score(mask: np.ndarray, membrane: np.ndarray,
                xy_um: float, z_um: float) -> tuple[float, float]:
    """(prominence, 0-1 axial position) of the brightest interior wall; 1 = as bright as the end walls."""
    prof, _ = _axis_profile(mask, membrane, xy_um, z_um)
    if prof is None or np.isnan(prof).all():
        return 0.0, 0.5
    prof = np.where(np.isnan(prof), np.nanmedian(prof), prof)
    n = len(prof)
    edge = max(1, n // 6)
    ends = float(max(prof[:edge].max(), prof[-edge:].max()))     # this cell's own walls
    inner = prof[edge:n - edge]
    if len(inner) < 3:
        return 0.0, 0.5
    floor = float(inner.min())
    peak_i = int(np.argmax(inner))
    peak = float(inner[peak_i])
    denom = max(ends - floor, 1e-6)
    return float((peak - floor) / denom), float((peak_i + edge + 0.5) / n)


def score_blob(mask: np.ndarray, membrane: np.ndarray, xy_um: float, z_um: float) -> dict:
    """{ridge, ridge_at} of one blob (see ridge_score)."""
    ridge, at = ridge_score(mask, membrane, xy_um, z_um)
    return dict(ridge=ridge, ridge_at=at)


def rank_cells(records: list[dict], min_ridge: float = 1.0) -> list[dict]:
    """One row per cell (tid) at its strongest frame, ridge >= min_ridge, strongest first."""
    best: dict[int, dict] = {}
    for r in records:
        tid = int(r.get("tid", -1))
        if tid < 0:
            continue
        if tid not in best or r.get("ridge", 0.0) > best[tid].get("ridge", 0.0):
            best[tid] = r
    return sorted([r for r in best.values() if r.get("ridge", 0.0) >= min_ridge],
                  key=lambda r: -r.get("ridge", 0.0))
