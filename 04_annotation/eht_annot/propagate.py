"""Propagate a cell's mask between frames by maximum voxel overlap, and fill Z gaps in painted masks."""
import numpy as np


def overlap_label(labels_next_zyx: np.ndarray, prev_mask_zyx: np.ndarray) -> tuple:
    """Return (label, overlap_voxels) of the label with most overlap with prev_mask, or (0, 0)."""
    if not prev_mask_zyx.any():
        return (0, 0)

    overlapping = labels_next_zyx[prev_mask_zyx]
    overlapping = overlapping[overlapping > 0]
    if overlapping.size == 0:
        return (0, 0)

    counts = np.bincount(overlapping)
    label = int(np.argmax(counts[1:]) + 1)
    overlap_voxels = int(counts[label])
    return (label, overlap_voxels)


def propagate_mask(labels_next_zyx: np.ndarray, prev_mask_zyx: np.ndarray) -> np.ndarray:
    """Return the next-frame mask of the max-overlap label (empty if no overlap)."""
    label, _ = overlap_label(labels_next_zyx, prev_mask_zyx)
    if label == 0:
        return np.zeros(labels_next_zyx.shape, dtype=bool)
    return labels_next_zyx == label


def interpolate_z_between_anchors(painted_zyx: np.ndarray) -> np.ndarray:
    """Fill Z gaps between painted slices by shape-based interpolation (Raya & Udupa 1990).

    Painted slices are kept as is; nothing is added outside the outermost painted slices."""
    painted = np.asarray(painted_zyx, bool)
    out = painted.copy()
    anchors = [z for z in range(painted.shape[0]) if painted[z].any()]
    if len(anchors) < 2:
        return out
    import scipy.ndimage as ndi

    def _sdt(m):  # positive inside, negative outside
        return ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)

    for z0, z1 in zip(anchors, anchors[1:]):
        if z1 - z0 <= 1:
            continue
        s0, s1 = _sdt(painted[z0]), _sdt(painted[z1])
        for z in range(z0 + 1, z1):
            t = (z - z0) / (z1 - z0)
            out[z] = ((1.0 - t) * s0 + t * s1) >= 0.0
    return out


def propagate_split(labels_at, a_mask_zyx, b_mask_zyx, f0, T, scale):
    """Carry a split of one cell into parts A and B forward from frame f0.

    At each later frame the labels under A|B are divided by nearest distance to the previous parts.
    labels_at(f) returns a ZYX label array; scale is the (z, y, x) voxel size; T is the frame count.
    Returns {frame: (a_mask, b_mask)}.
    """
    import scipy.ndimage as ndi
    A = np.asarray(a_mask_zyx, bool)
    B = np.asarray(b_mask_zyx, bool)
    out = {f0: (A, B)}
    for f in range(f0 + 1, T):
        cur = np.asarray(labels_at(f))
        labs = [int(v) for v in np.unique(cur[A | B]) if v]
        if not labs:
            break
        region = np.isin(cur, labs)
        if not region.any():
            break
        if A.any() and B.any():
            dA = ndi.distance_transform_edt(~A, sampling=scale)
            dB = ndi.distance_transform_edt(~B, sampling=scale)
            a_f = region & (dA <= dB)
            b_f = region & (dB < dA)
        elif A.any():
            a_f, b_f = region, np.zeros_like(region)
        else:
            a_f, b_f = np.zeros_like(region), region
        if not (a_f.any() or b_f.any()):
            break
        out[f] = (a_f, b_f)
        A, B = a_f, b_f
    return out
