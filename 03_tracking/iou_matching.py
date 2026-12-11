"""Voxel overlap between the labels of two label arrays."""
from __future__ import annotations
import numpy as np


def compute_overlap_matrix(a: np.ndarray, b: np.ndarray):
    """Voxel overlaps O[i, j] of the nonzero labels; returns (O, a_labels, b_labels, a_sizes, b_sizes)."""
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    a_labels = np.unique(a)
    a_labels = a_labels[a_labels > 0]
    b_labels = np.unique(b)
    b_labels = b_labels[b_labels > 0]
    Na, Nb = len(a_labels), len(b_labels)

    a_sizes = np.array([int((a == v).sum()) for v in a_labels], dtype=np.int64)
    b_sizes = np.array([int((b == v).sum()) for v in b_labels], dtype=np.int64)

    O = np.zeros((Na, Nb), dtype=np.int64)
    if Na == 0 or Nb == 0:
        return O, a_labels, b_labels, a_sizes, b_sizes

    mask = (a > 0) & (b > 0)
    if mask.any():
        af = a[mask]
        bf = b[mask]
        ai = np.searchsorted(a_labels, af)
        bi = np.searchsorted(b_labels, bf)
        np.add.at(O, (ai, bi), 1)
    return O, a_labels, b_labels, a_sizes, b_sizes
