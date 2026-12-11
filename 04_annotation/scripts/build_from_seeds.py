"""Build a TZYX label movie and a track table from sparse cell-centre seed clicks.

Seeds are grouped by their track_id column (or linked by position when it is absent),
interpolated to every frame, and each frame is segmented by marker-controlled watershed on the
membrane.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

try:
    from skimage.segmentation import watershed as _sk_watershed
    _HAVE_SKIMAGE_WS = True
except Exception:
    _sk_watershed = None
    _HAVE_SKIMAGE_WS = False

# Voxel size (um) the functions below fall back on when a caller gives none. The command line
# and the annotator use the movie's manifest_recon.json instead.
XY_UM = 0.2071607
Z_UM = 1.0


# Build settings shared by the CLI and the annotator preview.
BUILD_DEFAULTS: dict[str, object] = {
    "confine_z_cap": True,
    "confine_max_dz": 4,  # slices; -1 = use max_dz
    "multi_seed_extent": True,
    "snap_avoid_claimed": False,
    "protect_division_parent": True,
    "lap_keep_marker_regions": True,
    "user_id_max_gap": 4,  # in checkpoint spacings; -1 = no limit
    "per_blob_watershed": True,
    "max_dz": 3,  # -1 = no cap
    "max_radius_um": 12.0,  # -1 = no cap
    "compactness": 1.0,
    "min_vol_um3": 60.0,
    "snap_um": 2.5,
    "grow_um": 4.0,
    "min_center_sep_um": 4.5,  # not a build_frame_labels keyword
}

# Keys of BUILD_DEFAULTS that build_frame_labels takes as keywords.
_FRAME_BUILD_FLAGS = ("confine_z_cap", "confine_max_dz", "snap_avoid_claimed",
                      "per_blob_watershed",
                      "max_dz", "max_radius_um", "compactness", "min_vol_um3",
                      "snap_um", "grow_um")

# A negative value disables these caps.
_NEGATIVE_DISABLES = ("confine_max_dz", "max_dz", "max_radius_um")


def resolve_voxel_size(xy_um: float | None, z_um: float | None,
                       manifest: Path | None) -> tuple[float, float]:
    """(xy, z) in um: values given win, the others come from a manifest_recon.json."""
    source = "--xy-um/--z-um"
    if xy_um is None or z_um is None:
        if manifest is None or not Path(manifest).is_file():
            raise SystemExit(f"No voxel size: manifest {manifest} not found; give --manifest "
                             f"(reconstructed/<movie>/manifest_recon.json) or --xy-um and --z-um.")
        import json
        m = json.loads(Path(manifest).read_text())
        xy_um = float(m["xy_um"]) if xy_um is None else xy_um
        z_um = float(m["z_um"]) if z_um is None else z_um
        source = str(manifest)
    print(f"[voxel] xy {xy_um} um, z {z_um} um ({source})")
    return float(xy_um), float(z_um)


def frame_build_kwargs(**overrides) -> dict:
    """Keyword arguments for build_frame_labels: BUILD_DEFAULTS plus overrides."""
    unknown = set(overrides) - set(_FRAME_BUILD_FLAGS)
    if unknown:
        raise TypeError(f"frame_build_kwargs() got unexpected keyword(s) {sorted(unknown)}; "
                        f"known: {list(_FRAME_BUILD_FLAGS)}")
    kwargs = {key: BUILD_DEFAULTS[key] for key in _FRAME_BUILD_FLAGS}
    kwargs.update(overrides)
    for key in _NEGATIVE_DISABLES:
        cap = kwargs.get(key)
        if cap is not None and float(cap) < 0:
            kwargs[key] = None
    return kwargs


def link_seeds(points_df: pd.DataFrame, xy_um: float = XY_UM, z_um: float = Z_UM,
               max_link_um: float = 8.0, max_gap: int = 1
               ) -> dict[int, list[tuple[int, int, int, int]]]:
    """Link per-frame seed clicks into tracks by Hungarian assignment, with gap closing.

    max_link_um is the gate (um) per checkpoint step, scaled by the elapsed frames; a track
    may be missed on up to max_gap checkpoints. Returns {track_id: [(t, z, y, x), ...]}.
    """
    scale = np.asarray([z_um, xy_um, xy_um], dtype=float)
    frames = sorted(int(t) for t in pd.unique(points_df["t"]))
    tracks: dict[int, list[tuple[int, int, int, int]]] = {}
    if not frames:
        return tracks
    med_dt = max(1.0, float(np.median(np.diff(frames)))) if len(frames) > 1 else 1.0

    def _rows(frame: int) -> list[tuple[int, int, int]]:
        sub = points_df[points_df["t"] == frame]
        return [(int(r.z), int(r.y), int(r.x)) for r in sub.itertuples(index=False)]

    active: dict[int, tuple[int, int, np.ndarray]] = {}  # tid -> (checkpoint index, frame, zyx)
    next_id = 1
    for zyx in _rows(frames[0]):
        tracks[next_id] = [(frames[0], *zyx)]
        active[next_id] = (0, frames[0], np.asarray(zyx, dtype=float))
        next_id += 1

    for fi, frame in enumerate(frames):
        if fi == 0:
            continue
        new_pts = _rows(frame)
        if not new_pts:
            continue
        new_arr = np.asarray(new_pts, dtype=float)
        elig = [(tid, lf, pos) for tid, (lfi, lf, pos) in active.items()
                if (fi - lfi) <= max_gap + 1]
        matched_new: set[int] = set()
        if elig:
            eids = [e[0] for e in elig]
            epos = np.asarray([e[2] for e in elig], dtype=float)
            gate = max_link_um * np.asarray([max(1.0, (frame - e[1]) / med_dt) for e in elig])
            cost = np.linalg.norm((epos[:, None, :] - new_arr[None, :, :]) * scale, axis=2)
            rows, cols = linear_sum_assignment(np.where(cost <= gate[:, None], cost, 1e6))
            for r, c in zip(rows, cols):
                if cost[r, c] <= gate[r]:
                    tid = eids[r]
                    tracks[tid].append((frame, *new_pts[c]))
                    active[tid] = (fi, frame, new_arr[c])
                    matched_new.add(int(c))
        for c, zyx in enumerate(new_pts):
            if c in matched_new:
                continue
            tracks[next_id] = [(frame, *zyx)]
            active[next_id] = (fi, frame, new_arr[c])
            next_id += 1

    return tracks


def tracks_from_track_id(points_df: pd.DataFrame
                         ) -> dict[int, list[tuple[int, int, int, int]]]:
    """Tracks from the track_id column; same-frame clicks of one id collapse to their centroid."""
    tracks: dict[int, list[tuple[int, int, int, int]]] = {}
    for tid, g in points_df.groupby("track_id"):
        rows = []
        for t, gt in g.groupby("t"):
            z = int(round(float(gt["z"].mean())))
            y = int(round(float(gt["y"].mean())))
            x = int(round(float(gt["x"].mean())))
            rows.append((int(t), z, y, x))
        tracks[int(tid)] = sorted(rows)
    return tracks


def checkpoint_spacing(points_df: pd.DataFrame) -> float:
    """Median spacing (frames) between seeded frames; 1.0 for a single frame."""
    cps = np.unique(np.asarray(points_df["t"], dtype=int))
    if cps.size < 2:
        return 1.0
    return float(np.median(np.diff(cps)))


def split_tracks_on_gaps(tracks: dict[int, list[tuple[int, int, int, int]]],
                         max_gap_frames: float,
                         ) -> tuple[dict[int, list[tuple[int, int, int, int]]],
                                    dict[int, list[tuple[int, int]]]]:
    """Split tracks wherever consecutive anchors are more than max_gap_frames apart.

    The first piece keeps the id, later pieces get new ids. Returns (tracks, splits) with
    splits = {original_id: [(new_id, first_frame), ...]}. max_gap_frames <= 0 disables.
    """
    if max_gap_frames is None or max_gap_frames <= 0 or not tracks:
        return tracks, {}
    next_id = max(int(t) for t in tracks) + 1
    out: dict[int, list[tuple[int, int, int, int]]] = {}
    splits: dict[int, list[tuple[int, int]]] = {}
    for tid in sorted(tracks):
        anchors = sorted(tracks[tid], key=lambda a: a[0])
        piece = [anchors[0]]
        pieces = [piece]
        for prev, cur in zip(anchors, anchors[1:]):
            if (int(cur[0]) - int(prev[0])) > max_gap_frames:
                piece = [cur]
                pieces.append(piece)
            else:
                piece.append(cur)
        out[int(tid)] = pieces[0]
        for extra in pieces[1:]:
            out[next_id] = extra
            splits.setdefault(int(tid), []).append((next_id, int(extra[0][0])))
            next_id += 1
    return out, splits


def parents_from_seeds(points_df: pd.DataFrame) -> dict[int, int]:
    """{track_id: parent_id} from the seeds (0 = none); raises if a track has two parents."""
    if "parent_id" not in points_df.columns:
        return {}
    tidy = points_df[["track_id", "parent_id"]].copy()
    tidy["parent_id"] = tidy["parent_id"].fillna(0).round().astype(int)
    parent_of: dict[int, int] = {}
    for tid, g in tidy.groupby("track_id"):
        seen = sorted({int(p) for p in g["parent_id"] if int(p) != 0})
        if len(seen) > 1:
            raise ValueError(
                f"track {int(tid)} has several parent_ids {seen}; a track has one parent.")
        parent_of[int(tid)] = seen[0] if seen else 0
    return parent_of


def seed_extents_from_track_id(points_df: pd.DataFrame
                               ) -> dict[int, dict[int, list[tuple[int, int, int]]]]:
    """All clicks per track and frame: {track_id: {t: [(z, y, x), ...]}}."""
    extents: dict[int, dict[int, list[tuple[int, int, int]]]] = {}
    for tid, g in points_df.groupby("track_id"):
        per_t: dict[int, list[tuple[int, int, int]]] = {}
        for t, gt in g.groupby("t"):
            per_t[int(t)] = sorted((int(r.z), int(r.y), int(r.x))
                                   for r in gt.itertuples(index=False))
        extents[int(tid)] = per_t
    return extents


def _frame_seed_extents(track_extents: dict[int, list[tuple[int, int, int]]],
                        frame: int) -> list[tuple[int, int, int]]:
    """A track's clicks on one frame if it was clicked more than once there, else []."""
    seeds = (track_extents or {}).get(int(frame))
    if not seeds or len(seeds) < 2:
        return []
    return list(seeds)


def dedupe_seeds(points_df: pd.DataFrame, min_sep_um: float = 4.0,
                 xy_um: float = XY_UM, z_um: float = Z_UM) -> pd.DataFrame:
    """Merge seeds closer than min_sep_um (um) on the same frame."""
    scale = np.asarray([z_um, xy_um, xy_um], dtype=float)
    kept = []
    for f in sorted(int(t) for t in pd.unique(points_df["t"])):
        pts = points_df[points_df["t"] == f][["z", "y", "x"]].to_numpy(dtype=float)
        taken = np.zeros(len(pts), dtype=bool)
        for i in range(len(pts)):
            if taken[i]:
                continue
            kept.append((f, *pts[i].astype(int)))
            taken |= np.linalg.norm((pts - pts[i]) * scale, axis=1) < min_sep_um
    return pd.DataFrame(kept, columns=["t", "z", "y", "x"])


def _merge_close_centers(centers: list[tuple[int, int, int, int]],
                         protected_ids: set[int] | None = None,
                         min_sep_um: float = 4.5,
                         xy_um: float = XY_UM,
                         z_um: float = Z_UM,
                         conditional_protected: dict[int, set[int]] | None = None,
                         ) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int]]]:
    """Merge markers closer than min_sep_um, keeping protected ones (else the lowest id).

    conditional_protected = {track_id: companion ids}: protected only in a group that also
    holds a companion. Returns (kept_centers, [(suppressed_id, kept_id), ...]).
    """
    centers = list(centers)
    protected = {int(i) for i in (protected_ids or set())}
    conditional = {int(k): {int(v) for v in companions}
                   for k, companions in (conditional_protected or {}).items()}
    if len(centers) < 2 or not min_sep_um or min_sep_um <= 0:
        return centers, []

    scale = np.asarray([z_um, xy_um, xy_um], dtype=float)
    xyz = np.asarray([c[1:] for c in centers], dtype=float)
    distance = np.linalg.norm((xyz[:, None, :] - xyz[None, :, :]) * scale, axis=2)
    adjacent = distance < float(min_sep_um)
    np.fill_diagonal(adjacent, False)

    keep_indices: list[int] = []
    suppressed: list[tuple[int, int]] = []
    seen: set[int] = set()
    for start in range(len(centers)):
        if start in seen:
            continue
        component: list[int] = []
        stack = [start]
        seen.add(start)
        while stack:
            i = stack.pop()
            component.append(i)
            for j in np.flatnonzero(adjacent[i]):
                j = int(j)
                if j not in seen:
                    seen.add(j)
                    stack.append(j)

        component.sort()
        component_protected = set(protected)
        if conditional:
            component_ids = {int(centers[i][0]) for i in component}
            component_protected |= {tid for tid, companions in conditional.items()
                                    if tid in component_ids and (companions & component_ids)}
        protected_component = [i for i in component if int(centers[i][0]) in component_protected]
        if protected_component:
            chosen = protected_component
        else:
            chosen = [min(component, key=lambda i: int(centers[i][0]))]
        keep_indices.extend(chosen)

        for i in component:
            if i in chosen:
                continue
            target = min(chosen, key=lambda j: (float(distance[i, j]), int(centers[j][0])))
            suppressed.append((int(centers[i][0]), int(centers[target][0])))

    keep_indices.sort()
    return [centers[i] for i in keep_indices], suppressed


def _has_membrane_support(membrane_zyx: np.ndarray,
                          center: tuple[int, int, int],
                          xy_um: float, z_um: float,
                          inner_um: float = 0.5,
                          outer_um: float = 5.0) -> bool:
    """True if bright membrane lies between inner_um and outer_um of the centre."""
    membrane = np.asarray(membrane_zyx)
    if membrane.size == 0 or float(membrane.max()) <= float(membrane.min()):
        return False

    z, y, x = (int(v) for v in center)
    Z, Y, X = membrane.shape
    rz = max(1, int(np.ceil(outer_um / float(z_um))))
    rxy = max(1, int(np.ceil(outer_um / float(xy_um))))
    z0, z1 = max(0, z - rz), min(Z, z + rz + 1)
    y0, y1 = max(0, y - rxy), min(Y, y + rxy + 1)
    x0, x1 = max(0, x - rxy), min(X, x + rxy + 1)
    zz, yy, xx = np.ogrid[z0 - z:z1 - z, y0 - y:y1 - y, x0 - x:x1 - x]
    distance = np.sqrt((zz * float(z_um)) ** 2
                       + (yy * float(xy_um)) ** 2
                       + (xx * float(xy_um)) ** 2)
    annulus = membrane[z0:z1, y0:y1, x0:x1][
        (distance >= float(inner_um)) & (distance <= float(outer_um))
    ]
    if annulus.size == 0:
        return False
    floor = float(membrane.min())
    high = float(np.percentile(membrane, 90.0))
    bright = (annulus >= high) & (annulus > floor)
    return bool(np.count_nonzero(bright) >= max(1, int(np.ceil(0.01 * annulus.size))))


def _within_seed_extent(global_zyx: tuple[np.ndarray, np.ndarray, np.ndarray],
                        seed_zyx: tuple[int, int, int],
                        xy_um: float, z_um: float,
                        max_dz: int | None,
                        max_radius_um: float | None) -> np.ndarray:
    """Boolean selector for voxels inside one seed's Z and physical-radius caps."""
    zz, yy, xx = global_zyx
    z, y, x = seed_zyx
    keep = np.ones(zz.shape, dtype=bool)
    if max_dz is not None:
        keep &= np.abs(zz - int(z)) <= int(max_dz)
    if max_radius_um is not None:
        distance2 = ((zz - int(z)) * float(z_um)) ** 2
        distance2 += ((yy - int(y)) * float(xy_um)) ** 2
        distance2 += ((xx - int(x)) * float(xy_um)) ** 2
        keep &= distance2 <= float(max_radius_um) ** 2
    return keep


def _closing_keeps_the_array_edge(mask: np.ndarray, structure: np.ndarray) -> np.ndarray:
    """Binary closing that does not erode voxels on the array border."""
    grown = np.pad(mask, 1, mode="constant", constant_values=False)
    closed = ndi.binary_closing(grown, structure=structure, iterations=1)
    return closed[(slice(1, -1),) * mask.ndim]


def _watershed_per_blob(elevation: np.ndarray, markers: np.ndarray, fg: np.ndarray,
                        blobs_zyx: np.ndarray, centers: list[tuple[int, int, int, int]],
                        compactness: float) -> tuple[np.ndarray, set[int]]:
    """Watershed only inside Cellpose blobs that hold two or more cells.

    A blob with one cell's markers goes to that cell whole; seeds outside any blob use a
    watershed on the remaining foreground. Returns (labels, ids of blob-confined cells).
    """
    close_st = ndi.generate_binary_structure(3, 1)
    out = np.zeros(markers.shape, dtype=np.uint32)

    tids_of_blob: dict[int, set[int]] = {}
    blobs_of_tid: dict[int, set[int]] = {}
    for tid, z, y, x in centers:
        if (0 <= z < blobs_zyx.shape[0] and 0 <= y < blobs_zyx.shape[1]
                and 0 <= x < blobs_zyx.shape[2]):
            b = int(blobs_zyx[z, y, x])
            if b > 0:
                tids_of_blob.setdefault(b, set()).add(int(tid))
                blobs_of_tid.setdefault(int(tid), set()).add(b)

    objs = ndi.find_objects(blobs_zyx)
    for b, tids in tids_of_blob.items():
        sl = objs[b - 1] if b - 1 < len(objs) else None
        if sl is None:
            continue
        pad = tuple(slice(max(0, s.start - 2), min(d, s.stop + 2))
                    for s, d in zip(sl, blobs_zyx.shape))
        allowed = _closing_keeps_the_array_edge(blobs_zyx[pad] == b, close_st)
        if not allowed.any():
            continue
        sub_out = out[pad]
        if len(tids) == 1:
            # one cell: it gets the whole blob
            sub_out[allowed & (sub_out == 0)] = np.uint32(next(iter(tids)))
        else:
            # several cells: split them by watershed
            sub_markers = markers[pad].copy()
            sub_markers[~np.isin(sub_markers, sorted(tids))] = 0
            won = _watershed(elevation[pad], sub_markers, allowed, compactness=compactness)
            take = (won > 0) & (sub_out == 0)
            sub_out[take] = won[take]

    # seeds outside any blob: watershed on the remaining foreground
    loose = [c for c in centers if int(c[0]) not in blobs_of_tid]
    if loose:
        rest = fg & (out == 0) & (blobs_zyx == 0)
        loose_markers = markers.copy()
        loose_markers[~np.isin(loose_markers, sorted({int(c[0]) for c in loose}))] = 0
        for tid, z, y, x in loose:
            _stamp_ball(rest, (z, y, x), True, radius=2)
        won = _watershed(elevation, loose_markers, rest, compactness=compactness)
        take = (won > 0) & (out == 0)
        out[take] = won[take]

    return out, set(blobs_of_tid)


def _confine_to_blobs(labels_zyx: np.ndarray,
                      blobs_zyx: np.ndarray,
                      centers: list[tuple[int, int, int, int]]) -> set[int]:
    """Clip each cell to the closed Cellpose blob(s) its seeds sit in; returns the confined ids."""
    close_st = ndi.generate_binary_structure(3, 1)
    seeds_blob: dict[int, set[int]] = {}
    for tid, z, y, x in centers:
        if (0 <= z < blobs_zyx.shape[0] and 0 <= y < blobs_zyx.shape[1]
                and 0 <= x < blobs_zyx.shape[2]):
            b = int(blobs_zyx[z, y, x])
            if b > 0:
                seeds_blob.setdefault(int(tid), set()).add(b)
    confined: set[int] = set()
    objs = ndi.find_objects(labels_zyx)
    for tid, blobs in seeds_blob.items():
        sl = objs[tid - 1] if tid - 1 < len(objs) else None
        if sl is None:
            continue
        confined.add(int(tid))
        pad = tuple(slice(max(0, s.start - 2), min(d, s.stop + 2))
                    for s, d in zip(sl, labels_zyx.shape))
        sub = labels_zyx[pad]
        m = sub == np.uint32(tid)
        if not m.any():
            continue
        allowed = _closing_keeps_the_array_edge(
            np.isin(blobs_zyx[pad], list(blobs)), close_st)
        drop = m & ~allowed
        if drop.any():
            if not (m & allowed).any():
                # keep the unclipped mask rather than delete the cell
                continue
            sub[drop] = 0
    return confined


def _within_any_seed_extent(global_zyx: tuple[np.ndarray, np.ndarray, np.ndarray],
                            seeds: list[tuple[int, int, int]],
                            xy_um: float, z_um: float,
                            max_dz: int | None,
                            max_radius_um: float | None) -> np.ndarray:
    """Union of _within_seed_extent over all seeds of one cell."""
    if not seeds:
        return np.ones(global_zyx[0].shape, dtype=bool)
    keep = np.zeros(global_zyx[0].shape, dtype=bool)
    for seed in seeds:
        keep |= _within_seed_extent(global_zyx, seed, xy_um, z_um,
                                    max_dz, max_radius_um)
    return keep


def _cap_seed_extents(labels_zyx: np.ndarray,
                      seed_of: dict[int, list[tuple[int, int, int]]],
                      xy_um: float, z_um: float,
                      max_dz: int | None,
                      max_radius_um: float | None) -> None:
    """Apply anisotropic per-label extent caps in place, unioned over that cell's seeds."""
    if max_dz is None and max_radius_um is None:
        return
    for tid, seeds in seed_of.items():
        zz, yy, xx = np.where(labels_zyx == np.uint32(tid))
        if zz.size == 0:
            continue
        keep = _within_any_seed_extent((zz, yy, xx), seeds, xy_um, z_um,
                                       max_dz, max_radius_um)
        labels_zyx[zz[~keep], yy[~keep], xx[~keep]] = 0


def _cap_confined_z(labels_zyx: np.ndarray,
                    seed_of: dict[int, list[tuple[int, int, int]]],
                    max_dz: int) -> tuple[int, int]:
    """Clip confined cells to their seed z-range +/- max_dz; returns (cells, voxels) clipped."""
    objs = ndi.find_objects(labels_zyx)
    n_cells = n_vox = 0
    for tid, seeds in seed_of.items():
        sl = objs[tid - 1] if 0 < tid <= len(objs) else None
        if sl is None:
            continue
        zs = [int(s[0]) for s in seeds]
        lo, hi = min(zs) - int(max_dz), max(zs) + int(max_dz)
        sub = labels_zyx[sl]
        m = sub == np.uint32(tid)
        zz = np.arange(sl[0].start, sl[0].stop)
        outside = ((zz < lo) | (zz > hi))[:, None, None] & m
        if not outside.any():
            continue
        if not (m & ~outside).any():
            continue
        sub[outside] = 0
        n_cells += 1
        n_vox += int(outside.sum())
    return n_cells, n_vox


def _absorb_tiny(labels_zyx: np.ndarray,
                 membrane_zyx: np.ndarray,
                 seed_of: dict[int, list[tuple[int, int, int]]],
                 protected_ids: set[int],
                 vox_um3: float,
                 min_vol_um3: float,
                 speck_vol_um3: float,
                 xy_um: float,
                 z_um: float,
                 max_dz: int | None,
                 max_radius_um: float | None) -> None:
    """Clean up labels smaller than min_vol_um3.

    A protected label is removed only below speck_vol_um3 with no membrane support; other
    small labels go to a dominant neighbour (within its extent caps) or are removed.
    """
    ids, cnts = np.unique(labels_zyx[labels_zyx > 0], return_counts=True)
    small = [(int(L), int(c)) for L, c in zip(ids, cnts) if c * vox_um3 < min_vol_um3]
    if not small:
        return
    objs = ndi.find_objects(labels_zyx)
    shape = labels_zyx.shape
    for L, c in small:
        sl = objs[L - 1]
        if sl is None:
            continue
        volume_um3 = c * vox_um3
        if L in protected_ids:
            seeds = seed_of.get(L) or []
            # drop only if no click has membrane support
            if (volume_um3 < speck_vol_um3 and seeds
                    and not any(_has_membrane_support(membrane_zyx, s, xy_um, z_um)
                                for s in seeds)):
                labels_zyx[labels_zyx == np.uint32(L)] = 0
            continue

        sl2 = tuple(slice(max(0, s.start - 2), min(d, s.stop + 2)) for s, d in zip(sl, shape))
        sub = labels_zyx[sl2]
        m = sub == L
        ring = ndi.binary_dilation(m, iterations=1) & ~m
        neigh = sub[ring]
        neigh = neigh[neigh > 0]
        if neigh.size:
            vals, ncnt = np.unique(neigh, return_counts=True)
            if ncnt.max() / neigh.size > 0.5:
                dominant = int(vals[ncnt.argmax()])
                # give the voxels to the neighbour, within its extent caps
                local_zyx = np.where(m)
                global_zyx = tuple(a + s.start for a, s in zip(local_zyx, sl2))
                valid = np.ones(local_zyx[0].shape, dtype=bool)
                if dominant in seed_of:
                    valid = _within_any_seed_extent(global_zyx, seed_of[dominant],
                                                    xy_um, z_um, max_dz, max_radius_um)
                sub[m] = 0
                sub[tuple(a[valid] for a in local_zyx)] = np.uint32(dominant)
                continue
        sub[m] = 0


def interpolate_tracks(tracks: dict[int, list[tuple[int, int, int, int]]],
                       T: int) -> dict[int, list[tuple[int, int, int, int]]]:
    """Interpolate tracks linearly between first and last anchor: {frame: [(track_id, z, y, x)]}."""
    per_frame: dict[int, list[tuple[int, int, int, int]]] = {}
    for tid, anchors in tracks.items():
        anchors = sorted(anchors, key=lambda p: p[0])
        ts = np.asarray([a[0] for a in anchors], dtype=float)
        zs = np.asarray([a[1] for a in anchors], dtype=float)
        ys = np.asarray([a[2] for a in anchors], dtype=float)
        xs = np.asarray([a[3] for a in anchors], dtype=float)
        t0 = int(ts[0])
        t1 = min(int(ts[-1]), T - 1)
        for f in range(t0, t1 + 1):
            z = int(round(float(np.interp(f, ts, zs))))
            y = int(round(float(np.interp(f, ts, ys))))
            x = int(round(float(np.interp(f, ts, xs))))
            per_frame.setdefault(f, []).append((tid, z, y, x))
    return per_frame


class MarkerAssembly(NamedTuple):
    """Per-frame marker inputs derived from one seed table."""
    tracks: dict[int, list[tuple[int, int, int, int]]]  # seeded anchors
    per_frame: dict[int, list[tuple[int, int, int, int]]]  # interpolated, every frame
    anchors_by_frame: dict[int, set[int]]  # ids clicked on each frame
    parent_of: dict[int, int]
    daughter_ids: set[int]
    parent_daughters: dict[int, set[int]]
    seed_extents: dict[int, dict[int, list[tuple[int, int, int]]]] | None
    gap_splits: dict[int, list[tuple[int, int]]]  # {original id: [(new id, first frame)]}


def assemble_markers(seeds: pd.DataFrame, n_frames: int, *,
                     multi_seed_extent: bool,
                     protect_division_parent: bool,
                     user_id_max_gap: float = BUILD_DEFAULTS["user_id_max_gap"],
                     tracks: dict[int, list[tuple[int, int, int, int]]] | None = None,
                     ) -> MarkerAssembly:
    """Tracks, per-frame markers, anchors and lineage from a seed table (or given `tracks`)."""
    has_ids = "track_id" in seeds.columns
    gap_splits: dict[int, list[tuple[int, int]]] = {}
    if tracks is None:
        if not has_ids:
            raise ValueError("assemble_markers: seeds carry no track_id column and no "
                             "explicit `tracks` were given")
        tracks = tracks_from_track_id(seeds)
        # split long gaps before interpolating
        tracks, gap_splits = split_tracks_on_gaps(
            tracks, float(user_id_max_gap) * checkpoint_spacing(seeds)
            if user_id_max_gap is not None and float(user_id_max_gap) > 0 else -1.0)
    per_frame = interpolate_tracks(tracks, int(n_frames))
    anchors_by_frame: dict[int, set[int]] = {}
    for tid, anchors in tracks.items():
        for anchor in anchors:
            anchors_by_frame.setdefault(int(anchor[0]), set()).add(int(tid))
    parent_of = parents_from_seeds(seeds) if has_ids else {}
    # re-point daughters at the split piece covering their first frame
    if gap_splits and parent_of:
        first_anchor = {int(t): int(min(a[0] for a in anchors))
                        for t, anchors in tracks.items()}
        for daughter, parent in list(parent_of.items()):
            if parent == 0 or int(parent) not in gap_splits:
                continue
            born = first_anchor.get(int(daughter))
            if born is None:
                continue
            for new_id, starts_at in gap_splits[int(parent)]:
                if starts_at <= born:
                    parent_of[int(daughter)] = int(new_id)
    daughter_ids = {int(t) for t, p in parent_of.items() if p != 0}
    parent_daughters: dict[int, set[int]] = {}
    if protect_division_parent:
        for tid, p in parent_of.items():
            if p != 0:
                parent_daughters.setdefault(int(p), set()).add(int(tid))
    seed_extents = (seed_extents_from_track_id(seeds)
                    if (multi_seed_extent and has_ids) else None)
    return MarkerAssembly(tracks=tracks, per_frame=per_frame,
                          anchors_by_frame=anchors_by_frame, parent_of=parent_of,
                          daughter_ids=daughter_ids, parent_daughters=parent_daughters,
                          seed_extents=seed_extents, gap_splits=gap_splits)


def _propagate_track_ends(
        tracks: dict[int, list[tuple[int, int, int, int]]],
        preliminary_labels_tzyx: np.ndarray,
        cellpose_tzyx: np.ndarray,
        xy_um: float = XY_UM,
        z_um: float = Z_UM,
        min_overlap: float = 0.10,
        max_step_um: float = 4.0,
        min_volume_um3: float = 60.0,
        max_volume_um3: float = 700.0,
        max_collision: float = 0.0,
        merge_overlap: float = 0.50,
        allow_merges: bool = True,
        ) -> tuple[
            dict[int, list[tuple[int, int, int, int]]],
            dict[int, list[tuple[int, int, int, int]]],
            dict[int, set[int]],
            dict[str, int],
        ]:
    """Extend track ends along overlapping Cellpose objects and optionally join fragments.

    Extension continues while overlap, step size, volume and collision checks pass. With
    allow_merges, a track that runs into a later, non-overlapping track is joined to it.
    Returns (tracks, per_frame, anchors_by_frame, stats).
    """
    preliminary = np.asarray(preliminary_labels_tzyx)
    cellpose = np.asarray(cellpose_tzyx)
    if preliminary.shape != cellpose.shape or preliminary.ndim != 4:
        raise ValueError("preliminary labels and Cellpose must be matching TZYX arrays")
    T = int(preliminary.shape[0])
    source_tracks = {
        int(tid): sorted([tuple(int(v) for v in p) for p in anchors], key=lambda p: p[0])
        for tid, anchors in tracks.items()
    }
    if not source_tracks:
        return {}, {}, {}, {"extensions": 0, "merges": 0}

    voxel_um3 = float(xy_um) * float(xy_um) * float(z_um)
    scale = np.asarray([z_um, xy_um, xy_um], dtype=float)
    claims: dict[tuple[int, int], int] = {}
    aliases: dict[int, int] = {}
    extensions: list[tuple[int, int, int, int, int]] = []

    def _resolve(tid: int) -> int:
        while tid in aliases:
            tid = aliases[tid]
        return tid

    def _candidate(prev_mask: np.ndarray, frame: int,
                   prev_center: tuple[float, float, float], tid: int):
        cp_frame = cellpose[frame]
        overlapping = cp_frame[prev_mask]
        overlapping = overlapping[overlapping > 0]
        if overlapping.size == 0:
            return None
        values, counts = np.unique(overlapping, return_counts=True)
        order = sorted(range(len(values)), key=lambda i: (-int(counts[i]), int(values[i])))
        for i in order:
            cp_label = int(values[i])
            candidate = cp_frame == cp_label
            candidate_voxels = int(candidate.sum())
            if candidate_voxels == 0:
                continue
            overlap_voxels = int(np.count_nonzero(candidate & prev_mask))
            overlap_fraction = overlap_voxels / max(
                1, min(candidate_voxels, int(prev_mask.sum()))
            )
            if overlap_fraction < float(min_overlap):
                continue
            coords = np.argwhere(candidate)
            center_float = coords.mean(axis=0)
            step_um = float(np.linalg.norm(
                (center_float - np.asarray(prev_center, dtype=float)) * scale
            ))
            volume_um3 = candidate_voxels * voxel_um3
            if step_um > float(max_step_um):
                continue
            if not (float(min_volume_um3) <= volume_um3 <= float(max_volume_um3)):
                continue

            occupied = preliminary[frame][candidate]
            occupied = occupied[(occupied > 0) & (occupied != np.uint32(tid))]
            dominant_tid = 0
            dominant_fraction = 0.0
            collision_fraction = 0.0
            if occupied.size:
                occupied_ids, occupied_counts = np.unique(occupied, return_counts=True)
                j = int(np.argmax(occupied_counts))
                dominant_tid = int(occupied_ids[j])
                dominant_fraction = int(occupied_counts[j]) / candidate_voxels
                collision_fraction = occupied.size / candidate_voxels
            center = tuple(int(v) for v in np.rint(center_float))
            return {
                "mask": candidate,
                "center": center,
                "cp_label": cp_label,
                "collision": float(collision_fraction),
                "dominant_tid": dominant_tid,
                "dominant_fraction": float(dominant_fraction),
            }
        return None

    # forward: extend ends and join fragments
    for tid in sorted(source_tracks):
        if tid in aliases:
            continue
        anchors = source_tracks[tid]
        edge_frame = int(anchors[-1][0])
        prev_mask = preliminary[edge_frame] == np.uint32(tid)
        if not prev_mask.any():
            continue
        prev_center = tuple(float(v) for v in anchors[-1][1:])
        for frame in range(edge_frame + 1, T):
            got = _candidate(prev_mask, frame, prev_center, tid)
            if got is None:
                break
            if got["collision"] > float(max_collision):
                target = int(got["dominant_tid"])
                target_anchors = source_tracks.get(target)
                if (allow_merges
                        and target_anchors
                        and got["dominant_fraction"] >= float(merge_overlap)
                        and edge_frame < int(target_anchors[0][0])
                        and target not in aliases):
                    aliases[target] = tid
                break
            claim = (frame, int(got["cp_label"]))
            if claim in claims:
                break
            claims[claim] = tid
            center = got["center"]
            extensions.append((tid, frame, *center))
            prev_mask = got["mask"]
            prev_center = tuple(float(v) for v in center)

    # backward: extend starts only
    for tid in sorted(source_tracks):
        if tid in aliases:
            continue
        anchors = source_tracks[tid]
        edge_frame = int(anchors[0][0])
        prev_mask = preliminary[edge_frame] == np.uint32(tid)
        if not prev_mask.any():
            continue
        prev_center = tuple(float(v) for v in anchors[0][1:])
        for frame in range(edge_frame - 1, -1, -1):
            got = _candidate(prev_mask, frame, prev_center, tid)
            if got is None or got["collision"] > float(max_collision):
                break
            claim = (frame, int(got["cp_label"]))
            if claim in claims:
                break
            claims[claim] = tid
            center = got["center"]
            extensions.append((tid, frame, *center))
            prev_mask = got["mask"]
            prev_center = tuple(float(v) for v in center)

    merged_tracks: dict[int, list[tuple[int, int, int, int]]] = {}
    for tid, anchors in source_tracks.items():
        root = _resolve(tid)
        merged_tracks.setdefault(root, []).extend(anchors)
    for tid in merged_tracks:
        merged_tracks[tid] = sorted(set(merged_tracks[tid]), key=lambda p: p[0])

    per_frame = interpolate_tracks(merged_tracks, T)
    for tid, frame, z, y, x in extensions:
        root = _resolve(tid)
        existing = [p for p in per_frame.get(frame, []) if int(p[0]) != root]
        existing.append((root, int(z), int(y), int(x)))
        per_frame[frame] = sorted(existing, key=lambda p: int(p[0]))

    anchors_by_frame: dict[int, set[int]] = {}
    for tid, anchors in merged_tracks.items():
        for anchor in anchors:
            anchors_by_frame.setdefault(int(anchor[0]), set()).add(int(tid))
    stats = {"extensions": len(extensions), "merges": len(aliases)}
    return merged_tracks, per_frame, anchors_by_frame, stats


def _stamp_ball(vol: np.ndarray, center: tuple[int, int, int], value,
                radius: int) -> None:
    """OR/write a voxel ball of `radius` (voxel units) around center into vol."""
    z, y, x = center
    Z, Y, X = vol.shape
    z = int(np.clip(z, 0, Z - 1))
    y = int(np.clip(y, 0, Y - 1))
    x = int(np.clip(x, 0, X - 1))
    z0, z1 = max(0, z - radius), min(Z, z + radius + 1)
    y0, y1 = max(0, y - radius), min(Y, y + radius + 1)
    x0, x1 = max(0, x - radius), min(X, x + radius + 1)
    zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
    ball = (zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2 <= radius * radius
    sub = vol[z0:z1, y0:y1, x0:x1]
    sub[ball] = value


def _threshold_tissue(membrane_zyx: np.ndarray) -> np.ndarray:
    """Foreground from an Otsu threshold of the membrane, closed and hole-filled."""
    m = membrane_zyx.astype(np.float32)
    vmax = float(m.max())
    if vmax <= 0:
        return np.zeros(membrane_zyx.shape, dtype=bool)
    try:
        from skimage.filters import threshold_otsu
        thr = float(threshold_otsu(m))
    except Exception:
        thr = vmax * 0.5
    walls = m > thr
    closed = ndi.binary_closing(walls, iterations=2)
    filled = ndi.binary_fill_holes(closed)
    return np.asarray(filled | walls, dtype=bool)


def _watershed(elevation: np.ndarray, markers: np.ndarray,
               mask: np.ndarray, compactness: float = 0.0) -> np.ndarray:
    """Marker-controlled watershed; prefer skimage, else a scipy IFT fallback."""
    if _HAVE_SKIMAGE_WS:
        return _sk_watershed(elevation, markers=markers, mask=mask,
                             compactness=max(0.0, float(compactness))).astype(np.uint32)
    # watershed_ift has no mask argument: mark voxels outside the mask with -1
    e = elevation.astype(np.float64)
    e -= e.min()
    if e.max() > 0:
        e /= e.max()
    e16 = (e * 65535.0).astype(np.uint16)
    mk = markers.astype(np.int32).copy()
    mk[~mask.astype(bool)] = -1
    out = ndi.watershed_ift(e16, mk)
    out[out < 0] = 0
    return out.astype(np.uint32)


def _grow_into(fg: np.ndarray, membrane_zyx: np.ndarray, z: int, y: int, x: int,
               xy_um: float, z_um: float, grow_um: float) -> None:
    """Grow a region from the seed through dark voxels within grow_um and OR it into fg."""
    Z, Y, X = membrane_zyx.shape
    rz = int(np.ceil(grow_um / z_um)); rxy = int(np.ceil(grow_um / xy_um))
    z0, z1 = max(0, z - rz), min(Z, z + rz + 1)
    y0, y1 = max(0, y - rxy), min(Y, y + rxy + 1)
    x0, x1 = max(0, x - rxy), min(X, x + rxy + 1)
    box = membrane_zyx[z0:z1, y0:y1, x0:x1].astype(np.float32)
    zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
    ball = ((zz - z) * z_um) ** 2 + ((yy - y) * xy_um) ** 2 + ((xx - x) * xy_um) ** 2 <= grow_um ** 2
    if not ball.any():
        return
    thr = max(15.0, float(np.percentile(box[ball], 70)))
    dark = (box <= thr) & ball
    lbl, _ = ndi.label(dark)
    seed_lbl = int(lbl[z - z0, y - y0, x - x0])
    if seed_lbl > 0:
        fg[z0:z1, y0:y1, x0:x1] |= (lbl == seed_lbl)


def _nearest_fg_voxel(cp_fg, blobs_zyx, claimed, z, y, x, sz, sxy, xy_um, z_um, snap_um):
    """Nearest foreground voxel within snap_um outside claimed blobs: (distance_um, zyx) or None."""
    Z, Y, X = cp_fg.shape
    z0, z1 = max(0, z - sz), min(Z, z + sz + 1)
    y0, y1 = max(0, y - sxy), min(Y, y + sxy + 1)
    x0, x1 = max(0, x - sxy), min(X, x + sxy + 1)
    box = cp_fg[z0:z1, y0:y1, x0:x1]
    if claimed:
        box = box & ~np.isin(blobs_zyx[z0:z1, y0:y1, x0:x1], sorted(claimed))
    if not box.any():
        return None
    zz, yy, xx = np.nonzero(box)
    d = np.sqrt(((zz + z0 - z) * z_um) ** 2 + ((yy + y0 - y) * xy_um) ** 2
                + ((xx + x0 - x) * xy_um) ** 2)
    j = int(d.argmin())
    if d[j] > snap_um:
        return None
    return float(d[j]), (int(zz[j] + z0), int(yy[j] + y0), int(xx[j] + x0))


def _snap_avoiding_claimed(centers, cp_fg, blobs_zyx, membrane_zyx, xy_um, z_um,
                           snap_um, grow_um, add, stats):
    """_snap_and_grow variant that never snaps into a blob already holding a marker."""
    sz = int(np.ceil(snap_um / z_um)); sxy = int(np.ceil(snap_um / xy_um))
    pos = [(int(z), int(y), int(x)) for _tid, z, y, x in centers]
    claimed: set[int] = set()
    off: list[int] = []
    for i, (z, y, x) in enumerate(pos):
        if cp_fg[z, y, x]:  # on foreground: claims its blob first
            b = int(blobs_zyx[z, y, x])
            if b > 0:
                claimed.add(b)
        else:
            off.append(i)

    def nearest(i, claimed_now):
        return _nearest_fg_voxel(cp_fg, blobs_zyx, claimed_now, *pos[i], sz, sxy,
                                 xy_um, z_um, snap_um)

    # process off-foreground markers by increasing snap distance
    ranked = []
    for i in off:
        got = nearest(i, claimed)
        ranked.append((got[0] if got is not None else float("inf"), i))
    ranked.sort()
    counts = {"snap_off": len(off), "snap_snapped": 0, "snap_refused": 0,
              "snap_redirected": 0, "snap_grown": 0}
    for _d, i in ranked:
        z, y, x = pos[i]
        unrestricted = nearest(i, set())  # unrestricted snap, for the counts
        refused = unrestricted is not None and int(blobs_zyx[unrestricted[1]]) in claimed
        got = nearest(i, claimed)
        if got is not None:
            pos[i] = got[1]
            b = int(blobs_zyx[got[1]])
            if b > 0:
                claimed.add(b)
            counts["snap_snapped"] += 1
            if refused:
                counts["snap_refused"] += 1
                counts["snap_redirected"] += 1
        else:  # no unclaimed blob in reach: grow instead
            if refused:
                counts["snap_refused"] += 1
                counts["snap_grown"] += 1
            if grow_um > 0:
                _grow_into(add, membrane_zyx, z, y, x, xy_um, z_um, grow_um)
    if stats is not None:
        for k, v in counts.items():
            stats[k] = stats.get(k, 0) + v
    return [(c[0], *pos[i]) for i, c in enumerate(centers)], add


def _snap_and_grow(centers, cp_fg, membrane_zyx, xy_um, z_um, snap_um, grow_um,
                   blobs_zyx=None, avoid_claimed=False, stats=None):
    """Snap off-foreground centres onto Cellpose within snap_um; otherwise grow a region.

    Returns (centres, foreground additions). avoid_claimed skips blobs that
    already hold a marker.
    """
    Z, Y, X = membrane_zyx.shape
    add = np.zeros((Z, Y, X), dtype=bool)
    snapped = []
    have_cp = cp_fg is not None and cp_fg.any()
    if avoid_claimed and have_cp and blobs_zyx is not None:
        return _snap_avoiding_claimed(centers, cp_fg, np.asarray(blobs_zyx), membrane_zyx,
                                      xy_um, z_um, snap_um, grow_um, add, stats)
    sz = int(np.ceil(snap_um / z_um)); sxy = int(np.ceil(snap_um / xy_um))
    for tid, z, y, x in centers:
        z, y, x = int(z), int(y), int(x)
        if have_cp and not cp_fg[z, y, x]:
            z0, z1 = max(0, z - sz), min(Z, z + sz + 1)
            y0, y1 = max(0, y - sxy), min(Y, y + sxy + 1)
            x0, x1 = max(0, x - sxy), min(X, x + sxy + 1)
            box = cp_fg[z0:z1, y0:y1, x0:x1]
            snapped_here = False
            if box.any():
                zz, yy, xx = np.nonzero(box)
                d = np.sqrt(((zz + z0 - z) * z_um) ** 2 + ((yy + y0 - y) * xy_um) ** 2
                            + ((xx + x0 - x) * xy_um) ** 2)
                j = int(d.argmin())
                if d[j] <= snap_um:  # near miss: snap into Cellpose
                    z, y, x = int(zz[j] + z0), int(yy[j] + y0), int(xx[j] + x0)
                    snapped_here = True
            if not snapped_here and grow_um > 0:  # real miss: grow
                _grow_into(add, membrane_zyx, z, y, x, xy_um, z_um, grow_um)
        snapped.append((tid, z, y, x))
    return snapped, add


def build_frame_labels(membrane_zyx: np.ndarray,
                       centers: list[tuple[int, int, int, int]],
                       foreground_zyx: np.ndarray | None = None,
                       xy_um: float = XY_UM, z_um: float = Z_UM,
                       smooth_sigma: float = 1.0,
                       marker_radius: int = 1,
                       fg_ball_radius: int = 2,
                       dilate_fg: bool = True,
                       max_dz: int | None = 3,
                       min_vol_um3: float = 60.0,
                       speck_vol_um3: float = 15.0,
                       max_radius_um: float | None = 12.0,
                       compactness: float = 1.0,
                       protected_ids: set[int] | None = None,
                       snap_um: float = 2.5,
                       grow_um: float = 4.0,
                       blobs_zyx: np.ndarray | None = None,
                       confine_to_blob: bool = True,
                       extra_seeds: dict[int, list[tuple[int, int, int]]] | None = None,
                       confine_z_cap: bool = False,
                       confine_max_dz: int | None = None,
                       snap_avoid_claimed: bool = False,
                       per_blob_watershed: bool = False,
                       stats: dict | None = None) -> np.ndarray:
    """Marker-controlled watershed of one frame; each region gets its seed's track_id.

    centers: [(track_id, z, y, x), ...]. blobs_zyx: Cellpose labels, used to confine cells.
    max_dz (slices) and max_radius_um cap each mask around its seeds; None disables.
    extra_seeds: {track_id: [(z, y, x), ...]} further clicks whose extents are unioned.
    protected_ids are never removed for size alone (None = all centers).
    """
    shape = membrane_zyx.shape
    cp_fg = np.asarray(foreground_zyx).astype(bool) if foreground_zyx is not None else None
    fg_add = None
    if snap_um and snap_um > 0 and cp_fg is not None:
        centers, fg_add = _snap_and_grow(centers, cp_fg, membrane_zyx, xy_um, z_um, snap_um, grow_um,
                                         blobs_zyx=blobs_zyx, avoid_claimed=snap_avoid_claimed,
                                         stats=stats)
    if stats is not None:
        stats["centers"] = [tuple(int(v) for v in c) for c in centers]

    markers = np.zeros(shape, dtype=np.uint32)
    for tid, z, y, x in centers:
        _stamp_ball(markers, (z, y, x), np.uint32(tid), radius=marker_radius)

    if cp_fg is not None:
        fg = ndi.binary_dilation(cp_fg, iterations=1) if dilate_fg else cp_fg.copy()
    else:
        fg = _threshold_tissue(membrane_zyx)
    if fg_add is not None:
        fg |= fg_add

    # make sure every marker lies inside the foreground
    for tid, z, y, x in centers:
        _stamp_ball(fg, (z, y, x), True, radius=fg_ball_radius)

    elevation = ndi.gaussian_filter(membrane_zyx.astype(np.float32), sigma=smooth_sigma)

    # confine cells to their Cellpose blobs before the caps and cleanup
    confined: set[int] = set()
    if per_blob_watershed and blobs_zyx is not None:
        out, confined = _watershed_per_blob(elevation, markers, fg, np.asarray(blobs_zyx),
                                            centers, compactness)
    else:
        out = _watershed(elevation, markers, fg, compactness=compactness)
        if confine_to_blob and blobs_zyx is not None:
            confined = _confine_to_blobs(out, np.asarray(blobs_zyx), centers)

    # all seeds of each cell on this frame
    seed_of: dict[int, list[tuple[int, int, int]]] = {}
    for t, z, y, x in centers:
        seed_of.setdefault(int(t), []).append((int(z), int(y), int(x)))
    # extra clicks join the cell's seeds, so its extent is their union
    n_widened = 0
    if extra_seeds:
        for t, extra in extra_seeds.items():
            seeds = seed_of.get(int(t))
            if seeds is None:  # merged away
                continue
            marker_zs = [s[0] for s in seeds]
            for s in extra:
                s = (int(s[0]), int(s[1]), int(s[2]))
                if s not in seeds:
                    seeds.append(s)
            zs = [s[0] for s in seeds]
            if min(zs) < min(marker_zs) or max(zs) > max(marker_zs):
                n_widened += 1
    protected = (set(seed_of) if protected_ids is None
                 else {int(i) for i in protected_ids if int(i) in seed_of})
    # extent caps only for cells not confined to a blob
    _cap_seed_extents(out, {k: v for k, v in seed_of.items() if k not in confined},
                      float(xy_um), float(z_um), max_dz, max_radius_um)
    # confined cells get a z cap around their seed z-range
    n_zcap = n_zvox = 0
    z_cap = max_dz if confine_max_dz is None else int(confine_max_dz)
    if confine_z_cap and z_cap is not None and confined:
        n_zcap, n_zvox = _cap_confined_z(
            out, {k: v for k, v in seed_of.items() if k in confined}, int(z_cap))
    if stats is not None:
        for key, n in (("extent_widened", n_widened), ("confine_z_clipped", n_zcap),
                       ("confine_z_voxels", n_zvox)):
            stats[key] = stats.get(key, 0) + n

    # per label: an XY opening removes thin slivers; keep the components holding a seed
    xy_open = np.zeros((1, 3, 3), bool)
    xy_open[0] = ndi.generate_binary_structure(2, 1)
    conn = ndi.generate_binary_structure(3, 1)
    objs = ndi.find_objects(out)
    for tid in np.unique(out[out > 0]):
        sl = objs[int(tid) - 1]
        if sl is None:
            continue
        sub = out[sl]
        m = sub == tid
        mo = ndi.binary_opening(m, structure=xy_open)
        if mo.any():
            cc, n = ndi.label(mo, structure=conn)
            if n > 1:
                hit = set()
                for sz, sy, sx in seed_of.get(int(tid), []):
                    rz, ry, rx = sz - sl[0].start, sy - sl[1].start, sx - sl[2].start
                    if 0 <= rz < cc.shape[0] and 0 <= ry < cc.shape[1] and 0 <= rx < cc.shape[2]:
                        lbl = int(cc[rz, ry, rx])
                        if lbl > 0:
                            hit.add(lbl)
                if not hit:
                    hit = {int(np.bincount(cc.ravel())[1:].argmax() + 1)}
                mo = np.isin(cc, list(hit))
        else:
            mo = m  # opening removed everything: keep as is
        sub[m & ~mo] = 0

    if min_vol_um3 and min_vol_um3 > 0:
        _absorb_tiny(
            out,
            membrane_zyx,
            seed_of,
            protected,
            float(xy_um) * float(xy_um) * float(z_um),
            min_vol_um3,
            speck_vol_um3,
            float(xy_um),
            float(z_um),
            max_dz,
            max_radius_um,
        )
    return out


def _build_one_frame(
        membrane_zyx: np.ndarray,
        cellpose_zyx: np.ndarray | None,
        dense_centers: list[tuple[int, int, int, int]],
        *,
        frame: int,
        anchor_ids: set[int] | None = None,
        always_protected: set[int] | None = None,
        parent_daughters: dict[int, set[int]] | None = None,
        seed_extents: dict[int, dict[int, list[tuple[int, int, int]]]] | None = None,
        foreground_zyx: np.ndarray | None = None,
        xy_um: float = XY_UM,
        z_um: float = Z_UM,
        max_dz: int | None = 3,
        max_radius_um: float | None = 12.0,
        compactness: float = 1.0,
        min_vol_um3: float = 60.0,
        min_center_sep_um: float = 4.5,
        snap_um: float = 2.5,
        grow_um: float = 4.0,
        confine_z_cap: bool = False,
        confine_max_dz: int | None = None,
        snap_avoid_claimed: bool = False,
        per_blob_watershed: bool = False,
        ) -> tuple[np.ndarray, int, int, int, int, int, dict]:
    """Centre-merge and watershed one frame.

    Returns (labels, n_dense, n_markers, n_labels, n_suppressed, parent_acted, stats).
    """
    anchor_ids = {int(i) for i in (anchor_ids or set())}
    always_protected = {int(i) for i in (always_protected or set())}
    parent_daughters = {int(p): {int(d) for d in daughters}
                        for p, daughters in (parent_daughters or {}).items()}
    anchor_protected = anchor_ids | always_protected
    centers, suppressed = _merge_close_centers(
        list(dense_centers),
        protected_ids=anchor_protected,
        min_sep_um=min_center_sep_um,
        xy_um=xy_um,
        z_um=z_um,
        conditional_protected=parent_daughters,
    )
    parent_acted = 0
    if any(p not in anchor_protected for p in parent_daughters):
        # count frames where parent protection changed the kept markers
        unprotected_centers, _ = _merge_close_centers(
            list(dense_centers), protected_ids=anchor_protected,
            min_sep_um=min_center_sep_um, xy_um=xy_um, z_um=z_um)
        parent_acted = int([c[0] for c in unprotected_centers] != [c[0] for c in centers])
    protected = {int(c[0]) for c in centers}
    extra = None
    if seed_extents:
        extra = {}
        for tid, _z, _y, _x in centers:
            got = _frame_seed_extents(seed_extents.get(int(tid), {}), frame)
            if got:
                extra[int(tid)] = got
    cp_frame = None if cellpose_zyx is None else np.asarray(cellpose_zyx)
    if foreground_zyx is None:
        foreground_zyx = (cp_frame > 0) if cp_frame is not None else None
    fstats: dict = {}
    labels = build_frame_labels(
        membrane_zyx,
        centers,
        foreground_zyx=foreground_zyx,
        blobs_zyx=cp_frame,
        xy_um=xy_um,
        z_um=z_um,
        max_dz=max_dz,
        max_radius_um=max_radius_um,
        compactness=compactness,
        min_vol_um3=min_vol_um3,
        protected_ids=protected,
        snap_um=snap_um,
        grow_um=grow_um,
        extra_seeds=extra,
        confine_z_cap=confine_z_cap,
        confine_max_dz=confine_max_dz,
        snap_avoid_claimed=snap_avoid_claimed,
        per_blob_watershed=per_blob_watershed,
        stats=fstats,
    )
    n_labels = int(np.count_nonzero(np.unique(labels) > 0))
    return (labels, len(dense_centers), len(centers), n_labels, len(suppressed),
            parent_acted, fstats)


def seeds_to_frame(seeds) -> pd.DataFrame:
    """Normalise a seed DataFrame or (t, track_id, z, y, x[, parent_id]) rows to int columns."""
    if isinstance(seeds, pd.DataFrame):
        df = seeds.copy()
    else:
        rows = [tuple(r) for r in seeds]
        cols = ["t", "track_id", "z", "y", "x", "parent_id"]
        width = max((len(r) for r in rows), default=5)
        if width not in (5, 6):
            raise ValueError("seed rows must be (t, track_id, z, y, x[, parent_id])")
        df = pd.DataFrame(rows, columns=cols[:width])
    missing = {"t", "z", "y", "x", "track_id"} - set(df.columns)
    if missing:
        raise ValueError(f"seeds missing columns {sorted(missing)}; got {list(df.columns)}")
    for c in ("t", "z", "y", "x", "track_id"):
        df[c] = df[c].round().astype(int)
    if "parent_id" in df.columns:
        df["parent_id"] = df["parent_id"].fillna(0).round().astype(int)
    return df


def preview_frame_labels(membrane_zyx: np.ndarray,
                         seeds,
                         frame: int,
                         *,
                         blobs_zyx: np.ndarray | None = None,
                         foreground_zyx: np.ndarray | None = None,
                         n_frames: int | None = None,
                         xy_um: float = XY_UM, z_um: float = Z_UM,
                         **overrides) -> np.ndarray:
    """Build one frame from the full seed table with the CLI's default settings.

    Region-LAP and endpoint propagation are not applied. overrides take the keys of
    frame_build_kwargs plus min_center_sep_um, multi_seed_extent, protect_division_parent
    and user_id_max_gap.
    """
    df = seeds_to_frame(seeds)
    frame = int(frame)
    min_center_sep_um = float(overrides.pop("min_center_sep_um",
                                            BUILD_DEFAULTS["min_center_sep_um"]))
    multi_seed_extent = bool(overrides.pop("multi_seed_extent",
                                           BUILD_DEFAULTS["multi_seed_extent"]))
    protect_division_parent = bool(overrides.pop("protect_division_parent",
                                                 BUILD_DEFAULTS["protect_division_parent"]))
    user_id_max_gap = float(overrides.pop("user_id_max_gap",
                                          BUILD_DEFAULTS["user_id_max_gap"]))
    if len(df) == 0:
        return np.zeros(np.asarray(membrane_zyx).shape, dtype=np.uint32)
    T = int(n_frames) if n_frames is not None else int(max(int(df["t"].max()), frame)) + 1
    asm = assemble_markers(df, T, multi_seed_extent=multi_seed_extent,
                           protect_division_parent=protect_division_parent,
                           user_id_max_gap=user_id_max_gap)
    dense_centers = asm.per_frame.get(frame, [])
    if not dense_centers:
        return np.zeros(np.asarray(membrane_zyx).shape, dtype=np.uint32)
    labels, *_rest = _build_one_frame(
        membrane_zyx,
        blobs_zyx,
        dense_centers,
        frame=frame,
        anchor_ids=asm.anchors_by_frame.get(frame, set()),
        always_protected=asm.daughter_ids,
        parent_daughters=asm.parent_daughters,
        seed_extents=asm.seed_extents,
        foreground_zyx=foreground_zyx,
        xy_um=xy_um, z_um=z_um,
        min_center_sep_um=min_center_sep_um,
        **frame_build_kwargs(**overrides),
    )
    return labels


def _build_frames(
        membrane_tzyx: np.ndarray,
        cellpose_tzyx: np.ndarray | None,
        per_frame: dict[int, list[tuple[int, int, int, int]]],
        anchors_by_frame: dict[int, set[int]],
        *,
        jobs: int = 1,
        xy_um: float = XY_UM,
        z_um: float = Z_UM,
        max_dz: int | None = 3,
        max_radius_um: float | None = 12.0,
        compactness: float = 1.0,
        min_vol_um3: float = 60.0,
        min_center_sep_um: float = 4.5,
        snap_um: float = 2.5,
        grow_um: float = 4.0,
        always_protected: set[int] | None = None,
        seed_extents: dict[int, dict[int, list[tuple[int, int, int]]]] | None = None,
        parent_daughters: dict[int, set[int]] | None = None,
        confine_z_cap: bool = False,
        confine_max_dz: int | None = None,
        snap_avoid_claimed: bool = False,
        per_blob_watershed: bool = False,
        ) -> tuple[np.ndarray, dict]:
    """Build every frame, optionally in threads; returns (labels, stats)."""
    membrane = np.asarray(membrane_tzyx)
    if membrane.ndim != 4:
        raise ValueError("membrane must be TZYX")
    cellpose = None if cellpose_tzyx is None else np.asarray(cellpose_tzyx)
    if cellpose is not None and cellpose.shape != membrane.shape:
        raise ValueError("Cellpose and membrane shapes must match")
    jobs = max(1, int(jobs))
    always_protected = {int(i) for i in (always_protected or set())}
    parent_daughters = {int(p): {int(d) for d in daughters}
                        for p, daughters in (parent_daughters or {}).items()}

    def _one(frame: int):
        dense_centers = list(per_frame.get(frame, []))
        if not dense_centers:
            return (frame, np.zeros(membrane.shape[1:], dtype=np.uint32), 0, 0, 0, 0, 0, {})
        return (frame, *_build_one_frame(
            membrane[frame],
            cellpose[frame] if cellpose is not None else None,
            dense_centers,
            frame=frame,
            anchor_ids=anchors_by_frame.get(frame, set()),
            always_protected=always_protected,
            parent_daughters=parent_daughters,
            seed_extents=seed_extents,
            xy_um=xy_um,
            z_um=z_um,
            max_dz=max_dz,
            max_radius_um=max_radius_um,
            compactness=compactness,
            min_vol_um3=min_vol_um3,
            min_center_sep_um=min_center_sep_um,
            snap_um=snap_um,
            grow_um=grow_um,
            confine_z_cap=confine_z_cap,
            confine_max_dz=confine_max_dz,
            snap_avoid_claimed=snap_avoid_claimed,
            per_blob_watershed=per_blob_watershed,
        ))

    out = np.zeros(membrane.shape, dtype=np.uint32)
    frame_stats = []
    centers_by_frame: dict[int, list[tuple[int, int, int, int]]] = {}
    parent_frames: list[int] = []
    totals = {k: 0 for k in ("confine_z_clipped", "confine_z_voxels", "extent_widened",
                             "snap_off", "snap_snapped", "snap_refused", "snap_redirected",
                             "snap_grown", "parent_protected_frames")}

    def _consume(results) -> None:
        for (frame, labels, n_dense, n_markers, n_labels, n_suppressed,
             parent_acted, fstats) in results:
            out[frame] = labels
            frame_stats.append((frame, n_dense, n_markers, n_labels, n_suppressed))
            centers_by_frame[frame] = fstats.pop("centers", [])
            totals["parent_protected_frames"] += parent_acted
            if parent_acted:
                parent_frames.append(int(frame))
            for k, v in fstats.items():
                totals[k] = totals.get(k, 0) + int(v)

    frames = range(int(membrane.shape[0]))
    if jobs == 1:
        _consume(map(_one, frames))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            # map() keeps frame order, so the output is deterministic
            _consume(executor.map(_one, frames))

    stats = {
        "suppressed": int(sum(row[4] for row in frame_stats)),
        "frames": frame_stats,
        "centers": centers_by_frame,
        "parent_protected_frame_list": sorted(parent_frames),
        **totals,
    }
    return out, stats


_LAP_INVALID_SCORE = -1.0e9
_LAP_SELF_EPS = 1.0e-12


def _effective_frame_centers(
        membrane_zyx: np.ndarray,
        foreground_zyx: np.ndarray | None,
        dense_centers: list[tuple[int, int, int, int]],
        protected_ids: set[int],
        *,
        xy_um: float,
        z_um: float,
        min_center_sep_um: float,
        snap_um: float,
        grow_um: float,
        blobs_zyx: np.ndarray | None = None,
        snap_avoid_claimed: bool = False,
        conditional_protected: dict[int, set[int]] | None = None,
        ) -> tuple[list[tuple[int, int, int, int]], set[int]]:
    """Repeat the build's centre-merge and snap for one frame; returns (centers, protected)."""
    centers, _suppressed = _merge_close_centers(
        list(dense_centers),
        protected_ids=protected_ids,
        min_sep_um=min_center_sep_um,
        xy_um=xy_um,
        z_um=z_um,
        conditional_protected=conditional_protected,
    )
    protected = {int(i) for i in protected_ids} & {int(c[0]) for c in centers}
    if snap_um and snap_um > 0 and foreground_zyx is not None:
        centers, _fg_add = _snap_and_grow(
            centers,
            np.asarray(foreground_zyx, dtype=bool),
            membrane_zyx,
            xy_um,
            z_um,
            snap_um,
            grow_um,
            blobs_zyx=blobs_zyx,
            avoid_claimed=snap_avoid_claimed,
        )
    return centers, protected


def _translated_endpoint_overlaps(
        endpoint_labels: np.ndarray,
        track_id: int,
        displacement_zyx: np.ndarray,
        current_regions: np.ndarray,
        max_region_id: int,
        ) -> tuple[np.ndarray, int]:
    """Count current-region overlaps after integer-translating one endpoint mask."""
    z, y, x = np.where(endpoint_labels == np.uint32(track_id))
    if z.size == 0:
        return np.zeros(max_region_id + 1, dtype=np.int64), 0
    displacement = np.asarray(displacement_zyx, dtype=int)
    z = z + int(displacement[0])
    y = y + int(displacement[1])
    x = x + int(displacement[2])
    shape = current_regions.shape
    valid = (
        (z >= 0) & (z < shape[0])
        & (y >= 0) & (y < shape[1])
        & (x >= 0) & (x < shape[2])
    )
    if not valid.any():
        return np.zeros(max_region_id + 1, dtype=np.int64), 0
    values = current_regions[z[valid], y[valid], x[valid]].astype(np.int64, copy=False)
    counts = np.bincount(values, minlength=max_region_id + 1)
    return counts, int(valid.sum())


def _region_lap_mapping(
        current_regions: np.ndarray,
        endpoint_a: np.ndarray,
        endpoint_b: np.ndarray,
        centers_a: dict[int, tuple[int, int, int]],
        centers_b: dict[int, tuple[int, int, int]],
        fraction: float,
        pinned: dict[int, int] | None = None,
        ) -> tuple[dict[int, int], dict[str, int]]:
    """Assign the regions of an intermediate frame to endpoint tracks (LAP on Dice overlap).

    Each region may keep its own id. `pinned` regions keep their track id and are left out
    of the solve. Returns (mapping, stats).
    """
    region_ids, region_sizes = np.unique(
        current_regions[current_regions > 0], return_counts=True
    )
    region_ids = [int(v) for v in region_ids]
    if not region_ids:
        return {}, {"regions": 0, "reassigned": 0, "fallback": 0}
    size_of = {region: int(size) for region, size in zip(region_ids, region_sizes)}
    pinned = {int(r): int(t) for r, t in (pinned or {}).items() if int(r) in size_of}

    candidates = []
    for track_id in sorted(set(centers_a) & set(centers_b)):
        if (np.any(endpoint_a == np.uint32(track_id))
                and np.any(endpoint_b == np.uint32(track_id))):
            candidates.append(int(track_id))
    identity_ids = sorted(set(region_ids) | set(candidates))
    identity_column = {identity: i for i, identity in enumerate(identity_ids)}
    score = np.full(
        (len(region_ids), len(identity_ids)),
        _LAP_INVALID_SCORE,
        dtype=np.float64,
    )
    supported = np.zeros_like(score, dtype=bool)

    # each region can always keep its own id (epsilon breaks ties)
    for row, region_id in enumerate(region_ids):
        score[row, identity_column[region_id]] = _LAP_SELF_EPS

    max_region_id = int(max(region_ids))
    f = float(fraction)
    for track_id in candidates:
        center_a = np.asarray(centers_a[track_id], dtype=float)
        center_b = np.asarray(centers_b[track_id], dtype=float)
        predicted_center = (1.0 - f) * center_a + f * center_b
        displacement_a = np.rint(predicted_center - center_a).astype(int)
        displacement_b = np.rint(predicted_center - center_b).astype(int)
        counts_a, size_a = _translated_endpoint_overlaps(
            endpoint_a,
            track_id,
            displacement_a,
            current_regions,
            max_region_id,
        )
        counts_b, size_b = _translated_endpoint_overlaps(
            endpoint_b,
            track_id,
            displacement_b,
            current_regions,
            max_region_id,
        )
        if size_a == 0 or size_b == 0:
            continue
        column = identity_column[track_id]
        for row, region_id in enumerate(region_ids):
            region_size = size_of[region_id]
            dice_a = 2.0 * int(counts_a[region_id]) / (size_a + region_size)
            dice_b = 2.0 * int(counts_b[region_id]) / (size_b + region_size)
            endpoint_score = (1.0 - f) * dice_a + f * dice_b
            if endpoint_score > 0:
                if region_id == track_id:
                    endpoint_score += _LAP_SELF_EPS
                score[row, column] = max(score[row, column], endpoint_score)
                supported[row, column] = True

    rows, columns = linear_sum_assignment(-score)
    pinned_kept = 0
    if pinned:
        # pinned regions the unrestricted solve would have renamed
        unrestricted = {region_ids[int(r)]: identity_ids[int(c)] for r, c in zip(rows, columns)}
        pinned_kept = sum(unrestricted.get(r) != t for r, t in pinned.items())
        # solve without the pinned rows and their identity columns
        pinned_ids = set(pinned.values())
        free_rows = [i for i, r in enumerate(region_ids) if r not in pinned]
        free_cols = [j for j, ident in enumerate(identity_ids)
                     if ident not in pinned_ids or ident in {region_ids[i] for i in free_rows}]
        if free_rows:
            sub_rows, sub_cols = linear_sum_assignment(-score[np.ix_(free_rows, free_cols)])
            rows = np.asarray([free_rows[int(r)] for r in sub_rows], dtype=int)
            columns = np.asarray([free_cols[int(c)] for c in sub_cols], dtype=int)
        else:
            rows = columns = np.zeros(0, dtype=int)
    mapping = {
        region_ids[int(row)]: identity_ids[int(column)]
        for row, column in zip(rows, columns)
    }
    mapping.update(pinned)
    if len(mapping) != len(region_ids) or len(set(mapping.values())) != len(mapping):
        raise RuntimeError("region-LAP did not produce a complete injective mapping")
    if any(score[row, column] <= _LAP_INVALID_SCORE / 2 for row, column in zip(rows, columns)):
        raise RuntimeError("region-LAP selected an invalid zero-evidence assignment")
    reassigned = sum(region != identity for region, identity in mapping.items())
    # fallback_free counts solved regions only; fallback counts all regions
    fallback_free = sum(
        not supported[int(row), int(column)]
        for row, column in zip(rows, columns)
    )
    fallback = int(fallback_free)
    stats = {
        "regions": len(region_ids),
        "reassigned": int(reassigned),
    }
    if pinned:
        row_of = {region: i for i, region in enumerate(region_ids)}
        fallback += sum(
            not supported[row_of[region], identity_column[identity]]
            for region, identity in pinned.items()
        )
        stats["free"] = len(region_ids) - len(pinned)
        stats["fallback_free"] = int(fallback_free)
        stats["pinned"] = len(pinned)
        stats["pinned_kept"] = int(pinned_kept)
    stats["fallback"] = int(fallback)
    return mapping, stats


def _apply_region_lap(
        watershed_labels_tzyx: np.ndarray,
        membrane_tzyx: np.ndarray,
        cellpose_tzyx: np.ndarray | None,
        per_frame: dict[int, list[tuple[int, int, int, int]]],
        anchors_by_frame: dict[int, set[int]],
        *,
        xy_um: float = XY_UM,
        z_um: float = Z_UM,
        min_center_sep_um: float = 4.5,
        snap_um: float = 2.5,
        grow_um: float = 4.0,
        snap_avoid_claimed: bool = False,
        marker_centers: dict[int, list[tuple[int, int, int, int]]] | None = None,
        keep_marker_regions: bool = False,
        always_protected: set[int] | None = None,
        parent_daughters: dict[int, set[int]] | None = None,
        ) -> tuple[np.ndarray, dict[str, int]]:
    """Relabel watershed regions between checkpoint frames by region-LAP."""
    watershed_labels = np.asarray(watershed_labels_tzyx)
    membrane = np.asarray(membrane_tzyx)
    if watershed_labels.shape != membrane.shape or watershed_labels.ndim != 4:
        raise ValueError("watershed labels and membrane must be matching TZYX arrays")
    cellpose = None if cellpose_tzyx is None else np.asarray(cellpose_tzyx)
    if cellpose is not None and cellpose.shape != watershed_labels.shape:
        raise ValueError("Cellpose and watershed labels must have matching shapes")

    output = watershed_labels.copy()
    T = int(output.shape[0])
    checkpoints = sorted(
        int(frame) for frame in anchors_by_frame
        if 0 <= int(frame) < T
    )
    stats = {"intervals": 0, "frames": 0, "regions": 0, "reassigned": 0, "fallback": 0,
             "free": 0, "fallback_free": 0, "pinned": 0, "pinned_kept": 0}
    if len(checkpoints) < 2:
        return output, stats

    # same merge inputs as _build_frames
    always_protected = {int(i) for i in (always_protected or set())}
    parent_daughters = {int(p): {int(d) for d in daughters}
                        for p, daughters in (parent_daughters or {}).items()}

    effective_centers: dict[int, dict[int, tuple[int, int, int]]] = {}
    for frame in checkpoints:
        foreground = (cellpose[frame] > 0) if cellpose is not None else None
        centers, _protected = _effective_frame_centers(
            membrane[frame],
            foreground,
            list(per_frame.get(frame, [])),
            set(anchors_by_frame.get(frame, set())) | always_protected,
            xy_um=xy_um,
            z_um=z_um,
            min_center_sep_um=min_center_sep_um,
            snap_um=snap_um,
            grow_um=grow_um,
            blobs_zyx=cellpose[frame] if cellpose is not None else None,
            snap_avoid_claimed=snap_avoid_claimed,
            conditional_protected=parent_daughters,
        )
        effective_centers[frame] = {
            int(track_id): (int(z), int(y), int(x))
            for track_id, z, y, x in centers
        }

    for start, stop in zip(checkpoints[:-1], checkpoints[1:]):
        stats["intervals"] += 1
        for frame in range(start + 1, stop):
            current = watershed_labels[frame]
            if not np.any(current):
                continue
            fraction = (frame - start) / (stop - start)
            pinned: dict[int, int] = {}
            if keep_marker_regions and marker_centers:
                for track_id, z, y, x in marker_centers.get(frame, []):
                    if (0 <= z < current.shape[0] and 0 <= y < current.shape[1]
                            and 0 <= x < current.shape[2]):
                        region = int(current[z, y, x])
                        # pin only regions whose id is the marker's own track
                        if region > 0 and region == int(track_id) and region not in pinned:
                            pinned[region] = region
            mapping, frame_stats = _region_lap_mapping(
                current,
                watershed_labels[start],
                watershed_labels[stop],
                effective_centers[start],
                effective_centers[stop],
                fraction,
                pinned=pinned,
            )
            remapped = np.zeros_like(current)
            for region_id, identity in mapping.items():
                remapped[current == np.uint32(region_id)] = np.uint32(identity)
            if not np.array_equal(remapped > 0, current > 0):
                raise RuntimeError("region-LAP changed watershed foreground geometry")
            output[frame] = remapped
            stats["frames"] += 1
            for key in ("regions", "reassigned", "fallback", "free", "fallback_free",
                        "pinned", "pinned_kept"):
                stats[key] += int(frame_stats.get(key, 0))
    return output, stats


def tracks_to_dataframe(per_frame: dict[int, list[tuple[int, int, int, int]]]) -> pd.DataFrame:
    """Flatten interpolate_tracks output into a track_id,t,z,y,x DataFrame."""
    rows = []
    for frame in sorted(per_frame):
        for tid, z, y, x in per_frame[frame]:
            rows.append((int(tid), int(frame), int(z), int(y), int(x)))
    df = pd.DataFrame(rows, columns=["track_id", "t", "z", "y", "x"])
    return df.sort_values(["track_id", "t"]).reset_index(drop=True)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", required=True, type=Path,
                    help="CSV of clicks: t,z,y,x (voxel indices), optional track_id and parent_id")
    ap.add_argument("--membrane", required=True, type=Path,
                    help="TZYX uint8 membrane tif")
    ap.add_argument("--cellpose", type=Path, default=None,
                    help="TZYX uint32 Cellpose labels, used as foreground and to confine cells "
                         "(without it: Otsu threshold of the membrane)")
    ap.add_argument("--out-labels", required=True, type=Path,
                    help="output TZYX uint32 label tif")
    ap.add_argument("--out-tracks", required=True, type=Path,
                    help="output CSV: track_id,t,z,y,x of the interpolated centres")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="manifest_recon.json giving the voxel size (xy_um, z_um) "
                         "(default: the one beside --membrane)")
    ap.add_argument("--xy-um", type=float, default=None,
                    help="xy voxel size in um, instead of the manifest's")
    ap.add_argument("--z-um", type=float, default=None,
                    help="z voxel size in um, instead of the manifest's")
    ap.add_argument("--max-link-um", type=float, default=15.0,
                    help="seeds without track_id: largest link per checkpoint step, in um "
                         "(default %(default)s)")
    ap.add_argument("--max-gap", type=int, default=1,
                    help="seeds without track_id: checkpoints a track may miss when linking "
                         "(default %(default)s)")
    ap.add_argument("--max-dz", type=int, default=BUILD_DEFAULTS["max_dz"],
                    help="largest z distance of a mask from its seed, in planes; -1 = no cap "
                         "(default %(default)s)")
    ap.add_argument("--max-radius-um", type=float, default=BUILD_DEFAULTS["max_radius_um"],
                    help="largest distance of a mask from its seed, in um; -1 = no cap "
                         "(default %(default)s)")
    ap.add_argument("--compactness", type=float, default=BUILD_DEFAULTS["compactness"],
                    help="watershed compactness; 0 = plain watershed (default %(default)s)")
    ap.add_argument("--snap-um", type=float, default=BUILD_DEFAULTS["snap_um"],
                    help="a click within this distance (um) of a Cellpose object is moved into it; "
                         "0 = off (default %(default)s)")
    ap.add_argument("--grow-um", type=float, default=BUILD_DEFAULTS["grow_um"],
                    help="a click with no Cellpose object within --snap-um grows a mask of this "
                         "radius (um) bounded by the membrane; 0 = off (default %(default)s)")
    ap.add_argument("--min-seed-sep-um", type=float, default=4.0,
                    help="seeds without track_id: merge clicks closer than this (um) on one frame; "
                         "0 = off (default %(default)s)")
    ap.add_argument("--min-center-sep-um", type=float,
                    default=BUILD_DEFAULTS["min_center_sep_um"],
                    help="merge interpolated centres closer than this (um) on a frame, keeping "
                         "clicked ones; 0 = off (default %(default)s)")
    ap.add_argument("--min-cell-vol-um3", dest="min_vol_um3", type=float,
                    default=BUILD_DEFAULTS["min_vol_um3"],
                    help="masks below this volume (um3) are cleaned up; a seeded mask is removed "
                         "only below 15 um3 with no membrane near its click; 0 = off "
                         "(default %(default)s)")
    ap.add_argument("--jobs", type=int, default=2,
                    help="frames built in parallel threads (default %(default)s)")
    ap.add_argument("--interp-mode", choices=("watershed", "lap"), default="lap",
                    help="identity on frames between checkpoints: watershed keeps the marker "
                         "labels, lap reassigns regions by overlap with the checkpoint masks "
                         "(default %(default)s)")
    ap.add_argument("--propagate-ends", action=argparse.BooleanOptionalAction, default=False,
                    help="extend tracks before their first and after their last click along "
                         "overlapping Cellpose objects (default %(default)s)")
    ap.add_argument("--propagate-min-overlap", type=float, default=0.10,
                    help="end propagation: smallest overlap fraction with the previous mask "
                         "(default %(default)s)")
    ap.add_argument("--propagate-max-step-um", type=float, default=4.0,
                    help="end propagation: largest centre step per frame, in um "
                         "(default %(default)s)")
    ap.add_argument("--propagate-min-vol-um3", type=float, default=60.0,
                    help="end propagation: smallest Cellpose object volume, in um3 "
                         "(default %(default)s)")
    ap.add_argument("--propagate-max-vol-um3", type=float, default=700.0,
                    help="end propagation: largest Cellpose object volume, in um3 "
                         "(default %(default)s)")
    ap.add_argument("--propagate-merge-overlap", type=float, default=0.50,
                    help="end propagation, seeds without track_id: fraction of the object a later "
                         "track must hold for the two to be joined (default %(default)s)")
    ap.add_argument("--confine-z-cap", action=argparse.BooleanOptionalAction,
                    default=BUILD_DEFAULTS["confine_z_cap"],
                    help="clip cells confined to a Cellpose object to their click z-range "
                         "+/- --confine-max-dz (default %(default)s)")
    ap.add_argument("--confine-max-dz", type=int,
                    default=BUILD_DEFAULTS["confine_max_dz"],
                    help="z half-width of that clip, in planes; -1 = use --max-dz "
                         "(default %(default)s)")
    ap.add_argument("--per-blob-watershed", action=argparse.BooleanOptionalAction,
                    default=BUILD_DEFAULTS["per_blob_watershed"],
                    help="split each Cellpose object among the cells seeded in it; an object "
                         "with one seed goes to that cell (default %(default)s)")
    ap.add_argument("--multi-seed-extent", action=argparse.BooleanOptionalAction,
                    default=BUILD_DEFAULTS["multi_seed_extent"],
                    help="on a frame where a track has several clicks, cap its mask around all "
                         "of them (default %(default)s)")
    ap.add_argument("--snap-avoid-claimed", action=argparse.BooleanOptionalAction,
                    default=BUILD_DEFAULTS["snap_avoid_claimed"],
                    help="snap a click only into a Cellpose object no other marker holds, "
                         "else grow it; needs --cellpose (default %(default)s)")
    ap.add_argument("--protect-division-parent", action=argparse.BooleanOptionalAction,
                    default=BUILD_DEFAULTS["protect_division_parent"],
                    help="keep a dividing parent's marker when it would merge with one of its "
                         "own daughters (default %(default)s)")
    ap.add_argument("--user-id-max-gap", type=float,
                    default=BUILD_DEFAULTS["user_id_max_gap"],
                    help="longest gap between a track's clicks, in checkpoint spacings, that is "
                         "interpolated; a longer gap starts a new id; -1 = no limit "
                         "(default %(default)s)")
    ap.add_argument("--lap-keep-marker-regions", action=argparse.BooleanOptionalAction,
                    default=BUILD_DEFAULTS["lap_keep_marker_regions"],
                    help="with --interp-mode lap, a region already labelled with the track whose "
                         "marker it holds keeps that label (default %(default)s)")
    return ap


def main(argv=None):
    import tifffile

    args = _build_parser().parse_args(argv)
    if args.max_gap < 0:
        raise ValueError("--max-gap must be >= 0")
    if args.jobs < 1:
        raise ValueError("--jobs must be >= 1")
    args.xy_um, args.z_um = resolve_voxel_size(
        args.xy_um, args.z_um, args.manifest or args.membrane.parent / "manifest_recon.json")

    seeds = pd.read_csv(args.seeds)
    missing = {"t", "z", "y", "x"} - set(seeds.columns)
    if missing:
        raise ValueError(f"--seeds missing columns {sorted(missing)}; got {list(seeds.columns)}")
    for c in ("t", "z", "y", "x"):
        seeds[c] = seeds[c].round().astype(int)
    # a track_id column is used as given (no dedupe or linking); blank ids are an error
    has_ids = "track_id" in seeds.columns and len(seeds) > 0
    if has_ids:
        blank = seeds["track_id"].isna()
        if blank.any():
            bad = seeds.loc[blank, ["t", "z", "y", "x"]].astype(int)
            shown = ", ".join(f"({r.t},{r.z},{r.y},{r.x})"
                              for r in bad.head(10).itertuples(index=False))
            more = f" ... and {len(bad) - 10} more" if len(bad) > 10 else ""
            raise ValueError(
                f"--seeds {args.seeds}: track_id is blank on {int(blank.sum())} of {len(seeds)} "
                f"rows, at (t,z,y,x): {shown}{more}; give every row an id or drop the column.")
        seeds["track_id"] = seeds["track_id"].round().astype(int)
        # 0 is background in the label movie, so a cell needs an id of 1 or more
        unset = seeds["track_id"] < 1
        if unset.any():
            frames = sorted({int(t) for t in seeds.loc[unset, "t"]})
            more = " ..." if len(frames) > 20 else ""
            raise ValueError(
                f"--seeds {args.seeds}: track_id is 0 or less on {int(unset.sum())} of "
                f"{len(seeds)} rows, on frame(s) {frames[:20]}{more}; give these clicks a cell "
                f"id in review.sh.")
        if "parent_id" in seeds.columns:
            seeds["parent_id"] = seeds["parent_id"].fillna(0).round().astype(int)
    elif args.min_seed_sep_um and args.min_seed_sep_um > 0:
        n0 = len(seeds)
        seeds = dedupe_seeds(seeds, args.min_seed_sep_um, args.xy_um, args.z_um)
        print(f"[dedupe] {n0} -> {len(seeds)} seeds (clicks closer than "
              f"{args.min_seed_sep_um} um merged)")

    membrane = tifffile.imread(args.membrane)
    if membrane.ndim != 4:
        raise ValueError(f"--membrane must be TZYX (4D); got shape {membrane.shape}")
    T = int(membrane.shape[0])
    print(f"[load] membrane {membrane.shape} {membrane.dtype}  T={T}  seeds={len(seeds)}")

    # assemble markers before loading Cellpose so a bad seed table fails early
    if has_ids:
        asm = assemble_markers(seeds, T, multi_seed_extent=args.multi_seed_extent,
                               protect_division_parent=args.protect_division_parent,
                               user_id_max_gap=args.user_id_max_gap)
        print(f"[link] using {len(asm.tracks)} track_ids from the seeds")
        if asm.gap_splits:
            limit = args.user_id_max_gap * checkpoint_spacing(seeds)
            print(f"[gap] {sum(len(v) for v in asm.gap_splits.values())} split(s) at "
                  f"> {limit:g} frames (--user-id-max-gap {args.user_id_max_gap:g} x "
                  f"{checkpoint_spacing(seeds):g}-frame grid): "
                  + ", ".join(f"{orig}->{'+'.join(str(i) for i, _ in pieces)}"
                              f"@t{','.join(str(f) for _, f in pieces)}"
                              for orig, pieces in sorted(asm.gap_splits.items())))
        if asm.daughter_ids:
            print(f"[lineage] {len(asm.daughter_ids)} division daughters "
                  f"(kept in the centre merge): {sorted(asm.daughter_ids)}")
        if asm.parent_daughters:
            print(f"[lineage] {len(asm.parent_daughters)} division parents "
                  f"(kept against their own daughters): "
                  + ", ".join(f"{p}->{sorted(d)}"
                              for p, d in sorted(asm.parent_daughters.items())))
        if asm.seed_extents is not None:
            n_multi = sum(len(v) > 1 for per_t in asm.seed_extents.values()
                          for v in per_t.values())
            print(f"[multi-seed] {n_multi} (track, frame) pairs have several clicks; "
                  f"their extents are combined")
    else:
        asm = assemble_markers(
            seeds, T, multi_seed_extent=args.multi_seed_extent,
            protect_division_parent=args.protect_division_parent,
            user_id_max_gap=args.user_id_max_gap,
            tracks=link_seeds(seeds, xy_um=args.xy_um, z_um=args.z_um,
                              max_link_um=args.max_link_um, max_gap=args.max_gap))
    tracks, per_frame, anchors_by_frame = asm.tracks, asm.per_frame, asm.anchors_by_frame
    parent_of, daughter_ids = asm.parent_of, asm.daughter_ids
    parent_daughters, seed_extents = asm.parent_daughters, asm.seed_extents

    cellpose = None
    if args.cellpose is not None:
        cellpose = tifffile.imread(args.cellpose)
        if cellpose.shape != membrane.shape:
            raise ValueError(f"--cellpose shape {cellpose.shape} != membrane {membrane.shape}")
        print(f"[load] cellpose {cellpose.shape} {cellpose.dtype} (foreground = >0)")

    n_anchor = sum(len(v) for v in tracks.values())
    print(f"[link] {len(tracks)} tracks from {n_anchor} anchors "
          f"across {len(set(seeds['t']))} checkpoint frames")

    build_kwargs = dict(
        jobs=args.jobs,
        xy_um=args.xy_um,
        z_um=args.z_um,
        min_center_sep_um=args.min_center_sep_um,
        always_protected=daughter_ids,
        seed_extents=seed_extents,
        parent_daughters=parent_daughters,
        **frame_build_kwargs(**{key: getattr(args, key) for key in _FRAME_BUILD_FLAGS}),
    )
    out, build_stats = _build_frames(
        membrane, cellpose, per_frame, anchors_by_frame, **build_kwargs
    )

    if args.propagate_ends and cellpose is not None:
        tracks2, per_frame2, anchors2, prop_stats = _propagate_track_ends(
            tracks,
            out,
            cellpose,
            xy_um=args.xy_um,
            z_um=args.z_um,
            min_overlap=args.propagate_min_overlap,
            max_step_um=args.propagate_max_step_um,
            min_volume_um3=args.propagate_min_vol_um3,
            max_volume_um3=args.propagate_max_vol_um3,
            merge_overlap=args.propagate_merge_overlap,
            # never merge tracks whose ids come from the seeds
            allow_merges=not has_ids,
        )
        print(f"[propagate] extensions={prop_stats['extensions']}  "
              f"merges={prop_stats['merges']}"
              + ("  (no merges: ids come from the seeds)" if has_ids else ""))
        if prop_stats["extensions"] or prop_stats["merges"]:
            tracks, per_frame, anchors_by_frame = tracks2, per_frame2, anchors2
            del out
            out, build_stats = _build_frames(
                membrane, cellpose, per_frame, anchors_by_frame, **build_kwargs
            )
    elif args.propagate_ends:
        print("[propagate] skipped: needs --cellpose")

    if args.interp_mode == "lap":
        out, lap_stats = _apply_region_lap(
            out,
            membrane,
            cellpose,
            per_frame,
            anchors_by_frame,
            xy_um=args.xy_um,
            z_um=args.z_um,
            min_center_sep_um=args.min_center_sep_um,
            snap_um=args.snap_um,
            grow_um=args.grow_um,
            snap_avoid_claimed=args.snap_avoid_claimed,
            marker_centers=build_stats["centers"],
            keep_marker_regions=args.lap_keep_marker_regions,
            always_protected=daughter_ids,
            parent_daughters=parent_daughters,
        )
        print(f"[region-lap] intervals={lap_stats['intervals']}  "
              f"frames={lap_stats['frames']}  regions={lap_stats['regions']}  "
              f"reassigned={lap_stats['reassigned']}  fallback={lap_stats['fallback']}"
              + (f"  free={lap_stats['free']}  fallback_free={lap_stats['fallback_free']}"
                 f"  pinned={lap_stats['pinned']}  kept_from_rename={lap_stats['pinned_kept']}"
                 if args.lap_keep_marker_regions else ""))

    for t, n_dense, n_markers, n_labels, _n_suppressed in build_stats["frames"]:
        if n_dense:
            print(f"[frame {t:3d}] centers={n_dense:3d}  "
                  f"markers={n_markers:3d}  labels={n_labels:3d}")
    print(f"[center-merge] suppressed {build_stats['suppressed']} converged markers "
          f"(< {args.min_center_sep_um} um; clicked anchors kept)")
    if args.confine_z_cap:
        eff_dz = args.max_dz if args.confine_max_dz < 0 else args.confine_max_dz
        print(f"[confine-z] clipped {build_stats['confine_z_clipped']} confined label-frames "
              f"({build_stats['confine_z_voxels']} voxels) to the click z-range +/- {eff_dz} "
              f"planes")
    if args.multi_seed_extent:
        print(f"[multi-seed] extents widened beyond the marker z on "
              f"{build_stats['extent_widened']} label-frames")
    if args.snap_avoid_claimed:
        print(f"[snap] off-foreground markers={build_stats['snap_off']}  "
              f"snapped={build_stats['snap_snapped']}  "
              f"refused_claimed_blob={build_stats['snap_refused']} "
              f"(redirected={build_stats['snap_redirected']}, "
              f"grown={build_stats['snap_grown']})")
    if args.protect_division_parent:
        print(f"[protect-parent] parents {sorted(parent_daughters)} kept on "
              f"{build_stats['parent_protected_frames']} frames where the plain merge "
              f"would have dropped one: {build_stats['parent_protected_frame_list']}")

    args.out_labels.parent.mkdir(parents=True, exist_ok=True)
    args.out_tracks.parent.mkdir(parents=True, exist_ok=True)
    # uncompressed so it can be memory-mapped
    tifffile.imwrite(args.out_labels, np.ascontiguousarray(out), metadata={"axes": "TZYX"})
    tracks_df = tracks_to_dataframe(per_frame)
    if parent_of:
        tracks_df["parent_id"] = tracks_df["track_id"].map(parent_of).fillna(0).astype(int)
    tracks_df.to_csv(args.out_tracks, index=False)
    print(f"[done] labels -> {args.out_labels}  ({out.shape} {out.dtype})")
    print(f"[done] tracks -> {args.out_tracks}")
    print(f"[summary] n_tracks={len(tracks)}  T={T}  "
          f"total_label_voxels={int((out > 0).sum())}")


if __name__ == "__main__":
    main()
