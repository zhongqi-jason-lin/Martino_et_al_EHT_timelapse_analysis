"""Merge, split and division edits of the mask annotator, committed as mask patches through the store.

A merge is painted on one frame and applies to every frame as one undoable edit; when it folds in
enrolled cells, joining their tracks is one more undo step per cell. A split is painted on one
frame and applies from that frame on (earlier frames are not changed), as one undoable edit. A
division links two daughter labels to the parent lineage.
"""
from __future__ import annotations
import numpy as np

from eht_annot.store.masks import make_patch
from eht_annot.propagate import propagate_split, overlap_label
from eht_annot import lineage


# ---- patch helpers ----
def _frame_patch(av, frame, new_frame, cur=None):
    """Return a MaskPatch for cur -> new_frame, or None; `cur` defaults to the materialized frame."""
    if cur is None:
        cur = av.store.materialize(frame)
    changed = np.argwhere(cur != new_frame)
    if changed.size == 0:
        return None
    z0, y0, x0 = changed.min(0)
    z1, y1, x1 = changed.max(0) + 1
    bbox = (int(z0), int(z1), int(y0), int(y1), int(x0), int(x1))
    return make_patch(frame, bbox, cur, new_frame[z0:z1, y0:y1, x0:x1])


def _commit_label_edit(av, frame, new_frame, op_type, branch_id, state_rows=None, edge_rows=None):
    """Commit a single-frame label edit with optional state and edge rows."""
    patch = _frame_patch(av, frame, new_frame)
    patches = [patch] if patch is not None else []
    if not patches and not (state_rows or edge_rows):
        return
    op = {"operation_id": f"{op_type}-{branch_id}-{frame}-r{av.store.events.next_revision()}",
          "operation_type": op_type, "frame": frame, "branch_id": branch_id}
    av.store.commit(op, patches=patches, state_rows=state_rows, edge_rows=edge_rows)


def _cell_mask_here(av, b, frame):
    """The current cell's boolean mask at `frame` (its tracked path, else its anchor mask)."""
    m = av._track.get(frame)
    if m is None or not np.asarray(m).any():
        m = av.branch_state.get(b, {}).get("mask")
    return np.asarray(m, bool) if m is not None else None


# ---- merge ----
def apply_merge_paint(av):
    """Merge the painted masks into one label in every frame (the selected cell's, else a tracked
    label, else the largest)."""
    f0 = av._frame()
    painted = np.asarray(av.draw.data[f0]) == 1
    if not painted.any():
        print("Merge: paint over the masks you want to combine.")
        return None
    mat0 = av.store.materialize(f0)
    vals = mat0[painted]
    labels_under = [int(v) for v in np.unique(vals) if v]
    if not labels_under:
        print("Merge: the paint is on background; paint over the masks.")
        return None
    b = av.current_branch
    keep = 0
    if b is not None:
        cell_mask = _cell_mask_here(av, b, f0)
        if cell_mask is not None and cell_mask.any():
            keep, _ = overlap_label(mat0, cell_mask)   # fold everything into the current cell
    if not keep:
        # no current cell: keep a tracked label, else the largest
        tracked = [L for L in labels_under if _branches_covering(av, f0, [L])]
        pool = tracked or labels_under
        keep = max(pool, key=lambda L: int((vals == L).sum()))
    extra = [L for L in labels_under if L != keep]
    if not extra:
        print("Merge: paint over at least two masks (or a mask + the current cell).")
        return None
    folded = _branches_covering(av, f0, extra, exclude=b)
    keep_branch = b if (b and b in av.model.roster) else next(iter(_branches_covering(av, f0, [keep])), None)

    patches, touched = [], []
    for f in range(av.T):
        cur = av.store.materialize(f)
        if not any((cur == L).any() for L in extra):
            continue
        new = cur.copy()
        for L in extra:
            new[new == L] = keep
        p = _frame_patch(av, f, new, cur=cur)
        if p is not None:
            patches.append(p)
            touched.append(f)
    if patches:
        op = {"operation_id": f"join-{keep}-r{av.store.events.next_revision()}",
              "operation_type": "join", "frame": int(f0), "branch_id": (keep_branch or "merge")}
        av.store.commit(op, patches=patches)       # one op, one undo
        av._refresh_seg(touched)

    for fb in folded:
        if keep_branch:
            av._merge_cells(keep_branch, fb)

    # update the kept cell's anchor mask and re-track it
    if keep_branch and keep_branch in av.branch_state:
        bs = av.branch_state[keep_branch]
        m = av.store.materialize(bs["frame"]) == keep
        if m.any():
            av.branch_state[keep_branch] = {"frame": bs["frame"], "mask": m}
        av.current_branch = keep_branch
        av._track_current()
    print(f"merged {sorted(extra)} -> {keep} across {len(patches)} frame(s)"
          + (f"; folded {sorted(folded)}" if folded else ""))
    return extra


def _branches_covering(av, frame, labels, exclude=None):
    """Tracked branches whose identity voxels at `frame` lie on any of `labels`."""
    mat = av.store.materialize(frame)
    ident = np.asarray(av.identity.data[frame])
    region = np.isin(mat, list(labels))
    if not region.any():
        return set()
    codes = set(int(c) for c in np.unique(ident[region]) if c)
    out = set()
    for c in codes:
        for bid, code in av._branch_code.items():
            if code == c and bid != exclude and bid in av.model.roster:
                out.add(bid)
    return out


# ---- split ----
def apply_free_excess(av):
    """Split a mask: the painted part becomes a new label from this frame on, the rest keeps its label."""
    f0 = av._frame()
    painted = np.asarray(av.draw.data[f0]) == 1
    if not painted.any():
        print("Split: paint the part of a mask you want to separate off.")
        return None
    mat0 = av.store.materialize(f0)
    vals = mat0[painted]
    labels_under = [int(v) for v in np.unique(vals) if v]
    if not labels_under:
        print("Split: the paint is on background; paint over part of a mask.")
        return None
    target = max(labels_under, key=lambda L: int((vals == L).sum()))   # the mask being split
    region = mat0 == target
    freed0 = painted & region
    rest0 = region & ~freed0
    if not freed0.any() or not rest0.any():
        print("Split: paint part of one mask, not all of it.")
        return None
    target_branch = next(iter(_branches_covering(av, f0, [target])), None)   # before the edit
    return _commit_split(av, f0, target, rest0, freed0, target_branch)


def _commit_split(av, f0, target, rest0, freed0, target_branch):
    """Give `freed0` a new label, propagate the split to later frames, commit; return the new label."""
    fresh = av._alloc_label()
    splits = propagate_split(lambda f: av.store.materialize(f), rest0, freed0, f0, av.T, av.scale3)
    patches, touched = [], []
    for f, (_rest, freed_f) in splits.items():
        cur = av.store.materialize(f)
        new = cur.copy()
        new[freed_f] = fresh
        p = _frame_patch(av, f, new, cur=cur)
        if p is not None:
            patches.append(p)
            touched.append(f)
    if not patches:
        print("Split: no change.")
        return None
    op = {"operation_id": f"split-{target}-r{av.store.events.next_revision()}",
          "operation_type": "split", "frame": int(f0), "branch_id": (target_branch or "split")}
    av.store.commit(op, patches=patches)               # one op, one undo
    av._refresh_seg(touched)
    # re-track the kept cell
    if target_branch and target_branch in av.branch_state:
        av.branch_state[target_branch] = {"frame": f0, "mask": rest0}
        av.current_branch = target_branch
        av._track_current()
    print(f"split mask {target}: new mask {fresh} on {len(patches)} frame(s); enroll it to track it.")
    return fresh


def apply_z_cut(av, target_label, divider_z):
    """Split a mask at plane divider_z: voxels at z >= divider_z get a new label, from this frame on."""
    f0 = av._frame()
    target = int(target_label)
    region = av.store.materialize(f0) == target
    if not region.any():
        print(f"Split in Z: no mask {target} at this frame.")
        return None
    zidx = np.arange(region.shape[0])[:, None, None]
    freed0 = region & (zidx >= int(divider_z))
    rest0 = region & (zidx < int(divider_z))
    if not freed0.any() or not rest0.any():
        print(f"Split in Z: z={int(divider_z)} leaves one side empty; pick a slice inside the cell.")
        return None
    target_branch = next(iter(_branches_covering(av, f0, [target])), None)
    return _commit_split(av, f0, target, rest0, freed0, target_branch)


def apply_xy_split_through_z(av):
    """Split a mask by a painted XY footprint applied to all Z slices, from this frame on."""
    f0 = av._frame()
    painted = np.asarray(av.draw.data[f0]) == 1
    if not painted.any():
        print("Split in XY: paint one cell's footprint (any slice) to divide the mask.")
        return None
    xy = painted.any(axis=0)                        # YX footprint over the painted slices
    mat0 = av.store.materialize(f0)
    vals = mat0[painted]
    labels_under = [int(v) for v in np.unique(vals) if v]
    if not labels_under:
        print("Split in XY: the paint is on background; paint over part of a mask.")
        return None
    target = max(labels_under, key=lambda L: int((vals == L).sum()))
    region = mat0 == target
    freed0 = region & xy[None, :, :]                # all Z
    rest0 = region & ~freed0
    if not freed0.any() or not rest0.any():
        print("Split in XY: paint part of one mask, not all of it.")
        return None
    target_branch = next(iter(_branches_covering(av, f0, [target])), None)
    return _commit_split(av, f0, target, rest0, freed0, target_branch)


# ---- division ----
def start_division(av):
    if av.current_branch is None:
        print("Division: select the parent cell first")
        return
    av.mode = "division"
    av._tx = {"kind": "division", "daughters": []}
    print("Division: click the two daughter labels.")


def cancel(av):
    av._tx = None


def on_click(av, label, frame):
    tx = getattr(av, "_tx", None)
    if not tx:
        return
    if tx["kind"] == "division":
        _division_click(av, label, frame)


def _division_click(av, label, frame):
    tx = av._tx
    if not label:
        return
    mask = av.store.materialize(frame) == label
    tx["daughters"].append((int(label), mask))
    if len(tx["daughters"]) < 2:
        print("first daughter marked; click the second")
        return
    parent = av.current_branch
    lin = av.model.roster[parent]["lineage_id"]
    child_ids = [av._next_branch_id(k) for k in range(2)]
    edges = lineage.division_edges(
        event_id=f"div-{parent}-{frame}", lineage_id=lin, parent_branch_id=parent,
        child_branch_ids=child_ids, division_frame=frame)
    for cid, (dlabel, dmask) in zip(child_ids, tx["daughters"]):
        av.model.roster[cid] = {"lineage_id": lin, "enrolled_frame": frame}
        av.branch_state[cid] = {"frame": frame, "mask": dmask}
        av._paint_identity(frame, dmask, cid)
    # no mask change; only edges and daughter states are committed
    _commit_label_edit(av, frame, av.store.materialize(frame), "division", parent,
                       edge_rows=edges,
                       state_rows=[_state(lin, child_ids[k], frame,
                                          tx["daughters"][k][0], _centroid(tx["daughters"][k][1]))
                                   for k in range(2)])
    av.current_branch = child_ids[0]
    av.mode = "review"
    av._tx = None
    print(f"division: {parent} -> {child_ids[0]} + {child_ids[1]} (lineage {lin}). {av._status_line()}")


# ---- helpers ----
def _centroid(mask):
    idx = np.argwhere(mask)
    return idx.mean(0) if idx.size else np.zeros(3)


def _state(lineage_id, branch_id, frame, object_label, seed_zyx):
    z, y, x = (float(v) for v in seed_zyx)
    return {"lineage_id": lineage_id, "branch_id": branch_id, "frame": int(frame),
            "object_label": int(object_label), "z": z, "y": y, "x": x,
            "review_status": "confirmed", "fate": "active",
            "decision_source": "human", "confidence": 1.0, "revision": 0}
