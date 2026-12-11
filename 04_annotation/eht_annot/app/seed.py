"""Seed annotation: click the centre of each cell on every Nth frame of a movie.

Seeds (t, z, y, x) autosave to stores/<movie>/seeds.csv for scripts/build_from_seeds.py. --review
checks and fixes track ids, lineage and two-cell blobs; --review --decisions steps through a list
made by scripts/make_decisions_csv.py. The data root is --data-root, else $EHT_DATA_ROOT, else the
current folder.
"""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from eht_annot.app.run import _resolve_paths, _load, _data_root, _list_samples

# scripts/ holds the builder and the track-id proposer the review uses
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


def _read_seeds(path: Path):
    """Return (Nx4 t,z,y,x array, track ids or None, parent ids or None)."""
    if not path.exists():
        return np.zeros((0, 4), dtype=float), None, None
    rows, ids, parents = [], [], []
    has_id = has_parent = False
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append([int(r["t"]), int(r["z"]), int(r["y"]), int(r["x"])])
            if r.get("track_id") not in (None, ""):
                has_id = True
                ids.append(int(float(r["track_id"])))
            else:
                ids.append(0)
            if r.get("parent_id") not in (None, ""):
                has_parent = True
                parents.append(int(float(r["parent_id"])))
            else:
                parents.append(0)
    data = np.array(rows, dtype=float).reshape(-1, 4)
    return (data,
            (np.array(ids, dtype=int) if has_id else None),
            (np.array(parents, dtype=int) if has_parent else None))


def _write_seeds(path: Path, data: np.ndarray, ids=None, parents=None):
    d = np.rint(np.asarray(data)).astype(int).reshape(-1, 4)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if ids is None:
            w.writerow(["t", "z", "y", "x"])
            for row in d:
                w.writerow([int(v) for v in row])
        elif parents is None:
            ids = np.asarray(ids, dtype=int).reshape(-1)
            w.writerow(["t", "z", "y", "x", "track_id"])
            for row, tid in zip(d, ids):
                w.writerow([int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(tid)])
        else:
            ids = np.asarray(ids, dtype=int).reshape(-1)
            parents = np.asarray(parents, dtype=int).reshape(-1)
            w.writerow(["t", "z", "y", "x", "track_id", "parent_id"])
            for row, tid, pid in zip(d, ids, parents):
                w.writerow([int(row[0]), int(row[1]), int(row[2]), int(row[3]),
                            int(tid), int(pid)])


def seeds_from_points_layer(data, ids, parents, every: int) -> list[tuple[int, int, int, int, int, int]]:
    """Points layer -> builder rows (t, track_id, z, y, x, parent_id), t in original frames."""
    d = np.asarray(data, dtype=float).reshape(-1, 4)
    ids = np.asarray(ids, dtype=int).reshape(-1)
    parents = (np.zeros(len(ids), dtype=int) if parents is None
               else np.asarray(parents, dtype=int).reshape(-1))
    if not (len(d) == len(ids) == len(parents)):
        raise ValueError(f"points/ids/parents disagree in length: "
                         f"{len(d)}/{len(ids)}/{len(parents)}")
    every = max(1, int(every))
    return [(int(round(d[i, 0])) * every, int(ids[i]), int(round(d[i, 1])),
             int(round(d[i, 2])), int(round(d[i, 3])), int(parents[i]))
            for i in range(len(d)) if ids[i] > 0]


def grid_stride(frames) -> int:
    """Frame interval the stored seed frames sit on (gcd; 0 if empty)."""
    from math import gcd
    from functools import reduce
    ts = sorted({int(t) for t in np.asarray(frames, dtype=float).reshape(-1)})
    return reduce(gcd, ts) if ts else 0


def offgrid_frames(frames, every: int) -> list[int]:
    """Stored seed frames that are not multiples of `every`."""
    every = max(1, int(every))
    return sorted({int(t) for t in np.asarray(frames, dtype=float).reshape(-1) if int(t) % every})


def parent_conflict(track_ids, parent_ids, moving, new_id: int):
    """Distinct parents of track `new_id` after the move if there are 2+, else None."""
    tid = np.asarray(track_ids, dtype=int).reshape(-1)
    par = np.nan_to_num(np.asarray(parent_ids, dtype=float)).astype(int).reshape(-1)
    moving = np.asarray(moving)
    if moving.dtype != bool:
        m = np.zeros(len(tid), dtype=bool)
        m[np.asarray(moving, dtype=int)] = True
        moving = m
    after = (tid == int(new_id)) | moving
    parents = sorted({int(p) for p in par[after] if int(p) != 0})
    return parents if len(parents) > 1 else None


def _palette(ids):
    """Stable distinct RGBA colour per track id."""
    import colorsys
    ids = np.asarray(ids, dtype=int).reshape(-1)
    out = np.zeros((len(ids), 4), dtype=float)
    for i, tid in enumerate(ids):
        h = ((int(tid) * 2654435761) % 360) / 360.0  # golden-ratio hash hue
        r, g, b = colorsys.hsv_to_rgb(h, 0.65, 1.0)
        out[i] = (r, g, b, 1.0) if tid > 0 else (0.5, 0.5, 0.5, 1.0)
    return out


# Decision mode (--decisions): step through a list made by scripts/make_decisions_csv.py.
DECISION_KINDS = ("PROPOSAL", "ANCHOR_EXISTING", "SAME_ID", "JUMP", "MANUAL")
DECISION_COLUMNS = ("item", "kind", "cell", "proposed_id", "t_from", "t_to", "z", "y", "x",
                    "instruction")
DECISION_VERDICTS = ("accept", "reject")
# t_from keeps verdicts attached when a regenerated list renumbers items; stale=1 marks orphans.
VERDICT_COLUMNS = ("item", "kind", "cell", "proposed_id", "verdict", "ts", "t_from", "stale")


def decision_key(it) -> tuple:
    """Key that matches a verdict to its item across regenerated lists."""
    return (str(it["kind"]), int(it["cell"]), int(it["proposed_id"]), int(it["t_from"]))


def decision_ids(it) -> set[int]:
    ids = {int(it["cell"])}
    if it["kind"] in ("PROPOSAL", "ANCHOR_EXISTING"):
        ids.add(int(it["proposed_id"]))
    elif it["kind"] == "MANUAL" and int(it["proposed_id"]) > 0:
        ids.add(int(it["proposed_id"]))
    return ids


def load_decisions_csv(path, every: int = 1) -> list[dict]:
    """Read and validate a decisions list; raises ValueError naming the bad line."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path}: no such file")
    every = max(1, int(every))
    items: list[dict] = []
    with open(path, newline="") as f:
        rdr = csv.DictReader(f)
        have = [c.strip() for c in (rdr.fieldnames or [])]
        missing = [c for c in DECISION_COLUMNS if c not in have]
        if missing:
            raise ValueError(f"{path.name}: missing column(s) {missing}; expected "
                             f"{','.join(DECISION_COLUMNS)} (made by scripts/make_decisions_csv.py)")
        for n, r in enumerate(rdr, start=2):
            where = f"{path.name} line {n}"
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k is not None}
            try:
                item = int(r["item"]); cell = int(r["cell"])
                pid = int(r["proposed_id"] or 0)
                t0 = int(r["t_from"]); t1 = int(r["t_to"])
                z = int(r["z"]); y = int(r["y"]); x = int(r["x"])
            except (TypeError, ValueError) as e:
                raise ValueError(f"{where}: not an integer ({e}) in {r}") from None
            kind = r["kind"]
            if kind not in DECISION_KINDS:
                raise ValueError(f"{where}: kind {kind!r} is not one of {DECISION_KINDS}")
            if item != len(items) + 1:
                raise ValueError(f"{where}: item {item} out of order, expected {len(items) + 1}")
            if cell <= 0:
                raise ValueError(f"{where}: cell must be a track id > 0 (got {cell})")
            if kind in ("PROPOSAL", "ANCHOR_EXISTING") and pid <= 0:
                raise ValueError(f"{where}: {kind} needs proposed_id > 0 (got {pid})")
            if kind == "PROPOSAL" and pid == cell:
                raise ValueError(f"{where}: PROPOSAL id {pid} equals the split-from cell")
            if t1 < t0:
                raise ValueError(f"{where}: t_to {t1} is before t_from {t0}")
            if t0 % every or t1 % every:
                raise ValueError(f"{where}: t_from/t_to {t0}/{t1} not on the every-{every} grid")
            if z < 0 or y < 0 or x < 0:
                raise ValueError(f"{where}: negative coordinate z/y/x {z}/{y}/{x}")
            it = dict(item=item, kind=kind, cell=cell, proposed_id=pid, t_from=t0,
                      t_to=t1, z=z, y=y, x=x, instruction=r["instruction"])
            # verdicts re-attach by decision_key, so keys must be unique
            dup = next((j for j in items if decision_key(j) == decision_key(it)), None)
            if dup is not None:
                raise ValueError(f"{where}: item {item} has the same key as item {dup['item']} "
                                 f"({kind} cell {cell} id {pid} t_from {t0})")
            items.append(it)
    if not items:
        raise ValueError(f"{path.name}: no items")
    return items


def read_verdicts(path) -> list[dict]:
    """Rows of decisions_<movie>.csv; unreadable rows are skipped."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                out.append(dict(item=int(r["item"]), kind=r["kind"].strip(),
                                cell=int(r["cell"]), proposed_id=int(r["proposed_id"] or 0),
                                verdict=r["verdict"].strip(), ts=(r.get("ts") or "").strip(),
                                t_from=int(r["t_from"]) if r.get("t_from") not in (None, "")
                                else -1,
                                stale=int(r.get("stale") or 0)))
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
    return out


def match_verdicts(items, rows, warn=print) -> dict[int, str]:
    """Item number -> verdict, matched by decision_key; unmatched rows are reported."""
    by_key = {decision_key(it): int(it["item"]) for it in items}
    out: dict[int, str] = {}
    for r in rows:
        if r["verdict"] not in DECISION_VERDICTS:
            continue
        key = (r["kind"], r["cell"], r["proposed_id"], r["t_from"])
        if r["t_from"] < 0:  # row without t_from: match by item number
            cand = [it for it in items if int(it["item"]) == r["item"]
                    and decision_key(it)[:3] == key[:3]]
            if len(cand) == 1:
                out[int(cand[0]["item"])] = r["verdict"]
                continue
        if key in by_key:
            out[by_key[key]] = r["verdict"]  # later rows win
        else:
            warn(f"[decide] verdict {r['verdict']} for {r['kind']} cell {r['cell']} "
                 f"id {r['proposed_id']} at frame {r['t_from']} matches no item; kept with stale=1")
    return out


def write_verdicts(path, items, verdicts: dict, now=None):
    """Rewrite the verdicts file; old rows that match no current item are kept with stale=1."""
    from datetime import datetime
    stamp = (now or datetime.now()).isoformat(timespec="seconds")
    path = Path(path)
    old_rows = read_verdicts(path)
    old = {(r["kind"], r["cell"], r["proposed_id"], r["t_from"]): (r["verdict"], r["ts"])
           for r in old_rows}
    rows = []
    for it in items:
        n = int(it["item"])
        if n not in verdicts:
            continue
        prev = old.get(decision_key(it))
        ts = prev[1] if (prev and prev[0] == verdicts[n] and prev[1]) else stamp
        rows.append([n, it["kind"], int(it["cell"]), int(it["proposed_id"]), verdicts[n], ts,
                     int(it["t_from"]), 0])
    keys_now = {decision_key(it) for it in items}
    items_by_no = {int(it["item"]): it for it in items}
    seen = set()
    for r in old_rows:
        key = (r["kind"], r["cell"], r["proposed_id"], r["t_from"])
        if key in keys_now or key in seen:
            continue
        if r["t_from"] < 0:  # row without t_from: matched by item number
            it = items_by_no.get(r["item"])
            if it is not None and decision_key(it)[:3] == key[:3]:
                continue
        seen.add(key)
        rows.append([r["item"], r["kind"], r["cell"], r["proposed_id"], r["verdict"], r["ts"],
                     r["t_from"] if r["t_from"] >= 0 else "", 1])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(VERDICT_COLUMNS)
        w.writerows(rows)


def _review_mode(movie, membrane, labels, scale4, every,
                 seeds_path, store_dir, existing, existing_ids, existing_parents=None,
                 decisions_csv=None, sample=None):
    """Review mode: fix track ids, lineage and two-cell blobs; edits autosave to seeds.csv."""
    membrane = np.asarray(membrane)
    labels = np.asarray(labels)
    z_um, xy_um = float(scale4[1]), float(scale4[2])  # from the movie's manifest_recon.json
    if len(existing) == 0:
        print("[review] no seeds to review; seed the movie first.")
        return
    mem_disp = membrane[::every]

    ids = existing_ids
    if ids is None:
        import pandas as pd
        import propose_ids
        df = pd.DataFrame(existing.astype(int), columns=["t", "z", "y", "x"])
        ids = propose_ids.propose(df, xy_um, z_um, 15.0, 1)["track_id"].to_numpy()
        print(f"[review] proposed {len(set(int(i) for i in ids))} track ids; the review saves "
              f"them to {seeds_path.name}.")
    ids = np.asarray(ids, dtype=int).reshape(-1)

    parents = existing_parents
    if parents is None:
        parents = np.zeros(len(ids), dtype=int)
    parents = np.asarray(parents, dtype=int).reshape(-1)

    # links pinned by hand are exempt from the motion vetoes below, so load them first
    progress_path = store_dir / "review_progress.json"

    def _load_pinned():
        try:
            import json
            return {str(s) for s in json.loads(progress_path.read_text()).get("pinned_links", [])}
        except Exception:
            return set()

    pinned_links = _load_pinned()

    ids_as_loaded = ids.copy()
    motion_cap = 8.0  # um
    # new track id -> (track it was split from, first frame of the new piece)
    split_of: dict[int, tuple[int, int]] = {}
    try:
        import pandas as _pd
        import propose_ids as _P
        _fr = _pd.DataFrame({"t": existing[:, 0].astype(int), "z": existing[:, 1].astype(int),
                             "y": existing[:, 2].astype(int), "x": existing[:, 3].astype(int),
                             "track_id": ids})
        _tot, _flow, _gmed = [], None, None
        for _ in range(24):
            # population median step is measured once, on the ids as loaded
            _fr, _brk, _flow, _gmed = _P.enforce_motion(_fr, xy_um, z_um,
                                                        flow_xy=_flow, global_med=_gmed,
                                                        pinned=pinned_links, verbose=False)
            _tot += _brk
            if not _brk:
                break
        if _gmed:
            # one cap per movie, scaled from the population median step
            motion_cap = max(6.0, 2.8 * float(_gmed))
            print(f"[review] motion cap for this movie: {motion_cap:.1f} µm "
                  f"(2.8 x the {_gmed:.1f} µm median step)")
        if _tot:
            ids = _fr["track_id"].to_numpy().astype(int)
            for _new in sorted(set(int(i) for i in ids) - set(int(i) for i in ids_as_loaded)):
                _m = ids == _new
                _parents = set(int(i) for i in ids_as_loaded[_m])
                if len(_parents) == 1:
                    split_of[_new] = (_parents.pop(), int(existing[_m, 0].min()))
            print(f"[review] split {len(_tot)} link(s) above the motion cap:")
            for _k, _tt, _s, _why in _tot[:10]:
                print(f"[review]    cell {_k} at f{_tt // every}: {_s:.1f} µm ({_why})")
            if len(_tot) > 10:
                print(f"[review]    ... +{len(_tot) - 10} more")
            print("[review] revert all undoes these splits; Assign rejoins one.")
    except Exception as _e:
        print(f"[review] motion check skipped ({_e})")

    disp = existing.astype(float).copy()
    if every > 1 and len(disp):
        disp[:, 0] = disp[:, 0] // every  # original frame -> displayed index

    def _mask_under(rows_orig):
        out = np.zeros(len(rows_orig), dtype=np.int64)
        for i, r in enumerate(np.asarray(rows_orig).astype(int)):
            t, z, y, x = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            if (0 <= t < labels.shape[0] and 0 <= z < labels.shape[1]
                    and 0 <= y < labels.shape[2] and 0 <= x < labels.shape[3]):
                out[i] = int(labels[t, z, y, x])
        return out

    try:
        pt_mask = _mask_under(existing)
    except Exception as e:
        pt_mask = np.zeros(len(existing), dtype=np.int64)
        print(f"[review] mask lookup unavailable ({e}); diagnostics off.")

    import napari
    v = napari.Viewer(ndisplay=2, title=f"EHT review: {movie}")
    v.add_image(mem_disp, name="membrane", colormap="gray", scale=scale4)
    lab_disp = labels[::every]
    try:
        seg = v.add_labels(lab_disp, name="cell masks (V to toggle)", scale=scale4, opacity=0.35)
    except Exception as e:
        seg = None
        print(f"[review] mask layer skipped ({e})")
    trk = np.column_stack([ids, disp[:, 0], disp[:, 1], disp[:, 2], disp[:, 3]]).astype(float)
    try:
        v.add_tracks(trk, name="trajectories", scale=scale4)
    except Exception as e:
        print(f"[review] trajectory layer skipped ({e})")
    pts = v.add_points(disp, name="seeds", ndim=4, size=12, scale=scale4,
                       face_color=_palette(ids), border_color="white",
                       features={"track_id": ids, "parent_id": parents},
                       text={"string": "{track_id}", "color": "white", "size": 8})
    pts.mode = "select"

    def _activate_seeds():
        """Make the seeds the active layer (napari sends 2 / 3 / Delete to the active layer)."""
        try:
            v.layers.selection.active = pts
        except Exception:
            pass

    # ---- cell-by-cell focus ----

    def _load_done():
        try:
            import json
            return {int(i) for i in json.loads(progress_path.read_text()).get("reviewed", [])}
        except Exception:
            return set()

    def _load_mask_decided():
        """Blobs already decided in the mask pass, keyed '<t>:<mask>'."""
        try:
            import json
            return {str(s) for s in json.loads(progress_path.read_text()).get("mask_decided", [])}
        except Exception:
            return set()

    def _save_done():
        try:
            import json
            progress_path.write_text(json.dumps(
                {"reviewed": sorted(done), "mask_decided": sorted(mask_decided),
                 "pinned_links": sorted(pinned_links)}, indent=1))
        except Exception as e:
            print(f"[review] could not write {progress_path.name}: {e}")

    done = _load_done()
    mask_decided = _load_mask_decided()
    focus = {"tid": None}

    decision = {"on": False, "items": [], "verdicts": {}, "i": None, "full": False,
                "layer": None, "path": None, "seg_was": True, "seg_hidden": False,
                "entry_ids": None}

    def _decision_item():
        i = decision["i"]
        return decision["items"][i] if (decision["on"] and i is not None) else None

    def _decision_filter_on():
        return decision["on"] and not decision["full"] and decision["i"] is not None

    def _decision_keep_ids():
        """Ids drawn in decision mode: the item's, any made since entering it, the focused cell."""
        it = _decision_item()
        if it is None:
            return set()
        keep = set(decision_ids(it))
        entry = decision.get("entry_ids")
        if entry is not None:
            keep |= {int(i) for i in _ids_now() if int(i) > 0} - entry
        if focus["tid"] is not None:
            keep.add(int(focus["tid"]))
        return keep

    def _ids_now():
        return np.asarray(pts.features["track_id"]).astype(int)

    def _track_list():
        return sorted({int(t) for t in _ids_now() if int(t) > 0})

    def _apply_focus():
        cur = _ids_now()
        cols = _palette(cur)
        sizes = np.full(len(cur), 12.0)
        tid = focus["tid"]
        keep = sorted(_decision_keep_ids()) if _decision_filter_on() else None
        if keep is not None:
            vis = np.isin(cur, keep)
            try:
                sel = [int(i) for i in pts.selected_data if 0 <= int(i) < len(cur)]
                if sel:
                    vis[sel] = True
            except Exception:
                pass
            cols[~vis, 3] = 0.0
            sizes[vis] = 17.0
        elif tid is not None:
            vis = (cur == int(tid))
            m = vis
            # unfocused seeds are dimmed but stay clickable for merge / swap
            cols[~m, 3] = 0.35
            sizes[~m] = 9.0
            sizes[m] = 17.0
        else:
            vis = np.ones(len(cur), bool)
        pts.face_color = cols
        pts.size = sizes
        if decision["on"]:
            try:
                pts.shown = vis if keep is not None else np.ones(len(cur), bool)
            except Exception:
                pass
        try:  # newer napari only
            tcol = np.tile(np.array([1.0, 1.0, 1.0, 1.0]), (len(cur), 1))
            if keep is not None:
                tcol[~vis, 3] = 0.0
            elif tid is not None:
                tcol[cur != int(tid), 3] = 0.0
            pts.text.color = tcol
        except Exception:
            pass
        pts.refresh()
        try:
            lay = v.layers["trajectories"]
            d = np.asarray(pts.data)
            m = vis
            sub = np.column_stack([cur[m], d[m, 0], d[m, 1], d[m, 2], d[m, 3]]).astype(float)
            sub = sub[np.lexsort((sub[:, 1], sub[:, 0]))]  # napari wants (id, t) order
            if len(sub) >= 2:
                lay.data = sub
                lay.visible = True
            else:
                lay.visible = False
        except Exception as e:
            print(f"[review] trajectory focus skipped ({e})")

    # ---- diagnostics ----
    # Cellpose ids only partly persist across frames, so a mask-id change alone is not a swap.
    def _diag_ok():
        return len(pt_mask) == len(np.asarray(pts.data))

    def _orig_t_all():
        return (np.rint(np.asarray(pts.data)[:, 0]).astype(int) * every)

    def _collisions():
        """(t, mask, track ids) where 2+ tracks share one mask in one frame."""
        if not _diag_ok():
            return []
        cur, ot = _ids_now(), _orig_t_all()
        seen, out = {}, []
        for i in range(len(cur)):
            if pt_mask[i] <= 0:
                continue
            seen.setdefault((int(ot[i]), int(pt_mask[i])), set()).add(int(cur[i]))
        for (t, mk), trs in sorted(seen.items()):
            if len(trs) > 1:
                out.append((t, mk, sorted(trs)))
        return out

    def _frame_steps(idx, ot_arr, d_arr):
        """(frames, centroids, steps) for one track, using propose_ids.frame_steps."""
        idx = list(idx)
        t_arr = np.array([int(ot_arr[i]) for i in idx])
        pos = np.asarray(d_arr)[idx][:, 1:]
        import propose_ids as _P
        frames, cen, st = _P.frame_steps(t_arr, pos, np.asarray(scale4[1:], dtype=float))
        return [int(f) for f in frames], cen, st

    def _dupe_frames(tid):
        """Frames where the track has 2+ seeds: (same-mask frames, separate-mask frames)."""
        if not _diag_ok():
            return [], []
        cur, ot = _ids_now(), _orig_t_all()
        idx = np.where(cur == int(tid))[0]
        same, split = [], []
        for t in sorted({int(ot[i]) for i in idx}):
            here = [i for i in idx if int(ot[i]) == t]
            if len(here) < 2:
                continue
            masks = {int(pt_mask[i]) for i in here if pt_mask[i] > 0}
            (split if len(masks) > 1 else same).append(t)
        return same, split

    def _flagged():
        if not _diag_ok():
            return set()
        bad = {t for _, _, trs in _collisions() for t in trs}
        cur, ot = _ids_now(), _orig_t_all()
        bad |= {int(cur[i]) for i in range(len(cur)) if pt_mask[i] <= 0}
        d = np.asarray(pts.data)
        for tid in {int(t) for t in cur if int(t) > 0}:
            if _dupe_frames(tid)[1]:  # id on two separate masks
                bad.add(tid)
            idx = np.where(cur == tid)[0]
            if len(idx) < 2:
                continue
            idx = idx[np.argsort(ot[idx])]
            _, _, st = _frame_steps(idx, ot, d)
            if len(st) and np.any(st >= motion_cap):
                bad.add(tid)
        return bad

    # printed frame numbers are slider positions (original frame // every)
    def _f(t_orig):
        return f"f{int(t_orig) // every}"

    def _collect_issues(tid):
        """Flags for one cell as (t_orig, message): returns (hard, soft, benign, seq)."""
        cur, ot = _ids_now(), _orig_t_all()
        d = np.asarray(pts.data)
        idx = np.where(cur == int(tid))[0]
        idx = idx[np.argsort(ot[idx])]
        seq = [(int(ot[i]), int(pt_mask[i])) for i in idx]
        hard, soft, benign = [], [], []
        if not seq:
            return hard, soft, benign, seq
        for t, mk, trs in [(t, m, tr) for t, m, tr in _collisions() if int(tid) in tr]:
            other = [x for x in trs if x != int(tid)]
            # fine if the mask really holds two cells: the build splits it
            soft.append((t, f"{_f(t)} check: mask {mk} is also claimed by {other}; fine if it "
                            f"holds more than one cell."))
        _same, _split = _dupe_frames(tid)
        for t in _split:
            hard.append((t, f"{_f(t)} problem: this id is on two separate masks; fork the seed "
                            f"that does not belong."))
        for t in _same:
            soft.append((t, f"{_f(t)} check: two seeds of this cell on one mask; fine if both mark "
                            f"the same cell."))
        for t, m in seq:
            if m <= 0:
                soft.append((t, f"{_f(t)} check: seed on empty space (no mask)."))

        # a step over the motion cap with seeds after it: the track may have jumped to a neighbour
        try:
            _frames, _cen, steps = _frame_steps(idx, ot, d)
            if len(steps):
                med = float(np.median(steps))
                for k, s in enumerate(steps):
                    if s >= motion_cap:
                        t_at = int(_frames[k + 1])
                        after = sum(1 for i in idx if int(ot[i]) >= t_at)
                        msg = (f"jumped {s:.1f} µm (typical step {med:.1f} µm), {after} seed(s) "
                               f"after it; if the cell ended here, cut the track there (s).")
                        (hard if after >= 3 else soft).append(
                            (t_at, f"{_f(t_at)} {'problem' if after >= 3 else 'check'}: " + msg))
        except Exception:
            pass
        prev = None
        for t, m in seq:
            if prev is not None and m > 0 and prev > 0 and m != prev:
                try:
                    still = bool((labels[t] == prev).any())
                except Exception:
                    still = False
                if still:
                    soft.append((t, f"{_f(t)} check: left mask {prev} for {m} while {prev} "
                                    f"still exists."))
                else:
                    benign.append(t)
            if m > 0:
                prev = m
        try:
            t_end = int(ot[idx[-1]]); t_last = int(labels.shape[0]) - 1
            cont = [n for n, (par, _tt) in split_of.items() if par == int(tid)]
            if t_end < t_last - every and len(idx) >= 3:
                if cont:
                    soft.append((t_end, f"{_f(t_end)} check: ends where the motion check split it; "
                                        f"continues as track {sorted(cont)} (Assign rejoins it)."))
                else:
                    soft.append((t_end, f"{_f(t_end)} check: ends, but the movie runs to "
                                        f"{_f(t_last)}; did the cell leave or did tracking stop?"))
        except Exception:
            pass
        return hard, soft, benign, seq

    def _report_cell(tid):
        if not _diag_ok():
            print("         (diagnostics off: the seed set changed since load)"); return
        hard, soft, benign, seq = _collect_issues(tid)
        if not seq:
            return
        print("         mask under each seed: "
              + "  ".join(f"{_f(t)}:{m if m>0 else '.'}" for t, m in seq)
              + "   (f# = frame slider position)")

        CAP = 6
        if hard or soft:
            shown = (hard + soft)[:CAP]
            for _t, s in shown:
                print("         " + s)
            extra = len(hard) + len(soft) - len(shown)
            if extra > 0:
                print(f"         ... +{extra} more")
            print(f"         (j walks these {len(hard) + len(soft)} spot(s))")
        else:
            print("         clean: no shared mask, no duplicate frame, no empty seed.")
        if benign:
            print(f"         (mask id also changes at {[_f(t) for t in benign]}, where the "
                  f"old mask ends)")

    def _goto(tid, announce=True, move_view=True):
        """Focus a cell; move_view=False keeps the current frame and z."""
        tl = _track_list()
        if not tl:
            print("[review] no tracks."); return
        tid = int(tid)
        if tid not in tl:
            print(f"[review] no track {tid} (ids {tl[0]}..{tl[-1]})"); return
        if decision["on"]:
            # decision mode: keep the item's frame, plane and camera
            move_view = False
        focus["tid"] = tid
        _apply_focus()
        if decision["on"]:
            _decision_masks_now()
        try:
            _set_status()  # defined later, with the nav dock
        except NameError:
            pass
        cur = _ids_now(); d = np.asarray(pts.data)
        m = (cur == tid)
        f0, f1 = int(d[m, 0].min()), int(d[m, 0].max())
        if move_view:
            try:
                v.dims.set_current_step(0, f0)
            except Exception:
                pass
            try:
                # centre and zoom on the cell's seeds in its first frame
                m0 = m & (d[:, 0].astype(int) == f0)
                c = d[m0].mean(axis=0) if m0.any() else d[m].mean(axis=0)
                v.camera.center = (float(c[1]) * scale4[1],
                                   float(c[2]) * scale4[2],
                                   float(c[3]) * scale4[3])
                span_um = max(float(np.ptp(d[m, 3])) * scale4[3],
                              float(np.ptp(d[m, 2])) * scale4[2], 8.0) + 25.0
                v.camera.zoom = max(1.0, 900.0 / span_um)
                v.dims.set_current_step(1, int(round(float(c[1]))))
            except Exception:
                pass
        if announce:
            i = tl.index(tid) + 1
            flag = "reviewed" if tid in done else "not reviewed"
            print(f"[review] cell {i}/{len(tl)} (track id {tid}), {flag}\n"
                  f"         {int(m.sum())} seeds, frames f{f0}-f{f1}, "
                  f"done {len(done)}/{len(tl)}")
            _report_cell(tid)

    issue_cursor = {"tid": None, "k": 0}

    def jump_issue(_v=None):
        tid = focus.get("tid")
        if tid is None:
            print("[review] focus a cell first (f, n or b)."); return
        if not _diag_ok():
            print("[review] diagnostics off: the seed set changed since load."); return
        hard, soft, _benign, _seq = _collect_issues(int(tid))
        items = hard + soft
        if not items:
            print(f"[review] cell {tid}: nothing flagged."); return
        if issue_cursor["tid"] != int(tid):
            issue_cursor["tid"], issue_cursor["k"] = int(tid), 0
        k = issue_cursor["k"] % len(items)
        issue_cursor["k"] = k + 1
        t_orig, msg = items[k]
        fr = int(t_orig) // every
        try:
            v.dims.set_current_step(0, fr)
        except Exception:
            pass
        cur = _ids_now(); dd = np.asarray(pts.data)
        m = (cur == int(tid)) & (dd[:, 0].astype(int) == fr)
        if not m.any():
            m = (cur == int(tid))
        try:
            c = dd[m].mean(axis=0)
            v.camera.center = (float(c[1]) * scale4[1],
                               float(c[2]) * scale4[2],
                               float(c[3]) * scale4[3])
            v.dims.set_current_step(1, int(round(float(c[1]))))
        except Exception:
            pass
        print(f"[review] issue {k + 1}/{len(items)} on cell {tid}: {msg}")

    def _step(delta, skip_done=False):
        tl = _track_list()
        if not tl:
            return
        if focus["tid"] is None or focus["tid"] not in tl:
            _goto(tl[0]); return
        i = tl.index(focus["tid"])
        for _ in range(len(tl)):
            i = (i + delta) % len(tl)
            if not skip_done or tl[i] not in done:
                _goto(tl[i]); return
        print("[review] every cell is marked reviewed.")

    def _refresh():
        """Re-render points, decision masks and the watershed preview after any edit."""
        _apply_focus()
        if decision["on"]:
            _decision_masks_now()
        _preview_now()

    def _pin_user_links(d, cur):
        """Pin over-cap links made by hand so the motion vetoes keep them on reopen."""
        try:
            import propose_ids as _P
            sc = np.array([z_um, xy_um, xy_um], float)
            cap = motion_cap
            before = len(pinned_links)
            for k in {int(x) for x in cur if x > 0}:
                idx = np.where(cur == k)[0]
                idx = idx[np.argsort(d[idx, 0])]
                if len(idx) < 2:
                    continue
                # same per-frame steps the vetoes measure
                t_k = d[idx][:, 0].astype(int)
                frames, _cen, st = _P.frame_steps(t_k, d[idx][:, 1:].astype(float), sc)
                for j, s in enumerate(st):
                    if s < cap:
                        continue
                    a = idx[t_k == frames[j]]
                    b = idx[t_k == frames[j + 1]]
                    for x in a:
                        for y in b:
                            pinned_links.add(_P.link_key(d[x], d[y]))
            if len(pinned_links) > before:
                _save_done()
                print(f"[review]   pinned {len(pinned_links) - before} hand-made link(s) above "
                      f"the {cap:.1f} µm cap; they are kept on reopen.")
        except Exception as e:
            print(f"[review] could not pin hand-made links ({e})")

    def _table_now():
        return (np.asarray(pts.data).copy(),
                np.asarray(pts.features["track_id"]).astype(int).copy(),
                np.asarray(pts.features["parent_id"]).astype(int).copy())

    # table as last saved: the undo snapshot for clicks (the data event fires after the change)
    committed = {"table": None}

    def _save(*_):
        d = np.rint(np.asarray(pts.data)).astype(int).reshape(-1, 4)
        cur = np.asarray(pts.features["track_id"]).astype(int)
        par = np.asarray(pts.features["parent_id"]).astype(int)
        if every > 1 and len(d):
            d = d.copy(); d[:, 0] = d[:, 0] * every  # displayed -> original frame
        _write_seeds(seeds_path, d, cur, par)
        committed["table"] = _table_now()
        _pin_user_links(d, cur)

    # ---- undo (Ctrl-Z, this session) and revert (timestamped snapshot on disk) ----
    from datetime import datetime as _dt
    _snap = store_dir / f"seeds.before_review_{_dt.now():%Y%m%d-%H%M%S}.csv"
    try:
        # snapshot the ids as loaded, before the vetoes, so revert also undoes them
        _write_seeds(_snap, existing, ids_as_loaded, parents)
        print(f"[review] revert point saved -> {_snap.name}")
    except Exception as e:
        print(f"[review] could not save a revert point: {e}")

    undo_stack = []
    muted = {"on": False}

    def _push_undo(what="", item=None, table=None):
        # item: its verdict is cleared on undo; table: snapshot to push instead of the live table
        try:
            d, tid, par = table if table is not None else _table_now()
            undo_stack.append((np.asarray(d).copy(), np.asarray(tid).astype(int).copy(),
                               np.asarray(par).astype(int).copy(), what, item))
            del undo_stack[:-200]
        except Exception:
            pass

    def _restore(d, tid, par):
        import pandas as _pd
        muted["on"] = True  # not a hand edit
        try:
            pts.data = d
            pts.features = _pd.DataFrame({"track_id": np.asarray(tid).astype(int),
                                          "parent_id": np.asarray(par).astype(int)})
        finally:
            muted["on"] = False
        nonlocal pt_mask
        rows = np.rint(np.asarray(pts.data)).astype(int).copy()
        if every > 1 and len(rows):
            rows[:, 0] = rows[:, 0] * every
        try:
            pt_mask = _mask_under(rows)
        except Exception:
            pass
        n_pts["n"] = len(np.asarray(pts.data))
        _refresh()
        _save()

    def _undo(*_):
        if not undo_stack:
            print("[review] nothing to undo (this session)."); return
        d, tid, par, what, item = undo_stack.pop()
        _restore(d, tid, par)
        print(f"[review] undid: {what or 'last edit'}  ({len(undo_stack)} left)")
        if item is not None:
            _decision_undo_hook(item)

    def revert_all():
        if not _snap.exists():
            print("[review] no snapshot to revert to."); return
        import pandas as _pd
        s = _pd.read_csv(_snap)
        d = s[["t", "z", "y", "x"]].to_numpy(float).copy()
        if every > 1 and len(d):
            d[:, 0] = d[:, 0] // every
        tid = (s["track_id"].to_numpy() if "track_id" in s.columns
               else np.zeros(len(s), int))
        par = (s["parent_id"].to_numpy() if "parent_id" in s.columns
               else np.zeros(len(s), int))
        _push_undo("revert to review start")
        _restore(d, np.nan_to_num(tid).astype(int), np.nan_to_num(par).astype(int))
        print(f"[review] reverted to {_snap.name} ({len(s)} seeds). Ctrl-Z undoes the revert.")

    from magicgui import magicgui

    @magicgui(new_id={"label": "correct id", "min": 1, "max": 100000},
              call_button="Assign selected to id")
    def assign(new_id: int = 1):
        sel = list(pts.selected_data)
        if not sel:
            print("[review] select points first."); return
        # refuse now what the build would refuse: two parents on one track
        f = pts.features.copy()
        clash = parent_conflict(f["track_id"], f["parent_id"], sel, int(new_id))
        if clash:
            msg = (f"refused: id {int(new_id)} would get parents {clash}; a track has one parent "
                   f"(set parent first, or fork to a new id).")
            print(f"[review] {msg}")
            try:
                status.value = msg
            except Exception:
                pass
            return
        _push_undo(f"assign {len(sel)} point(s) -> id {int(new_id)}")
        f.loc[sel, "track_id"] = int(new_id); pts.features = f
        _refresh(); _save()  # features edits fire no data event
        print(f"[review] set {len(sel)} point(s) -> id {new_id}")

    @magicgui(call_button="Fork selected to a new id")
    def fork():
        sel = list(pts.selected_data)
        if not sel:
            print("[review] select points first."); return
        cur = np.asarray(pts.features["track_id"]).astype(int)
        new = int(cur.max()) + 1 if len(cur) else 1
        _push_undo(f"fork {len(sel)} point(s) -> new id {new}")
        f = pts.features.copy(); f.loc[sel, "track_id"] = new; pts.features = f

        # carry the split forward through later frames where the source id still has 2+ seeds
        carried = []
        try:
            src_ids = {int(cur[i]) for i in sel}
            if len(src_ids) == 1:
                src = src_ids.pop()
                d = np.asarray(pts.data)
                ot = _orig_t_all()
                sc = np.asarray(scale4[1:], dtype=float)
                ref_t = max(int(ot[i]) for i in sel)
                ref_p = d[[i for i in sel if int(ot[i]) == ref_t]][:, 1:].mean(axis=0)
                f2 = pts.features.copy()
                for t in sorted({int(x) for x in ot if int(x) > ref_t}):
                    ids_now = np.asarray(f2["track_id"]).astype(int)
                    idx = [i for i in range(len(ids_now))
                           if int(ot[i]) == t and ids_now[i] == src]
                    if len(idx) < 2:
                        break
                    j = idx[int(np.argmin([float(np.linalg.norm((d[i][1:] - ref_p) * sc))
                                           for i in idx]))]
                    f2.loc[j, "track_id"] = new
                    ref_p = d[j][1:]
                    carried.append(t)
                if carried:
                    pts.features = f2
        except Exception as e:
            print(f"[review] could not carry the split forward: {e}")

        _refresh(); _save()
        print(f"[review] forked {len(sel)} point(s) -> new id {new}")
        if carried:
            print(f"[review]   carried forward to {[_f(t) for t in carried]}")
        else:
            print("[review]   nothing to carry forward.")

    # lineage: each daughter's parent_id = the parent track id (0 = root)
    @magicgui(child_id={"label": "child id", "min": 1, "max": 100000},
              parent_id={"label": "parent id", "min": 0, "max": 100000},
              call_button="Set parent for child track")
    def set_parent(child_id: int = 1, parent_id: int = 0):
        tid = np.asarray(pts.features["track_id"]).astype(int)
        m = (tid == int(child_id))
        if not m.any():
            print(f"[review] no points on track {child_id}."); return
        _push_undo(f"set parent of {int(child_id)} -> {int(parent_id)}")
        f = pts.features.copy(); f.loc[m, "parent_id"] = int(parent_id); pts.features = f
        _save()
        print(f"[review] track {child_id} -> parent {parent_id} ({int(m.sum())} pts)")
        _preview_now()

    def _refuse_two_parents(clash, what, onto=None):
        if not clash:
            return False
        tgt = f"track {int(onto)}" if onto is not None else "a track"
        msg = f"refused: {what} would give {tgt} parents {clash}; a track has one parent."
        print(f"[review] {msg}")
        try:
            status.value = msg
        except Exception:
            pass
        return True

    def _swap_conflict(f, cur, a, b, id_a, id_b):
        """Parent conflict after trading the `a` rows (id_a) with the `b` rows (id_b)."""
        cur = np.asarray(cur, dtype=int)
        return (parent_conflict(np.where(a, -1, cur), f["parent_id"], b, int(id_a))
                or parent_conflict(np.where(b, -1, cur), f["parent_id"], a, int(id_b)))

    # ---- navigation ----
    def _nav_next():
        _step(+1)

    def _nav_prev():
        _step(-1)

    def mark_reviewed():
        tid = focus["tid"]
        if tid is None:
            print("[review] focus a cell first."); return
        done.add(int(tid)); _save_done()
        _step(+1, skip_done=True)

    def next_flagged():
        fl = sorted(_flagged())
        if not fl:
            print("[review] nothing flagged.")
            return
        curf = focus["tid"]
        _goto(next((t for t in fl if curf is None or t > curf), fl[0]))

    def show_all():
        focus["tid"] = None
        _apply_focus()
        _set_status()
        print(f"[review] showing all {len(_track_list())} cells.")

    def reset_marks():
        done.clear(); _save_done(); _set_status()
        print("[review] cleared all reviewed marks.")

    from magicgui.widgets import Container, PushButton, SpinBox, Label

    def _b(text, cb, tip=""):
        w = PushButton(text=text)
        w.changed.connect(lambda *_: cb())
        if tip:
            w.tooltip = tip
        return w

    status = Label(value="")

    def _set_status():
        if decision["on"]:
            status.value = _decision_status_text()
            return
        tl = _track_list()
        tid = focus["tid"]
        if tid is None:
            status.value = f"all cells: {len(tl)} total, {len(done)} reviewed"
            return
        i = tl.index(tid) + 1 if tid in tl else 0
        flag = "flagged" if tid in _flagged() else "clean"
        tick = "reviewed" if tid in done else "not reviewed"
        status.value = (f"cell {i}/{len(tl)}, id {tid}, {flag}, {tick}\n"
                        f"{len(done)}/{len(tl)} reviewed")

    _cell_id = SpinBox(value=1, min=1, max=100000, name="cell")
    nav = Container(layout="vertical", labels=False, widgets=[
        status,
        Container(layout="horizontal", labels=False, widgets=[
            _b("flagged", next_flagged, "f: next flagged cell"),
            _b("done", mark_reviewed, "k: mark reviewed, go to the next unreviewed cell"),
        ]),
        Container(layout="horizontal", labels=False, widgets=[
            _b("prev", _nav_prev, "b"),
            _b("next", _nav_next, "n"),
            _b("all", show_all, "g: show every cell"),
        ]),
        Container(layout="horizontal", labels=False, widgets=[
            _cell_id,
            _b("go", lambda: _goto(int(_cell_id.value)), "jump to this cell id"),
            _b("reset marks", reset_marks, "clear every reviewed mark; seeds are unchanged"),
        ]),
        Container(layout="horizontal", labels=False, widgets=[
            _b("next blob", lambda: next_blob(),
               "c: next blob holding 2+ seeds; turns the watershed preview on"),
            _b("one cell", lambda: unify_blob(),
               "u: one cell; unify the ids so the mask is not cut"),
            _b("two cells", lambda: keep_blob(),
               "y: two cells; keep the split"),
        ]),
        Container(layout="horizontal", labels=False, widgets=[
            _b("new-cell mode", lambda: toggle_new_cell(),
               "a: a new seed starts its own cell instead of joining the focused one"),
        ]),
        Container(layout="horizontal", labels=False, widgets=[
            _b("cut here", lambda: cut_here(),
               "s: seeds of this cell from this frame on get a new id"),
            _b("merge selected", lambda: merge_selected(),
               "m: the selected point's track joins this cell"),
            _b("swap here", lambda: swap_here(),
               "x: this and the selected cell trade ids from this frame on"),
        ]),
        Container(layout="horizontal", labels=False, widgets=[
            # lambda: _toggle_preview is defined below
            _b("watershed", lambda: _toggle_preview(), "w: preview the build's masks on this frame"),
            _b("undo", _undo, "Ctrl-Z: undo the last edit of this session"),
            _b("revert all", revert_all, "restore seeds.csv as it was when the review opened"),
        ]),
    ])
    v.window.add_dock_widget(
        nav, name="cells (f n b k g, s cut, m merge, x swap, v masks)", area="left")

    # identity corrections dock
    fixes = Container(layout="vertical", labels=False,
                      widgets=[assign, fork, set_parent])
    v.window.add_dock_widget(fixes, name="fix identity", area="right")

    def _toggle_masks(_v=None):
        if _decision_filter_on():
            lay = decision["layer"]
            if lay is not None and lay in v.layers:
                lay.visible = not lay.visible
            _activate_seeds()
            return
        if seg is None:
            return
        if preview["on"] and not seg.visible:
            _toggle_preview()
            return
        seg.visible = not seg.visible

    # ---- live watershed preview of the current frame (nothing is written) ----
    preview = {"on": False, "layer": None, "cp_was": True}

    def _show_preview_mask(out):
        """Write the preview layer; every preview path ends here so no stale frame is shown."""
        if _decision_filter_on():
            keep = sorted(_decision_keep_ids())
            out = np.asarray(out).copy()
            out[~np.isin(out, keep)] = 0
        if preview["layer"] is None or preview["layer"] not in v.layers:
            preview["layer"] = v.add_labels(
                out, name="watershed preview (this frame)", scale=scale4[1:], opacity=0.55)
            _activate_seeds()  # add_labels makes the new layer active
        else:
            preview["layer"].data = out
        preview["layer"].visible = True

    def _blank_preview():
        if preview["layer"] is not None and preview["layer"] in v.layers:
            _show_preview_mask(np.zeros(np.asarray(preview["layer"].data).shape, dtype=np.uint32))

    def _preview_failed(exc):
        msg = f"preview failed: {exc}"
        print(f"[preview] {msg}")
        try:
            status.value = msg
        except Exception:
            pass
        try:
            from napari.utils.notifications import show_error
            show_error(f"[preview] {msg}")
        except Exception:
            pass

    def _preview_now(*_):
        if not preview["on"]:
            return
        try:
            import build_from_seeds as _BB
            ti = int(v.dims.current_step[0])
            t_orig = ti * every
            if not (0 <= t_orig < labels.shape[0]):
                _blank_preview()
                return
            # all seeds in builder frames: tracks seeded elsewhere have interpolated markers here
            seeds_all = seeds_from_points_layer(pts.data, _ids_now(),
                                                pts.features["parent_id"], every)
            _lab_t = np.asarray(labels[t_orig])
            if not seeds_all:
                print("[preview] no seeds yet")
                _show_preview_mask(np.zeros(_lab_t.shape, dtype=np.uint32))
                return
            n_here = sum(1 for r in seeds_all if r[0] == t_orig)
            # same settings and blob confinement as the CLI build (BUILD_DEFAULTS)
            out = _BB.preview_frame_labels(np.asarray(membrane[t_orig]), seeds_all, t_orig,
                                           foreground_zyx=_lab_t > 0, blobs_zyx=_lab_t,
                                           n_frames=int(labels.shape[0]),
                                           xy_um=xy_um, z_um=z_um)
            _show_preview_mask(out)
            n_masks = len(set(np.unique(out))) - 1
            if not n_masks:
                print(f"[preview] no cells on this frame ({_f(t_orig)})")
                return
            print(f"[preview] {_f(t_orig)}: {n_here} seed(s) here, {n_masks} cell mask(s) "
                  f"including interpolated tracks")
            if not n_here:
                print("[preview]   no seed on this frame: the build interpolates it and "
                      "--interp-mode lap may change its ids.")
        except Exception as e:
            _blank_preview()
            _preview_failed(e)

    def _cellpose_layer():
        try:
            return v.layers["cell masks (V to toggle)"]
        except Exception:
            return None

    def _toggle_preview(_v=None):
        preview["on"] = not preview["on"]
        # only one label layer visible at a time; stacked layers read as extra segments
        cp = _cellpose_layer()
        if preview["on"]:
            if cp is not None:
                preview["cp_was"] = bool(cp.visible)
                cp.visible = False
            print("[preview] on: the build's watershed masks for this frame (Cellpose layer "
                  "hidden; w to stop).")
            _preview_now()
        else:
            if preview["layer"] is not None and preview["layer"] in v.layers:
                preview["layer"].visible = False
            if cp is not None:
                cp.visible = preview.get("cp_was", True)
            print("[preview] off.")

    try:
        v.dims.events.current_step.connect(_preview_now)
    except Exception:
        pass

    # ---- mask pass: for each blob claimed by 2+ seeds, one cell or two? ----
    # A blob is cut only where the seeds inside it carry different track ids.
    new_cell_mode = {"on": False}
    mask_focus = {"key": None}

    def _report_blob_pieces(t, mk):
        try:
            if not preview["on"] or preview["layer"] is None:
                return
            out = np.asarray(preview["layer"].data)
            blob = np.asarray(labels[t]) == mk
            vals = [int(x) for x in np.unique(out[blob]) if x > 0]
            keep = [x for x in vals if int(((out == x) & blob).sum()) >= 30]
            print(f"[preview]   the watershed makes {len(keep)} piece(s) in this blob: {keep}")
        except Exception:
            pass

    def _show_preview():
        try:
            if not preview["on"]:
                _toggle_preview()
            else:
                _preview_now()
        except Exception:
            pass

    def _blobs_needing_a_call():
        """(t, mask, ids) for blobs with 2+ seeds: cut if the ids differ, whole if they agree."""
        if not _diag_ok():
            return []
        cur, ot = _ids_now(), _orig_t_all()
        seen = {}
        for i in range(len(cur)):
            if pt_mask[i] > 0:
                seen.setdefault((int(ot[i]), int(pt_mask[i])), []).append(i)
        out = []
        for (t, mk), idx in sorted(seen.items()):
            if len(idx) < 2:
                continue
            out.append((t, mk, sorted({int(cur[i]) for i in idx})))
        return out

    def _mask_worklist():
        return [(t, mk, trs) for t, mk, trs in _blobs_needing_a_call()
                if f"{t}:{mk}" not in mask_decided]

    # single-seed blobs, ranked by a membrane ridge through them (scripts/suspect_doubles.py)
    suspects = {"list": None}

    def _suspects():
        if suspects["list"] is not None:
            return suspects["list"]
        try:
            import suspect_doubles as _SD
            import scipy.ndimage as _ndi
            cur, ot = _ids_now(), _orig_t_all()
            print("[review] scoring single-seed blobs for a second cell...")
            recs = []
            for t in sorted({int(x) for x in ot}):
                lab = np.asarray(labels[t]); mem = np.asarray(membrane[t])
                per = {}
                for i in np.where(ot == t)[0]:
                    if pt_mask[i] > 0:
                        per.setdefault(int(pt_mask[i]), []).append(int(cur[i]))
                for cp, tids in per.items():
                    if len(set(tids)) != 1 or len(tids) != 1:
                        continue
                    m = lab == cp
                    fo = _ndi.find_objects(m.astype(np.uint8))
                    if not fo or fo[0] is None:
                        continue
                    sl = tuple(slice(max(0, a.start - 1), a.stop + 1) for a in fo[0])
                    r = _SD.score_blob(m[sl], mem[sl], xy_um, z_um)
                    r.update(t=int(t), blob=cp, tid=tids[0])
                    recs.append(r)
            suspects["list"] = _SD.rank_cells(recs)
            print(f"[review] {len(suspects['list'])} of {len(recs)} single-seed blobs ranked "
                  f"for a second cell.")
        except Exception as e:
            print(f"[review] suspect scoring unavailable ({e})")
            suspects["list"] = []
        return suspects["list"]

    def toggle_new_cell(_v=None):
        new_cell_mode["on"] = not new_cell_mode["on"]
        if new_cell_mode["on"]:
            print("[review] new-cell mode on: a seed added with 2 + click starts its own cell "
                  "(a to turn off).")
        else:
            print("[review] new-cell mode off: new seeds join the focused cell.")
        try:
            _set_status()
        except Exception:
            pass

    def next_blob(_v=None):
        wl = _mask_worklist()
        if not wl:
            sus = [s for s in _suspects() if f"{s['t']}:{s['blob']}" not in mask_decided]
            if sus:
                s = sus[0]
                mask_focus["key"] = (s["t"], s["blob"], (s["tid"],))
                try:
                    v.dims.set_current_step(0, s["t"] // every)
                    _d, _cur, _ot = np.asarray(pts.data), _ids_now(), _orig_t_all()
                    _sel = np.where((_ot == s["t"]) & (_cur == int(s["tid"])))[0]
                    if len(_sel):
                        _c = _d[_sel].mean(axis=0)
                        v.dims.set_current_step(1, int(round(float(_c[1]))))
                        v.camera.center = (float(_c[1]) * scale4[1],
                                           float(_c[2]) * scale4[2],
                                           float(_c[3]) * scale4[3])
                        v.camera.zoom = 26.0
                except Exception:
                    pass
                _goto(int(s["tid"]), announce=False, move_view=False)
                _show_preview()
                _report_blob_pieces(s["t"], s["blob"])
                print(f"[review] suspect: cell {s['tid']} at {_f(s['t'])}, membrane ridge "
                      f"{s['ridge']:.1f}x at {s['ridge_at']:.0%} of the long axis "
                      f"({len(sus)} left).")
                print("[review]   two cells: press a, then 2 and click the second one.")
                print("[review]   one cell: press u.")
                mid = 0.35 <= s["ridge_at"] <= 0.65
                print(f"[review]   ridge {'mid-cell' if mid else 'near one end of the cell'}.")
                return
            print(f"[review] mask pass done: all {len(_blobs_needing_a_call())} multi-seed "
                  f"blob(s) decided, no suspects left.")
            return
        t, mk, trs = wl[0]
        mask_focus["key"] = (t, mk, tuple(trs))
        ot = _orig_t_all()
        sel = np.where((ot == t) & (pt_mask == mk))[0]
        try:
            v.dims.set_current_step(0, t // every)
            d = np.asarray(pts.data)
            c = d[sel].mean(axis=0)
            v.dims.set_current_step(1, int(round(float(c[1]))))
            v.camera.center = (float(c[1]) * scale4[1], float(c[2]) * scale4[2],
                               float(c[3]) * scale4[3])
            v.camera.zoom = 26.0
        except Exception:
            pass
        _goto(int(trs[0]), announce=False, move_view=False)
        try:
            pts.selected_data = set(int(i) for i in sel)
        except Exception:
            pass
        _show_preview()
        _report_blob_pieces(t, mk)
        shape = ("will be cut" if len(trs) > 1 else f"stays whole (all seeds are cell {trs[0]})")
        print(f"[review] blob {mk} at {_f(t)}: {len(sel)} seeds, ids {list(trs)}, {shape} "
              f"({len(wl)} left of {len(_blobs_needing_a_call())}).")
        # seeds sit on each cell's widest plane, so seeds far apart in z mean stacked cells
        try:
            d = np.asarray(pts.data)
            zs = sorted({int(round(float(d[i, 1]))) for i in sel})
            if len(zs) > 1 and (max(zs) - min(zs)) >= 2:
                print(f"[review]   seeds at z {zs}: stacked in z, scroll z {min(zs)}-{max(zs)}.")
            else:
                print(f"[review]   seeds at z {zs}: side by side.")
        except Exception:
            pass
        print("[review]   one cell: press u (ids unified, mask stays whole).")
        print("[review]   two cells: press y (the build cuts it).")

    def _blob_focus_or_warn(action):
        """The blob picked with 'c', or None if the frame slider has moved off it."""
        key = mask_focus["key"]
        if key is None:
            print(f"[review] no blob selected to {action}; press c first.")
            return None
        t, mk, trs = key
        try:
            here = int(v.dims.current_step[0]) * every
        except Exception:
            return key
        if here != int(t):
            print(f"[review] the selected blob is on {_f(t)}, not {_f(here)}; press c to return.")
            return None
        return key

    def unify_blob(_v=None):
        key = _blob_focus_or_warn("unify")
        if key is None:
            return
        t, mk, trs = key
        cur, ot = _ids_now(), _orig_t_all()
        sel = np.where((ot == t) & (pt_mask == mk))[0]
        if len(sel) < 2:
            mask_decided.add(f"{t}:{mk}")
            _save_done()
            print(f"[review] blob {mk} at {_f(t)}: one cell.")
            next_blob()
            return
        keep = int(min(int(cur[i]) for i in sel))
        _push_undo(f"unify blob {mk} at {_f(t)} -> id {keep}")
        f = pts.features.copy()
        f.loc[list(sel), "track_id"] = keep
        pts.features = f
        mask_decided.add(f"{t}:{mk}")
        _save_done()
        _refresh(); _save()
        print(f"[review] unified blob {mk} at {_f(t)}: {len(sel)} seeds -> cell {keep}.")
        _show_preview()
        next_blob()

    def keep_blob(_v=None):
        """Two cells: record the split, forking the seeds apart if they share an id."""
        key = _blob_focus_or_warn("split")
        if key is None:
            return
        t, mk, trs = key
        cur, ot = _ids_now(), _orig_t_all()
        sel = sorted(int(i) for i in np.where((ot == t) & (pt_mask == mk))[0])
        if len(set(int(cur[i]) for i in sel)) > 1:
            mask_decided.add(f"{t}:{mk}")
            _save_done()
            print(f"[review] blob {mk} at {_f(t)} stays split between {list(trs)}.")
        else:
            nxt = int(cur.max()) + 1 if len(cur) else 1
            _push_undo(f"split blob {mk} at {_f(t)} into {len(sel)} cells")
            f = pts.features.copy()
            made = []
            for i in sel[1:]:
                f.loc[i, "track_id"] = nxt
                f.loc[i, "parent_id"] = 0
                made.append(nxt)
                nxt += 1
            pts.features = f
            mask_decided.add(f"{t}:{mk}")
            _save_done()
            _refresh(); _save()
            print(f"[review] split blob {mk} at {_f(t)}: cell {trs[0]} + {made}.")
            _show_preview()
        next_blob()

    # ---- cut / merge / swap on the focused cell at the current frame ----
    def _cur_t():
        try:
            return int(v.dims.current_step[0]) * every
        except Exception:
            return 0

    def _continuation_of(tid):
        """First piece this track was split into by the motion vetoes, or None."""
        cand = [(t0, n) for n, (par, t0) in split_of.items() if par == int(tid)]
        cur = _ids_now()
        cand = [(t0, n) for t0, n in cand if (cur == n).any()]
        return min(cand)[1] if cand else None

    def _other_selected(cur, verb):
        """The single other track to act on: the selection, else the split continuation."""
        sel = list(pts.selected_data)
        others = {int(cur[i]) for i in sel} - {int(focus["tid"] or -1)}
        if len(others) == 1:
            return others.pop()
        if len(others) > 1:
            print(f"[review] {verb}: the selection spans cells {sorted(others)}; select one "
                  f"cell."); return None
        cont = _continuation_of(focus["tid"]) if focus["tid"] is not None else None
        if cont is not None:
            print(f"[review] {verb}: nothing selected, using cell {cont}, the piece split off "
                  f"this track.")
            return cont
        print(f"[review] {verb}: select a point of the other cell first.")
        return None

    def cut_here(_v=None):
        """Split the focused cell: seeds from the current frame on get a new id."""
        tid = focus["tid"]
        if tid is None:
            print("[review] focus a cell first (n or f)."); return
        cur, ot, t0 = _ids_now(), _orig_t_all(), _cur_t()
        m = (cur == int(tid)) & (ot >= t0)
        if not m.any():
            print(f"[review] cell {tid} has no seeds at or after f{t0 // every}."); return
        if m.all():
            print(f"[review] f{t0 // every} is at or before this cell's first seed; "
                  f"nothing to cut."); return
        new = int(cur.max()) + 1
        _push_undo(f"cut cell {int(tid)} at f{t0 // every}")
        f = pts.features.copy(); f.loc[m, "track_id"] = new; pts.features = f
        _refresh(); _save()
        print(f"[review] cut cell {tid} at f{t0 // every}: {int(m.sum())} seed(s) from there "
              f"on -> cell {new}.")
        _goto(int(tid), announce=False); _set_status()

    def merge_selected():
        tid = focus["tid"]
        if tid is None:
            print("[review] focus a cell first (n or f)."); return
        cur = _ids_now()
        other = _other_selected(cur, "merge")
        if other is None:
            return
        m = (cur == int(other))
        # merge only tracks that do not overlap in time
        ot_all = _orig_t_all()
        shared = sorted(set(ot_all[cur == int(tid)]) & set(ot_all[m]))
        if shared:
            print(f"[review] refused: cells {tid} and {other} both have seeds at "
                  f"{[_f(t) for t in shared[:6]]}{' ...' if len(shared) > 6 else ''}; "
                  f"they overlap in time (Assign merges anyway).")
            return
        f = pts.features.copy()
        clash = parent_conflict(f["track_id"], f["parent_id"], m, int(tid))
        if clash:
            msg = (f"refused: merging cell {int(other)} into {int(tid)} would give it parents "
                   f"{clash}; a track has one parent.")
            print(f"[review] {msg}")
            try:
                status.value = msg
            except Exception:
                pass
            return
        _push_undo(f"merge cell {int(other)} into {int(tid)}")
        f.loc[m, "track_id"] = int(tid); pts.features = f
        _refresh(); _save()
        print(f"[review] merged cell {other} ({int(m.sum())} seeds) into cell {tid}.")
        _goto(int(tid), announce=False); _set_status()

    def swap_here():
        """Focused and selected cells trade identities from the current frame on."""
        tid = focus["tid"]
        if tid is None:
            print("[review] focus a cell first (n or f)."); return
        cur, ot, t0 = _ids_now(), _orig_t_all(), _cur_t()
        other = _other_selected(cur, "swap")
        if other is None:
            return
        a = (cur == int(tid)) & (ot >= t0)
        b = (cur == int(other)) & (ot >= t0)
        if not (a.any() or b.any()):
            print(f"[review] neither cell has seeds at or after f{t0 // every}."); return
        f = pts.features.copy()
        if _refuse_two_parents(_swap_conflict(f, cur, a, b, int(tid), int(other)),
                               f"swapping {int(tid)} <-> {int(other)} from f{t0 // every}"):
            return
        _push_undo(f"swap {int(tid)}<->{int(other)} from f{t0 // every}")
        f.loc[a, "track_id"] = int(other); f.loc[b, "track_id"] = int(tid)
        pts.features = f
        _refresh(); _save()
        print(f"[review] swapped cell {tid} <-> {other} from f{t0 // every} "
              f"({int(a.sum())}+{int(b.sum())} seeds).")
        _goto(int(tid), announce=False); _set_status()

    review_keys = {}

    def _bind_on(target, key, fn):
        try:
            target.bind_key(key, fn, overwrite=True)
        except Exception:
            pass

    def _seeds_after(fn):
        """Wrap a key handler so the seeds layer is active again afterwards."""
        def run(*a, **kw):
            try:
                return fn(*a, **kw)
            finally:
                _activate_seeds()
        run.__name__ = getattr(fn, "__name__", "review_key")
        run.__qualname__ = getattr(fn, "__qualname__", run.__name__)
        run.__wrapped__ = fn
        return run

    def _bind_review_key(key, fn, wrap=True):
        """Bind a key on the viewer and every layer, so it works whichever layer is active."""
        review_keys[key] = _seeds_after(fn) if wrap else fn
        for target in (v, *list(v.layers)):
            _bind_on(target, key, review_keys[key])

    def _bind_review_keys_on_new_layer(event=None):
        lay = getattr(event, "value", None)
        if lay is None:
            return
        for key, fn in review_keys.items():
            _bind_on(lay, key, fn)
        _lock_layer(lay)

    try:
        v.layers.events.inserted.connect(_bind_review_keys_on_new_layer)
    except Exception:
        pass

    # ---- only the seeds layer is editable; all other layers are locked ----
    def _lock_layer(lay):
        """Make a non-seed layer read-only, and relock it whenever napari resets `editable`."""
        if lay is None or lay is pts:
            return
        try:
            lay.editable = False
        except Exception:
            return
        if getattr(lay, "_eht_locked", False):
            return
        try:
            lay.events.editable.connect(lambda *_a, _l=lay: _relock(_l))
            lay._eht_locked = True
        except Exception:
            pass

    def _relock(lay):
        # guard: setting editable re-emits this event
        if getattr(lay, "_eht_relocking", False):
            return
        try:
            if lay.editable:
                lay._eht_relocking = True
                try:
                    lay.editable = False
                finally:
                    lay._eht_relocking = False
        except Exception:
            pass

    def _lock_all_but_seeds():
        for lay in list(v.layers):
            _lock_layer(lay)

    def _seed_tool(mode=None, remove=False):
        def run(*_a, **_kw):
            _activate_seeds()
            _lock_all_but_seeds()
            try:
                if remove:
                    pts.remove_selected()
                else:
                    pts.mode = mode
            except Exception as e:
                print(f"[review] could not switch the seeds layer ({e})")
        return run

    def _bind_seed_tool_keys():
        for key, fn in (("2", _seed_tool(mode="add")),
                        ("3", _seed_tool(mode="select")),
                        ("Delete", _seed_tool(remove=True)),
                        ("Backspace", _seed_tool(remove=True))):
            _bind_review_key(key, fn, wrap=False)

    for key, fn in (("n", lambda _v: _step(+1)), ("b", lambda _v: _step(-1)),
                    ("g", lambda _v: (focus.__setitem__("tid", None), _apply_focus())),
                    ("k", lambda _v: mark_reviewed()), ("v", _toggle_masks),
                    ("f", lambda _v: next_flagged()),
                    ("j", jump_issue),
                    ("w", _toggle_preview),
                    ("s", cut_here),
                    ("m", lambda _v: merge_selected()),
                    ("x", lambda _v: swap_here()),
                    ("c", next_blob), ("u", unify_blob), ("y", keep_blob),
                    ("a", toggle_new_cell),
                    ("Control-Z", lambda _v: _undo())):
        _bind_review_key(key, fn)
    _bind_seed_tool_keys()
    _lock_all_but_seeds()

    # ---- decision mode (only with --decisions) ----
    def _decision_remaining():
        return sum(1 for it in decision["items"] if int(it["item"]) not in decision["verdicts"])

    def _decision_line(i):
        it = decision["items"][i]
        N = len(decision["items"])
        span = _f(it["t_from"]) + (f"-{_f(it['t_to'])}" if it["t_to"] != it["t_from"] else "")
        what = f"id {it['proposed_id']}" if it["proposed_id"] else f"cell {it['cell']}"
        vd = decision["verdicts"].get(int(it["item"]))
        return (f"item {i + 1}/{N}: cell {it['cell']} {span} z{it['z']}, {it['kind']} {what}"
                f"{' (' + vd + ')' if vd else ''}, {it['instruction']}; "
                f"{_decision_remaining()} remaining")

    def _decision_status_text():
        N = len(decision["items"])
        it = _decision_item()
        keys = ("j/J next/previous item, y done, u not an issue, k skip, g full view"
                if (it is not None and it["kind"] == "MANUAL") else
                "j/J next/previous item, y accept, u reject, k skip, g full view")
        if it is None:
            return f"decision mode: {N} items, {_decision_remaining()} undecided\n{keys}"
        vd = decision["verdicts"].get(int(it["item"]), "undecided")
        what = f" id {it['proposed_id']}" if it["proposed_id"] else ""
        return (f"decision {decision['i'] + 1}/{N}: cell {it['cell']} {_f(it['t_from'])} "
                f"z{it['z']}, {it['kind']}{what}, {vd}"
                f"{', full view' if decision['full'] else ''}\n"
                f"{_decision_remaining()} remaining; {keys}")

    def _decision_seg_keep(t_orig):
        """Label values to show on this frame: those under the item's anchor and seeds."""
        it = _decision_item()
        if it is None or not (0 <= t_orig < labels.shape[0]):
            return set()
        lab_t = labels[t_orig]
        Z, Y, X = (int(s) for s in labels.shape[1:])

        def _at(z, y, x):
            z, y, x = int(round(float(z))), int(round(float(y))), int(round(float(x)))
            if 0 <= z < Z and 0 <= y < Y and 0 <= x < X:
                return int(lab_t[z, y, x])
            return 0

        keep = {_at(it["z"], it["y"], it["x"])}
        cur, d = _ids_now(), np.asarray(pts.data)
        ti = t_orig // every
        for i in np.where(np.isin(cur, sorted(_decision_keep_ids())))[0]:
            if int(round(float(d[i, 0]))) == ti:
                keep.add(_at(d[i, 1], d[i, 2], d[i, 3]))
        keep.discard(0)
        return keep

    def _decision_masks_now(*_):
        """This frame's masks with only the item's labels; hidden when the filter is off."""
        lay = decision["layer"]
        if not _decision_filter_on():
            if lay is not None and lay in v.layers:
                lay.visible = False
            return
        try:
            ti = int(v.dims.current_step[0])
        except Exception:
            ti = 0
        t_orig = ti * every
        if 0 <= t_orig < labels.shape[0]:
            out = np.asarray(labels[t_orig]).copy()
            keep = sorted(_decision_seg_keep(t_orig))
            if keep:
                out[~np.isin(out, keep)] = 0
            else:
                out[:] = 0
        else:
            out = np.zeros(tuple(int(s) for s in labels.shape[1:]), dtype=labels.dtype)
        if lay is None or lay not in v.layers:
            lay = v.add_labels(out, name="decision masks (this item)", scale=scale4[1:],
                               opacity=0.35)
            decision["layer"] = lay
            try:  # seeds drawn on top of the masks
                v.layers.move(v.layers.index(lay), v.layers.index(pts))
            except Exception:
                pass
            _activate_seeds()
        else:
            lay.data = out
        lay.visible = True

    def _decision_apply_view():
        if seg is not None:
            # hand the cellpose layer's visibility back and forth with the watershed preview
            if _decision_filter_on():
                if not decision["seg_hidden"]:
                    decision["seg_was"] = (bool(preview["cp_was"]) if preview["on"]
                                           else bool(seg.visible))
                    decision["seg_hidden"] = True
                seg.visible = False
                if preview["on"]:
                    preview["cp_was"] = False
            elif decision["seg_hidden"]:
                decision["seg_hidden"] = False
                if preview["on"]:
                    preview["cp_was"] = decision["seg_was"]
                else:
                    seg.visible = decision["seg_was"]
        _apply_focus()
        _decision_masks_now()
        _set_status()
        _activate_seeds()

    def _goto_item(i, announce=True):
        it = decision["items"][i]
        decision["i"] = i
        decision["entry_ids"] = {int(x) for x in _ids_now() if int(x) > 0}
        try:
            pts.selected_data = set()
        except Exception:
            pass
        tl = _track_list()
        focus["tid"] = int(it["cell"]) if int(it["cell"]) in tl else None
        if focus["tid"] is None:
            print(f"[decide] cell {it['cell']} has no seeds in the table; no cell focused.")
        ti = int(it["t_from"]) // every
        try:
            before = int(v.dims.current_step[0])
        except Exception:
            before = None
        try:
            v.dims.set_current_step(0, ti)
            v.dims.set_current_step(1, int(it["z"]))
        except Exception:
            pass
        try:
            v.camera.center = (float(it["z"]) * scale4[1], float(it["y"]) * scale4[2],
                               float(it["x"]) * scale4[3])
            v.camera.zoom = 26.0
        except Exception:
            pass
        _decision_apply_view()
        if before == ti:
            _preview_now()  # same frame: no dims event, so redraw here
        if announce:
            print("[decide] " + _decision_line(i))
            lay = decision["layer"]
            try:
                empty = lay is not None and lay.visible and not np.asarray(lay.data).any()
            except Exception:
                empty = False
            if empty:
                print("[decide]   no Cellpose blob under this item's seeds on this frame "
                      "(w shows the build's masks).")

    def _decision_step(delta):
        if not decision["items"]:
            return
        i = 0 if decision["i"] is None else decision["i"] + delta
        N = len(decision["items"])
        if i < 0 or i >= N:
            print(f"[decide] at the {'first' if delta < 0 else 'last'} item "
                  f"({(decision['i'] or 0) + 1}/{N}), {_decision_remaining()} remaining")
            return
        _goto_item(i)

    def _decision_advance():
        N = len(decision["items"])
        i0 = decision["i"] if decision["i"] is not None else -1
        for k in range(1, N + 1):
            j = (i0 + k) % N
            if int(decision["items"][j]["item"]) not in decision["verdicts"]:
                _goto_item(j)
                return
        print(f"[decide] all {N} items decided.")
        _set_status()

    def _decision_save():
        try:
            write_verdicts(decision["path"], decision["items"], decision["verdicts"])
        except Exception as e:
            print(f"[decide] could not write {decision['path']}: {e}")

    def _decision_undo_hook(item):
        if not decision["on"]:
            return
        if decision["verdicts"].pop(int(item), None) is not None:
            _decision_save()
            print(f"[decide] item {item}: seeds restored, verdict cleared "
                  f"({_decision_remaining()} remaining)")
        _decision_masks_now()
        _set_status()

    def _decision_decide(verdict):
        it = _decision_item()
        if it is None:
            print("[decide] no item on screen; press j."); return
        n = int(it["item"])
        pid = int(it["proposed_id"])
        if verdict == "reject" and it["kind"] in ("PROPOSAL", "ANCHOR_EXISTING"):
            # reject: delete the proposed id's seeds in the item's frames (undoable)
            cur, d, ot = _ids_now(), np.asarray(pts.data), _orig_t_all()
            par = np.asarray(pts.features["parent_id"]).astype(int)
            m = (cur == pid) & (ot >= int(it["t_from"])) & (ot <= int(it["t_to"]))
            if m.any():
                _push_undo(f"reject item {n}: delete {int(m.sum())} seed(s) of id {pid} at "
                           f"{_f(it['t_from'])}-{_f(it['t_to'])}", item=n)
                _restore(d[~m], cur[~m], par[~m])
                print(f"[decide] rejected item {n}: removed {int(m.sum())} seed(s) of id {pid} "
                      f"(Ctrl-Z restores them)")
            else:
                print(f"[decide] item {n}: no seed of id {pid} at {_f(it['t_from'])}-{_f(it['t_to'])} "
                      f"to remove; marked rejected")
        elif verdict == "reject" and it["kind"] == "MANUAL":
            print(f"[decide] item {n} (MANUAL): not an issue; seeds unchanged")
        elif verdict == "reject":
            print(f"[decide] item {n} ({it['kind']}): rejected; seeds unchanged")
        elif it["kind"] == "MANUAL":
            print(f"[decide] item {n} (MANUAL): done; the verdict changes no seed")
        else:
            print(f"[decide] accepted item {n}" + (f"; id {pid} stays" if pid else ""))
        decision["verdicts"][n] = verdict
        _decision_save()
        _decision_advance()

    def _decision_skip():
        it = _decision_item()
        if it is None:
            return
        print(f"[decide] skipped item {it['item']}; still undecided")
        _decision_advance()

    def _decision_toggle_full():
        decision["full"] = not decision["full"]
        print("[decide] full view: every cell and mask (g returns to the item)"
              if decision["full"] else
              "[decide] item view: only its cell and proposed id are drawn")
        _decision_apply_view()
        _preview_now()
        if decision["i"] is not None:
            print("[decide] " + _decision_line(decision["i"]))

    decision_source = None
    if decisions_csv is not None:
        if isinstance(decisions_csv, (str, Path)):
            decision["items"] = load_decisions_csv(decisions_csv, every)
            decision_source = Path(decisions_csv).name
        else:
            decision["items"] = list(decisions_csv)
            decision_source = f"{len(decision['items'])} item(s)"
        decision["on"] = True
        decision["path"] = store_dir / f"decisions_{sample or movie}.csv"
        decision["verdicts"] = match_verdicts(decision["items"], read_verdicts(decision["path"]))
        _cur0, _ot0 = _ids_now(), _orig_t_all()
        for it in decision["items"]:
            if it["kind"] in ("PROPOSAL", "ANCHOR_EXISTING") \
                    and int(it["item"]) not in decision["verdicts"]:
                _m = ((_cur0 == int(it["proposed_id"])) & (_ot0 >= int(it["t_from"]))
                      & (_ot0 <= int(it["t_to"])))
                if not _m.any():
                    print(f"[decide] item {it['item']}: seeds.csv has no seed of id "
                          f"{it['proposed_id']} at {_f(it['t_from'])}-{_f(it['t_to'])}; "
                          f"u there removes nothing")
        try:
            v.dims.events.current_step.connect(_decision_masks_now)
        except Exception:
            pass
        for key, fn in (("j", lambda _v: _decision_step(+1)),
                        ("Shift-J", lambda _v: _decision_step(-1)),
                        ("y", lambda _v: _decision_decide("accept")),
                        ("u", lambda _v: _decision_decide("reject")),
                        ("k", lambda _v: _decision_skip()),
                        ("g", lambda _v: _decision_toggle_full())):
            _bind_review_key(key, fn)

    # new clicks join the focused cell, or start a new cell (none focused, or 'a' mode)
    n_pts = {"n": len(np.asarray(pts.data))}
    committed["table"] = _table_now()

    def _on_data(*_):
        nonlocal pt_mask
        if muted["on"]:
            return
        d = np.asarray(pts.data)
        before = committed["table"]
        if before is not None and len(d) == len(before[0]) and np.array_equal(d, before[0]):
            # napari >= 0.4.19 also fires before an add / remove / drag; nothing has changed yet
            return
        grew = len(d) - n_pts["n"]
        if grew != 0:
            # the event fires after the change, so undo pushes the last saved table
            _push_undo(f"add {grew} seed(s)" if grew > 0 else f"remove {-grew} seed(s)",
                       table=before)
        elif before is not None:
            # same row count, new coordinates: a drag
            moved = int(np.count_nonzero(np.any(d != before[0], axis=1)))
            _push_undo(f"move {moved} seed(s)", table=before)
        if grew > 0:
            cur = np.asarray(pts.features["track_id"]).astype(int)
            nxt = (int(cur.max()) + 1) if len(cur) else 1
            f = pts.features.copy()
            fresh = []
            # always set the id: napari fills new rows with the last one used
            join = None if new_cell_mode["on"] else (
                focus["tid"] if focus["tid"] is not None else None)
            for j in range(len(d) - grew, len(d)):
                f.loc[j, "track_id"] = int(join) if join is not None else nxt
                f.loc[j, "parent_id"] = 0
                fresh.append(int(join) if join is not None else nxt)
                if join is None:
                    nxt += 1
            pts.features = f
            if fresh:
                if join is not None:
                    print(f"[review] added {grew} seed(s) to the focused cell {int(join)} "
                          f"(g first for a new cell).")
                else:
                    print(f"[review] added {grew} seed(s) as new cell id(s) {fresh}.")
            # snap each new seed to the z plane where its label is widest
            d2 = np.asarray(pts.data).copy()
            snapped = []
            for j in range(len(d2) - grew, len(d2)):
                t_orig = int(round(d2[j, 0])) * every
                z0 = int(round(d2[j, 1])); y0 = int(round(d2[j, 2])); x0 = int(round(d2[j, 3]))
                if not (0 <= t_orig < labels.shape[0]):
                    continue
                zc = min(max(z0, 0), labels.shape[1] - 1)
                yc = min(max(y0, 0), labels.shape[2] - 1)
                xc = min(max(x0, 0), labels.shape[3] - 1)
                lid = int(labels[t_orig, zc, yc, xc])
                if lid <= 0:
                    continue
                # local window, so a merged blob does not pull the seed to a neighbour's plane
                y1, y2 = max(yc - 40, 0), min(yc + 41, labels.shape[2])
                x1, x2 = max(xc - 40, 0), min(xc + 41, labels.shape[3])
                sub = np.asarray(labels[t_orig, :, y1:y2, x1:x2]) == lid
                counts = sub.reshape(sub.shape[0], -1).sum(axis=1)
                if counts.max() <= 0:
                    continue
                zbest = int(np.argmax(counts))
                if zbest != zc:
                    d2[j, 1] = zbest
                    snapped.append((zc, zbest))
            if snapped:
                muted["on"] = True
                try:
                    pts.data = d2
                finally:
                    muted["on"] = False
                print("[review] snapped to each cell's widest z: "
                      + ", ".join(f"z{a}->z{b}" for a, b in snapped))
            d = np.asarray(pts.data)
        if len(d) != n_pts["n"]:
            rows = np.rint(d).astype(int).copy()
            if every > 1 and len(rows):
                rows[:, 0] = rows[:, 0] * every
            try:
                pt_mask = _mask_under(rows)
            except Exception:
                pass
            n_pts["n"] = len(d)
            _apply_focus()
            if decision["on"]:
                _decision_masks_now()
        _save()
        _preview_now()

    pts.events.data.connect(_on_data)
    v.layers.selection.active = pts

    _tl = _track_list()
    print(f"[review] {movie}: {len(existing)} seeds in {len(_tl)} cells; autosaves to {seeds_path}")
    try:
        _co, _fl = _collisions(), sorted(_flagged())
        _emp = int(sum(1 for x in pt_mask if x <= 0))
        print(f"[review] {len(_co)} shared mask(s), {_emp} seed(s) on empty space, "
              f"{len(_fl)} of {len(_tl)} cells flagged: {_fl}")
    except Exception as e:
        print(f"[review] triage unavailable ({e})")
    print("[review] keys: f next flagged, n/b next/previous, k reviewed, g show all, "
          "j next issue, v masks, w watershed preview")
    print("[review] keys: s cut here, m merge selected, x swap here, c next blob, u one cell, "
          "y two cells, a new-cell mode, 2 add seed, Ctrl-Z undo")
    print(f"[review] f# is the frame slider position (original frame = f# x {every})")
    if decision["on"]:
        _N = len(decision["items"])
        print(f"[decide] {_N} item(s) from {decision_source}, {_decision_remaining()} undecided; "
              f"verdicts -> {decision['path'].name}")
        print("[decide] keys (replace the review's j y u k g): j/J next/previous item, "
              "y accept or done, u reject or not an issue, k skip, g full view")
        _first = next((k for k, it in enumerate(decision["items"])
                       if int(it["item"]) not in decision["verdicts"]), None)
        if _first is None:
            print("[decide] every item is decided; starting at item 1.")
            _first = 0
        _goto_item(_first)
    elif _tl:
        _goto(_tl[0])
    napari.run()
    _save()
    print(f"[review] saved corrected ids -> {seeds_path}")
    print(f"[review] reviewed {len(done)}/{len(_track_list())} cells "
          f"(progress in {progress_path.name})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", metavar="MOVIE", help="movie name (a folder under reconstructed/)")
    ap.add_argument("--data-root", help="folder holding reconstructed/ and stores/ "
                                        "(default: $EHT_DATA_ROOT, else the current folder)")
    ap.add_argument("--recon-dir", help="reconstructed/<movie> folder; with --store-dir, "
                                        "instead of --sample")
    ap.add_argument("--store-dir", help="folder for seeds.csv; with --recon-dir")
    ap.add_argument("--every", type=int, default=3,
                    help="show every Nth frame; seeds keep their original frame numbers (default 3)")
    ap.add_argument("--list", action="store_true", help="list the movies under the data root")
    ap.add_argument("--start-fresh", action="store_true",
                    help="if the stored seeds are off the --every grid, set them aside and start empty")
    ap.add_argument("--review", action="store_true",
                    help="review and fix the track ids (proposed when seeds.csv has none)")
    ap.add_argument("--decisions", metavar="CSV",
                    help="with --review: step through a decision list made by "
                         "scripts/make_decisions_csv.py; verdicts go to "
                         "stores/<movie>/decisions_<movie>.csv")
    a = ap.parse_args(argv)
    if a.list:
        _list_samples(_data_root(a.data_root))
        return

    recon_dir, store_dir, _ = _resolve_paths(a)
    movie, manifest, labels_path, labels, membrane = _load(recon_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    seeds_path = store_dir / "seeds.csv"
    xy = float(manifest["xy_um"])
    zu = float(manifest["z_um"])
    scale4 = (1.0, zu, xy, xy)  # TZYX
    every = max(1, int(a.every))

    membrane = np.asarray(membrane)
    labels = np.asarray(labels)
    T = int(membrane.shape[0])
    mem_disp = membrane[::every]
    lab_disp = labels[::every]
    orig = list(range(0, T, every))  # displayed index i <-> original frame orig[i]

    existing, existing_ids, existing_parents = _read_seeds(seeds_path)
    # refuse if stored seed frames are off the every-N grid: review would floor and resave them
    _off_all = offgrid_frames(existing[:, 0], every) if len(existing) else []
    if a.review and _off_all:
        _spacing = grid_stride(existing[:, 0])
        print(f"[review] not opening: {len(_off_all)} seed frame(s) in {seeds_path} are off the "
              f"every-{every} grid ({_off_all[:8]}{'...' if len(_off_all) > 8 else ''})")
        if _spacing > 1:
            print(f"[review] the seeds sit on an every-{_spacing} grid; relaunch with "
                  f"--every {_spacing}")
        else:
            print("[review] the seeds sit on no common grid; relaunch with --every 1")
        return 2
    if a.decisions and not a.review:
        print("[decide] --decisions needs --review")
        return 2
    if a.review and a.decisions:
        try:
            _items = load_decisions_csv(a.decisions, every)
        except ValueError as e:
            print(f"[decide] not opening: {e}")
            return 2
        print(f"[decide] {len(_items)} item(s) in {a.decisions}")
    if a.review:
        return _review_mode(movie, membrane, labels, scale4, every,
                            seeds_path, store_dir, existing, existing_ids, existing_parents,
                            decisions_csv=a.decisions, sample=a.sample or movie)
    if _off_all:
        import shutil
        from datetime import datetime as _dt
        # off-grid seeds: refuse unless --start-fresh (the first click would overwrite seeds.csv)
        if not a.start_fresh:
            _spacing = grid_stride(existing[:, 0])
            print(f"[seed] not opening: {len(existing)} seed(s) in {seeds_path} are off the "
                  f"every-{every} grid ({_off_all[:8]}{'...' if len(_off_all) > 8 else ''})")
            if _spacing > 1:
                print(f"[seed] the seeds sit on an every-{_spacing} grid; relaunch with "
                      f"--every {_spacing}, or --start-fresh to set them aside")
            else:
                print("[seed] relaunch with the seeding's interval (try --every 1), or "
                      "--start-fresh to set them aside")
            return 2
        # back up to a new timestamped file each time
        stamp = _dt.now().strftime("%Y%m%d-%H%M%S")
        kept = store_dir / f"seeds.offgrid_{stamp}.csv"
        shutil.copy2(seeds_path, kept)
        shutil.copy2(seeds_path, store_dir / "seeds.prev.csv")
        off = _off_all
        print(f"[seed] {len(existing)} off-grid seed(s) (frames {off[:8]}"
              f"{'...' if len(off) > 8 else ''}) set aside to {kept.name}; the layer starts empty.")
        existing = np.zeros((0, 4))
        existing_ids = None
        existing_parents = None
    if existing_ids is not None or existing_parents is not None:
        # seed mode saves bare clicks: new ones would get no cell id and the lineage would be lost
        print(f"[seed] not opening: the seeds in {seeds_path} already carry track or parent ids; add or "
              f"move seeds in ./review.sh {a.sample or movie} (a: new-cell mode, 2: add a seed)")
        return 2
    disp = existing.copy()
    if every > 1 and len(disp):
        disp[:, 0] = disp[:, 0] // every  # original frame -> displayed index

    import napari
    v = napari.Viewer(ndisplay=2, title=f"EHT seed: {movie} (every {every} frames)")
    v.add_image(mem_disp, name="membrane", colormap="gray", scale=scale4)
    seg = v.add_labels(lab_disp, name="cellpose (press V to peek)", scale=scale4, opacity=0.35)
    seg.visible = False

    seeds = v.add_points(disp, name="seeds", ndim=4, size=12,
                         face_color="red", border_color="white", scale=scale4)
    seeds.mode = "add"

    _disp_shape = tuple(int(s) for s in mem_disp.shape)

    def _save(*_):
        d = np.rint(np.asarray(seeds.data)).astype(int).reshape(-1, 4)
        # drop points dragged outside the volume
        if len(d):
            _ok = np.ones(len(d), dtype=bool)
            for _ax, _n in enumerate(_disp_shape):
                _ok &= (d[:, _ax] >= 0) & (d[:, _ax] < _n)
            if not _ok.all():
                print(f"[seed] dropped {int((~_ok).sum())} seed(s) outside the volume "
                      f"{_disp_shape}; {int(_ok.sum())} kept.")
                d = d[_ok]
        if every > 1 and len(d):
            d = d.copy()
            d[:, 0] = d[:, 0] * every  # displayed index -> original frame
        _write_seeds(seeds_path, d)
    seeds.events.data.connect(_save)

    v.bind_key("v", lambda vw: setattr(seg, "visible", not seg.visible), overwrite=True)
    v.layers.selection.active = seeds
    print(f"[seed] {movie}: {len(orig)} frames shown, every {every} (slider i = frame "
          f"i*{every}, frames {orig[0]}..{orig[-1]})")
    print("[seed] click the centre of every cell on each shown frame; v shows the Cellpose "
          "masks, select + Delete removes a seed")
    print(f"[seed] autosaves to {seeds_path} ({len(seeds.data)} seeds loaded)")
    napari.run()
    _save()
    print(f"[seed] saved {len(seeds.data)} seeds -> {seeds_path}")


if __name__ == "__main__":
    # main() returns 2 when it refuses to launch
    sys.exit(main())
