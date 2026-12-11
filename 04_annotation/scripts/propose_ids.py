"""Propose track_ids for seed clicks and write them into the seeds CSV.

Clicks without an id are linked into tracks and numbered above the existing ids; existing ids are
kept at this step. A motion check then splits any track, existing ones included, at a step longer
than max(6 um, 2.8 x the movie's median step) or of 10 um or more against the movie's median
drift: the clicks from that frame on get a new id.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_from_seeds as B


def propose(seeds: pd.DataFrame, xy_um, z_um, max_link_um, max_gap,
            min_seed_sep_um=4.0, enforce=True, verbose=False) -> pd.DataFrame:
    """Return seeds with a track_id per click: existing ids kept, the others proposed; with
    enforce, the motion check may split any track and give its later clicks a new id."""
    df = seeds.copy()
    for c in ("t", "z", "y", "x"):
        df[c] = df[c].round().astype(int)
    work = df if not (min_seed_sep_um and min_seed_sep_um > 0) else \
        B.dedupe_seeds(df, min_seed_sep_um, xy_um, z_um)
    tracks = B.link_seeds(work, xy_um=xy_um, z_um=z_um,
                          max_link_um=max_link_um, max_gap=max_gap)
    # map each (t,z,y,x) anchor -> track_id
    anchor_id = {}
    for tid, anchors in tracks.items():
        for (t, z, y, x) in anchors:
            anchor_id[(int(t), int(z), int(y), int(x))] = int(tid)
    # each row takes the id of the nearest anchor on its frame (covers deduplicated rows)
    scale = np.array([z_um, xy_um, xy_um])
    by_frame = {}
    for (t, z, y, x), tid in anchor_id.items():
        by_frame.setdefault(t, []).append((np.array([z, y, x], float), tid))
    ids = []
    for r in df.itertuples(index=False):
        cand = by_frame.get(int(r.t), [])
        if not cand:
            ids.append(-1)
            continue
        p = np.array([r.z, r.y, r.x], float)
        j = int(np.argmin([np.linalg.norm((p - c[0]) * scale) for c in cand]))
        ids.append(cand[j][1])
    df["track_id"] = _merge_preserving(seeds, np.asarray(ids))
    # split implausible links before review
    if enforce:
        # each pass splits a track at its first violation only, so repeat
        flow = gmed = None
        total = []
        for _ in range(24):
            df, broke, flow, gmed = enforce_motion(df, xy_um, z_um, flow_xy=flow,
                                                   global_med=gmed, verbose=False)
            total += broke
            if not broke:
                break
        if verbose and total:
            print(f"[motion] broke {len(total)} link(s) violating gradual/flow motion:")
            for k, tt, s, why in total:
                print(f"[motion]   cell {k} at t{tt}: {s:.1f} um ({why})")
    return df


def link_key(row_a, row_b):
    """Order-independent key for the link between two seeds, from their coordinates."""
    a = ",".join(str(int(v)) for v in row_a)
    b = ",".join(str(int(v)) for v in row_b)
    return f"{a}|{b}" if a <= b else f"{b}|{a}"


def frame_steps(t, pos, scale):
    """Return (frames, per-frame centroid in raw z,y,x, um step between consecutive frames)."""
    t = np.asarray(t)
    pos = np.asarray(pos, dtype=float)
    scale = np.asarray(scale, dtype=float)
    frames = np.unique(t)
    cen_raw = np.array([pos[t == f].mean(axis=0) for f in frames]) if len(frames) else \
        np.zeros((0, pos.shape[1] if pos.ndim == 2 else 3))
    if len(frames) < 2:
        return frames, cen_raw, np.zeros(0)
    return frames, cen_raw, np.linalg.norm(np.diff(cen_raw * scale, axis=0), axis=1)


def enforce_motion(df, xy_um, z_um, jump_factor=2.8, abs_floor_um=6.0,
                   flow_xy=None, against_flow_um=10.0, global_med=None, pinned=None,
                   verbose=False):
    """Split tracks at steps above max(abs_floor_um, jump_factor x population median step), or at
    steps of at least against_flow_um opposing the movie's median drift. Links in ``pinned`` are kept."""
    out = df.copy()
    tid = out["track_id"].to_numpy().astype(int).copy()
    scale = np.array([z_um, xy_um, xy_um], dtype=float)
    t = out["t"].to_numpy().astype(int)
    pos = out[["z", "y", "x"]].to_numpy(dtype=float)

    if flow_xy is None or global_med is None:            # estimate this movie's scale + flow
        steps, mags = [], []
        for k in np.unique(tid):
            if k <= 0:
                continue
            i = np.where(tid == k)[0]
            i = i[np.argsort(t[i])]
            fr_, c_, mg_ = frame_steps(t[i], pos[i], scale)
            if len(fr_) >= 2:
                steps.append(np.diff(c_[:, 1:], axis=0))
                mags.append(mg_)
        if steps and flow_xy is None:
            allst = np.vstack(steps)
            med = np.median(allst, axis=0)
            n = float(np.linalg.norm(med))
            flow_xy = (med / n) if n > 1e-9 else None
        if mags and global_med is None:
            # once, before any split, so the cap does not ratchet down
            global_med = float(np.median(np.concatenate(mags)))

    cap = max(float(abs_floor_um), float(jump_factor) * float(global_med or 0.0))

    nxt = int(tid.max()) + 1 if len(tid) else 1
    broke = []
    for k in sorted({int(x) for x in tid if x > 0}):
        i = np.where(tid == k)[0]
        i = i[np.argsort(t[i])]
        if len(i) < 2:
            continue
        frames, cen_raw, st = frame_steps(t[i], pos[i], scale)
        if len(frames) < 2:
            continue
        cut = None
        for j, s in enumerate(st):
            too_big = s >= cap
            against = False
            if flow_xy is not None and s >= against_flow_um:
                step_xy = (cen_raw[j + 1][1:] - cen_raw[j][1:])
                nn = float(np.linalg.norm(step_xy))
                if nn > 1e-9:
                    against = float(np.dot(step_xy / nn, flow_xy)) < -0.5
            if (too_big or against) and pinned:
                # a pin on any seed pair spanning these two frames counts
                rows = out[["t", "z", "y", "x"]].to_numpy()
                a = i[t[i] == frames[j]]
                b = i[t[i] == frames[j + 1]]
                if any(link_key(rows[x], rows[y]) in pinned for x in a for y in b):
                    continue                       # pinned link
            if too_big or against:
                cut = int(frames[j + 1])
                broke.append((k, cut, float(s), "jump" if too_big else "against-flow"))
                break
        if cut is not None:
            tid[i[t[i] >= cut]] = nxt              # everything from that frame on
            nxt += 1
    out["track_id"] = tid
    if verbose and broke:
        print(f"[motion] broke {len(broke)} link(s) violating gradual/flow motion "
              f"(cap {cap:.1f} um = {jump_factor}x the population median step):")
        for k, tt, s, why in broke:
            print(f"[motion]   cell {k} at t{tt}: {s:.1f} um ({why})")
    # global_med is returned so the caller can keep it fixed across passes
    return out, broke, flow_xy, global_med


def _merge_preserving(original, proposed):
    """Keep existing track_ids and fill only rows without one, offsetting new ids above them."""
    proposed = np.asarray(proposed).astype(int)
    if "track_id" not in getattr(original, "columns", []):
        return proposed
    old = original["track_id"].to_numpy()

    def _has(v):
        try:
            return v is not None and not np.isnan(float(v)) and int(float(v)) > 0
        except (TypeError, ValueError):
            return False

    keep = np.array([_has(v) for v in old], dtype=bool)
    if not keep.any():
        return proposed
    off = int(max([int(float(v)) for v, k in zip(old, keep) if k] + [0]))
    out = np.where(proposed > 0, proposed + off, proposed)
    out[keep] = [int(float(v)) for v, k in zip(old, keep) if k]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", required=True, type=Path,
                    help="seeds CSV (t,z,y,x; existing track_ids are kept unless the motion check "
                         "splits their track)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output CSV (default: overwrite --seeds after copying it to <seeds>.preids.csv)")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="the movie's reconstructed/<movie>/manifest_recon.json, for the voxel size")
    ap.add_argument("--xy-um", type=float, default=None,
                    help="xy voxel size in um, instead of the manifest's")
    ap.add_argument("--z-um", type=float, default=None,
                    help="z voxel size in um, instead of the manifest's")
    ap.add_argument("--max-link-um", type=float, default=15.0,
                    help="largest link per checkpoint step, in um (default %(default)s)")
    ap.add_argument("--max-gap", type=int, default=1,
                    help="checkpoints a track may miss (default %(default)s)")
    a = ap.parse_args()
    xy_um, z_um = B.resolve_voxel_size(a.xy_um, a.z_um, a.manifest)
    seeds = pd.read_csv(a.seeds)
    out = propose(seeds, xy_um, z_um, a.max_link_um, a.max_gap)
    dest = a.out or a.seeds
    if dest == a.seeds:
        shutil.copyfile(a.seeds, a.seeds.with_suffix(".preids.csv"))
    out.to_csv(dest, index=False)
    n_tracks = int((out["track_id"] > 0).sum() and out.loc[out.track_id > 0, "track_id"].nunique())
    print(f"[propose] {len(out)} clicks -> {n_tracks} proposed track_ids -> {dest}")


if __name__ == "__main__":
    main()
