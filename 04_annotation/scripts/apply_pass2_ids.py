"""Write pass-2 identity corrections from a motile-tracker export back into seeds.csv.

Rows are joined on the node id (the export drops seg_id). Writes --out (default <seeds>.pass2.csv),
or overwrites seeds.csv with --in-place.
"""
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import build_from_seeds as B


def normalise_export(ex: pd.DataFrame) -> pd.DataFrame:
    """Map GUI export column names to t,z,y,x,id,parent_id,tracklet_id."""
    ren = {}
    for c in ex.columns:
        k = c.strip().lower().replace(" ", "_")
        ren[c] = {"time": "t", "tracklet_id_color": "_color"}.get(k, k)
    return ex.rename(columns=ren)


def frame_agreement(exported: pd.DataFrame, nodes: pd.DataFrame) -> tuple[int, int]:
    """Count exported nodes whose frame matches this node table: (agreeing, joined)."""
    lut = nodes[["id", "time"]].rename(columns={"time": "t_ref"})
    m = exported[["id", "t"]].merge(lut, on="id", how="inner")
    if not len(m):
        return 0, 0
    return int((m.t.values == m.t_ref.values).sum()), len(m)


def pick_nodes(exported: pd.DataFrame, spec: Path) -> Path:
    """Resolve --nodes; for a directory, pick the one table that agrees with the export on every frame."""
    if spec.is_file():
        return spec
    # broad glob: non-matching tables are rejected by the frame check
    cands = sorted(spec.glob("*nodes*.csv")) if spec.is_dir() else sorted(
        Path().glob(str(spec)))
    if not cands:
        raise SystemExit(f"No node tables (*nodes*.csv) under {spec}")
    scored = []
    for c in cands:
        try:
            ok, n = frame_agreement(exported, pd.read_csv(c))
        except Exception:
            continue
        scored.append((ok, n, c))
    exact = [c for ok, n, c in scored if n and ok == n]
    report = "\n".join(f"    {c.name}: {ok}/{n} frames agree" for ok, n, c in scored)
    if len(exact) == 1:
        print(f"node table auto-selected: {exact[0].name}\n{report}")
        return exact[0]
    if not exact:
        raise SystemExit(f"No node table agrees with this export on every frame:\n{report}")
    raise SystemExit(f"{len(exact)} node tables match this export equally; name one explicitly:\n"
                     + "\n".join(f"    {c}" for c in exact))


def ids_as_built(seeds: pd.DataFrame, user_id_max_gap: float) -> pd.Series:
    """Seed track ids as the build numbered them.

    The build splits a track where its clicks are more than user_id_max_gap checkpoint
    spacings apart and gives each later piece a new id; the node table carries those ids.
    """
    pts = seeds[["t", "z", "y", "x"]].round().astype(int)
    pts["track_id"] = seeds.track_id.round().astype(int)
    limit = (float(user_id_max_gap) * B.checkpoint_spacing(pts)
             if user_id_max_gap is not None and float(user_id_max_gap) > 0 else -1.0)
    _, splits = B.split_tracks_on_gaps(B.tracks_from_track_id(pts), limit)
    ids = pts.track_id.copy()
    for orig, pieces in splits.items():
        for new_id, first_frame in pieces:          # in frame order
            ids[(pts.track_id == orig) & (pts.t >= first_frame)] = new_id
    return ids


def build_mapping(exported: pd.DataFrame, nodes: pd.DataFrame):
    """(t, old_track_id) -> new_track_id, via the node id that survives the round trip."""
    missing = [c for c in ("id", "tracklet_id") if c not in exported.columns]
    if missing:
        raise SystemExit(f"exported CSV lacks {missing}; got {list(exported.columns)}")
    lut = nodes[["id", "time", "track_id"]].rename(
        columns={"time": "t", "track_id": "old_track_id"})
    m = exported[["id", "tracklet_id"]].merge(lut, on="id", how="left", validate="one_to_one")

    # a wrong node table still joins on id; the frames tell tables apart
    both = m.dropna(subset=["t"])                    # lut renamed time -> t
    if "t" in exported.columns and len(both):
        agree = int((exported.set_index("id").t.reindex(both.id).values == both.t.values).sum())
        if agree < len(both):
            raise SystemExit(
                f"only {agree}/{len(both)} exported nodes agree on their frame with the node "
                f"table; the export and --nodes come from different builds.")

    added = m[m.old_track_id.isna()]
    m = m.dropna(subset=["old_track_id"]).copy()
    m["t"] = m.t.astype(int)
    m["old_track_id"] = m.old_track_id.astype(int)
    m = m.rename(columns={"tracklet_id": "new_track_id"})
    return m[["t", "old_track_id", "new_track_id"]].drop_duplicates(["t", "old_track_id"]), added


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exported", type=Path, required=True,
                    help="CSV exported from motile-tracker after the pass-2 edits")
    ap.add_argument("--nodes", type=Path, required=True,
                    help="the node CSV opened in motile-tracker, or a folder: the *nodes*.csv "
                         "in it that agrees with the export on every frame is used")
    ap.add_argument("--seeds", type=Path, required=True, help="seeds.csv to update")
    ap.add_argument("--out", type=Path, default=None,
                    help="where to write the updated seeds (default: <seeds>.pass2.csv)")
    ap.add_argument("--in-place", action="store_true",
                    help="overwrite seeds.csv itself, after a timestamped backup")
    ap.add_argument("--cellpose", type=Path, default=None,
                    help="Cellpose labels (reconstructed/<movie>/<movie>_relabeled_recon.tif): "
                         "allow a same-frame merge whose clicks and centre lie in one object")
    ap.add_argument("--allow-deletions", action="store_true",
                    help="drop the clicks of nodes deleted in motile-tracker instead of refusing")
    ap.add_argument("--user-id-max-gap", type=float,
                    default=B.BUILD_DEFAULTS["user_id_max_gap"],
                    help="the build's --user-id-max-gap, to number clicks after a long gap as the "
                         "build did (default %(default)s, as build.sh)")
    a = ap.parse_args()

    exported = normalise_export(pd.read_csv(a.exported))
    nodes_path = pick_nodes(exported, a.nodes)
    nodes = pd.read_csv(nodes_path)
    seeds = pd.read_csv(a.seeds)
    if "track_id" not in seeds.columns or seeds.track_id.isna().any():
        raise SystemExit(f"{a.seeds} needs a track_id on every row")
    built = ids_as_built(seeds, a.user_id_max_gap)
    n_split = int((built != seeds.track_id.round().astype(int)).sum())
    if n_split:
        print(f"{n_split} click(s) after a long gap take the new id the build gave them")
    seeds = seeds.assign(track_id=built)
    print(f"exported {len(exported)} nodes | node table {len(nodes)} | seeds {len(seeds)} clicks")

    m, added = build_mapping(exported, nodes)
    if len(added):
        print(f"\nwarning: {len(added)} node(s) added in motile-tracker have no seed click and "
              f"are ignored; add them in the seed tool (frames "
              f"{sorted(exported.loc[added.index, 't'].unique().tolist())[:10]})")

    merged = seeds.merge(m, left_on=["t", "track_id"], right_on=["t", "old_track_id"],
                         how="left", validate="many_to_one")
    unmapped = merged.new_track_id.isna()
    if unmapped.any() and not a.allow_deletions:
        print(f"\nnot written: {int(unmapped.sum())} of {len(seeds)} seed clicks have no node "
              f"in the export:")
        print(merged.loc[unmapped, ["t", "track_id"]].drop_duplicates().head(20).to_string(index=False))
        print("If nodes were deleted in motile-tracker, re-run with --allow-deletions; otherwise "
              "check that --nodes is the table opened in motile-tracker.")
        return 2

    if unmapped.any():
        gone = merged.loc[unmapped]
        lost_whole = [int(t) for t, g in merged.groupby("track_id") if g.new_track_id.isna().all()]
        print(f"\ndeleting {int(unmapped.sum())} click(s) that were removed in motile"
              + (f"; {len(lost_whole)} track(s) disappear entirely: {sorted(lost_whole)}"
                 if lost_whole else " (no track lost entirely)"))
        print(gone[["t", "track_id"]].drop_duplicates().head(20).to_string(index=False))
        merged = merged.loc[~unmapped].copy()
        seeds = seeds.loc[~unmapped.values].copy()      # keep the two frames aligned

    # Two tracks sharing a frame must not get one id: the build averages same-frame same-id
    # clicks, and a centroid between two Cellpose blobs erases both masks. Compare counts,
    # since multi-z clicks on one cell already share (t, track_id).
    before = int(seeds.duplicated(["t", "track_id"]).sum())
    after = int(merged.duplicated(["t", "new_track_id"]).sum())
    if after > before:
        bad = merged[merged.duplicated(["t", "new_track_id"], keep=False)]
        bad = bad.groupby(["t", "new_track_id"]).filter(lambda g: g.track_id.nunique() > 1)

        # safe only if both clicks and their centroid fall in the same Cellpose blob
        unsafe, safe = [], []
        if a.cellpose is not None:
            import tifffile
            cp = tifffile.memmap(str(a.cellpose))
            for (t, _new), g in bad.groupby(["t", "new_track_id"]):
                fr = cp[int(t)]
                def lab(z, y, x):
                    return (int(fr[int(z), int(y), int(x)])
                            if 0 <= z < fr.shape[0] and 0 <= y < fr.shape[1] and 0 <= x < fr.shape[2]
                            else 0)
                labs = {lab(r.z, r.y, r.x) for r in g.itertuples(index=False)}
                cl = lab(round(g.z.mean()), round(g.y.mean()), round(g.x.mean()))
                rec = (int(t), sorted(int(i) for i in g.track_id.unique()), sorted(labs), cl)
                (safe if (len(labs) == 1 and 0 not in labs and cl == next(iter(labs)))
                 else unsafe).append(rec)
        else:
            unsafe = [(int(t), sorted(int(i) for i in g.track_id.unique()), None, None)
                      for (t, _n), g in bad.groupby(["t", "new_track_id"])]

        for t, ids, labs, cl in safe:
            print(f"same-frame merge at t={t} ids {ids} allowed: clicks and centre lie in "
                  f"Cellpose object {cl}")
        if unsafe:
            detail = "\n".join(
                f"  t={t} ids {ids}" + (f": clicks in objects {labs}, centre in {cl or 'background'}"
                                        if labs is not None else "")
                for t, ids, labs, cl in unsafe)
            raise SystemExit(
                f"{len(unsafe)} same-frame merge(s) would put two cells on one id:\n{detail}\n"
                + ("Pass --cellpose to allow merges inside one Cellpose object, or fix"
                   if a.cellpose is None else "Fix")
                + " them in ./review.sh <movie> and rebuild.")

    def partition(frame, col):
        return {frozenset(map(tuple, g[["t", "z", "y", "x"]].values.tolist()))
                for _, g in frame.groupby(col)}

    before, after = partition(merged, "track_id"), partition(merged, "new_track_id")
    print(f"\ncells: {len(before)} -> {len(after)}   "
          f"(groups dissolved {len(before - after)}, groups created {len(after - before)})")
    if before == after:
        print("note: grouping unchanged, pass 2 made no identity edits (ids are renumbered)")

    out = merged[["t", "z", "y", "x", "new_track_id"]].rename(
        columns={"new_track_id": "track_id"})
    out["track_id"] = out.track_id.astype(int)

    # Divisions: motile's parent_id is the previous-frame node, ours is the track divided from.
    # A node whose motile parent lies in another tracklet starts a daughter.
    tracklet_of = dict(zip(exported.id, exported.tracklet_id))
    parent_of: dict[int, int] = {}
    for node, mparent in zip(exported.id, exported.parent_id):
        if pd.isna(mparent) or int(mparent) <= 0:
            continue
        kid, dad = tracklet_of.get(node), tracklet_of.get(int(mparent))
        if kid is not None and dad is not None and int(kid) != int(dad):
            parent_of[int(kid)] = int(dad)
    out["parent_id"] = out.track_id.map(parent_of).fillna(0).astype(int)
    if parent_of:
        print(f"lineage: {len(parent_of)} division daughter(s) -> "
              + ", ".join(f"{k} from {v}" for k, v in sorted(parent_of.items())))
    elif "parent_id" in seeds.columns and (seeds.parent_id.fillna(0) != 0).any():
        print("note: the seeds recorded divisions and this export has none; they are dropped")

    dest = a.out or a.seeds.with_suffix(".pass2.csv")
    if a.in_place:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = a.seeds.with_name(f"{a.seeds.stem}.pre_pass2_{stamp}.csv")
        shutil.copy2(a.seeds, backup)               # timestamped, never overwritten
        print(f"backup -> {backup}")
        dest = a.seeds
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"wrote {len(out)} clicks -> {dest}")
    if not a.in_place:
        print("(seeds.csv unchanged; re-run with --in-place to overwrite it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
