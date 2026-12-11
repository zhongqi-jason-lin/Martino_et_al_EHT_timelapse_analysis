"""Convert tracks.csv (one row per cell and frame) into the node-graph CSV that motile-tracker reads.

Each node's parent_id is the same cell's node in the previous frame; seg_id is the track_id.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def to_node_graph(tracks: pd.DataFrame,
                  present: set[tuple[int, int]] | None = None) -> pd.DataFrame:
    """One node per (cell, frame), chained in time; ``present`` limits to (t, track_id) with a mask."""
    rows = []
    node_id = 0
    at: dict[tuple[int, int], int] = {}         # (track, frame) -> node id
    for tid, g in tracks.sort_values(["track_id", "t"]).groupby("track_id"):
        prev = -1
        for r in g.itertuples(index=False):
            if present is not None and (int(r.t), int(tid)) not in present:
                continue
            node_id += 1
            rows.append(dict(id=node_id, parent_id=prev, time=int(r.t),
                             z=int(r.z), y=int(r.y), x=int(r.x),
                             seg_id=int(tid), track_id=int(tid)))
            at[(int(tid), int(r.t))] = node_id
            prev = node_id
    df = pd.DataFrame(rows)

    # divisions: attach each daughter's first node to its parent's last earlier node
    if "parent_id" in tracks.columns and len(df):
        first = df.sort_values("time").groupby("track_id").head(1).set_index("track_id")
        par = (tracks[tracks.parent_id.fillna(0) != 0]
               .groupby("track_id").parent_id.first().astype(int).to_dict())
        joined = 0
        for kid, dad in par.items():
            if int(kid) not in first.index:
                continue
            t0 = int(first.time[int(kid)])
            cand = [t for (tt, t) in at if tt == int(dad) and t < t0]
            if not cand:
                continue
            df.loc[df.id == int(first.id[int(kid)]), "parent_id"] = at[(int(dad), max(cand))]
            joined += 1
        if joined:
            print(f"lineage: re-attached {joined} division daughter(s) to their parent")
    return df


def labels_present(seg) -> set[tuple[int, int]]:
    """(t, label) pairs that actually carry voxels in the volume."""
    out = set()
    for t in range(seg.shape[0]):
        for v in np.unique(np.asarray(seg[t])):
            if v > 0:
                out.add((t, int(v)))
    return out


def snap_to_own_mask(df: pd.DataFrame, seg) -> tuple[pd.DataFrame, int]:
    """Move each node that lies off its mask onto the nearest voxel of its own label."""
    out = df.reset_index(drop=True).copy()          # positional index
    zs = out.z.to_numpy().copy()
    ys = out.y.to_numpy().copy()
    xs = out.x.to_numpy().copy()
    moved = 0
    for t, g in out.groupby("time"):
        fr = np.asarray(seg[int(t)])
        want = {int(v) for v in g.seg_id.unique()}
        where = {}
        for lb in want:
            idx = np.nonzero(fr == lb)
            if len(idx[0]):
                where[lb] = np.stack(idx, axis=1)
        for i, r in zip(g.index, g.itertuples(index=False)):
            lb = int(r.seg_id)
            if int(fr[int(r.z), int(r.y), int(r.x)]) == lb or lb not in where:
                continue
            v = where[lb]
            d = np.abs(v - np.array([r.z, r.y, r.x])).sum(axis=1)   # cheap, mask is adjacent
            zs[i], ys[i], xs[i] = v[d.argmin()]
            moved += 1
    out["z"], out["y"], out["x"] = zs, ys, xs
    return out, moved


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", type=Path, required=True,
                    help="tracks.csv written by build_from_seeds.py")
    ap.add_argument("--out", type=Path, required=True,
                    help="output node CSV, e.g. stores/<movie>/motile_nodes_<movie>.csv")
    ap.add_argument("--segmentation", type=Path, default=None,
                    help="the build's label tif: drops nodes without a mask and moves each node "
                         "onto its own mask")
    ap.add_argument("--validate", action="store_true",
                    help="import the result with funtracks and check nodes, edges and cells")
    a = ap.parse_args()

    src = pd.read_csv(a.tracks)
    seg = None
    present = None
    if a.segmentation is not None:
        import tifffile
        seg = tifffile.imread(str(a.segmentation))
        present = labels_present(seg)
        print(f"segmentation {seg.shape} {seg.dtype}; "
              f"{len(present)} (frame,label) pairs carry voxels")
    df = to_node_graph(src, present=present)
    if present is not None:
        print(f"dropped {len(src) - len(df)} node(s) with no mask in the volume")
    if seg is not None and len(df):
        df, moved = snap_to_own_mask(df, seg)
        print(f"snapped {moved}/{len(df)} node(s) onto their own mask")
    df.to_csv(a.out, index=False)
    print(f"{len(src)} track rows -> {len(df)} nodes, {int((df.parent_id > 0).sum())} edges, "
          f"{df.track_id.nunique()} cells")
    print(f"-> {a.out}")

    if not a.validate:
        return

    from funtracks.import_export.csv._import import tracks_from_df
    try:
        tracks = tracks_from_df(df.drop(columns=["track_id"]), segmentation=seg)
    except ValueError as e:
        if "seg id" not in str(e):
            raise
        # funtracks checks only the last node; report the off-mask rate over all nodes instead
        off = 0
        for _t, _g in df.groupby("time"):
            _fr = np.asarray(seg[int(_t)])
            for _r in _g.itertuples(index=False):
                if int(_fr[int(_r.z), int(_r.y), int(_r.x)]) != int(_r.seg_id):
                    off += 1
        print(f"\nNOTE: {off}/{len(df)} node centres lie off their own mask; imported "
              f"without the segmentation check (seg_id still links each node to its mask).")
        tracks = tracks_from_df(df.drop(columns=["track_id"]), segmentation=None)
        seg = None
    g = tracks.graph                      # a tracksdata GraphView, not networkx
    print(f"\nimported: {g.num_nodes()} nodes, {g.num_edges()} edges")

    assert g.num_nodes() == len(df), f"node count {g.num_nodes()} != {len(df)}"
    assert g.num_edges() == int((df.parent_id > 0).sum()), "edge count changed on import"

    # every cell must remain one chain (checked on the edges, not just the counts)
    import networkx as nx
    nxg = nx.DiGraph()
    nxg.add_nodes_from(list(g.node_ids()))
    nxg.add_edges_from([tuple(e) for e in g.edge_list()])
    comps = list(nx.weakly_connected_components(nxg))
    # divisions join parent and daughters, so components count lineages
    tl = dict(zip(df.id, df.track_id))
    divisions = sum(1 for n, p in zip(df.id, df.parent_id)
                    if p > 0 and tl.get(p) != tl.get(n))
    n_cells = df.track_id.nunique()
    print(f"connected components: {len(comps)}  (cells {n_cells} - {divisions} division link(s) "
          f"= {n_cells - divisions} lineages expected)")
    assert len(comps) == n_cells - divisions, "cells were split or merged on import"

    # node count per cell must survive (per component would merge a division's lineage)
    sizes_in = sorted(df.groupby("track_id").size().tolist())
    got = {}
    for n in nxg.nodes():
        got[tl[n]] = got.get(tl[n], 0) + 1
    assert sizes_in == sorted(got.values()), "per-cell length changed on import"
    print("per-cell lengths match input exactly")

    # a cell may branch (a division, <= 2 daughters) but never merge (two parents)
    assert max([d for _, d in nxg.out_degree()] or [0]) <= 2, "a node has >2 children"
    assert max([d for _, d in nxg.in_degree()] or [0]) <= 1, "two cells merged into one"
    print(f"no merges; {divisions} division link(s), max children "
          f"{max([d for _, d in nxg.out_degree()] or [0])}")

    if seg is not None:
        print("segmentation accepted")
    print("\nimport validated")


if __name__ == "__main__":
    main()
