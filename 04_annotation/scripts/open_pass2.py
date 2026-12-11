"""Open a build in motile-tracker with its track graph loaded, for pass-2 identity correction.

Reads stores/<movie>/motile_nodes_<movie>.csv and reconstructed/<movie>_seeded/ under the data
folder; if a <movie>_pass<N> store exists, its build is opened instead (see --no-resume).
"""
import argparse
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


def voxel_scale(near: Path) -> tuple[float, float, float, float]:
    """TZYX scale in um from the manifest beside the volume, so napari draws z at true scale."""
    import json
    for d in (near if near.is_dir() else near.parent, *(near.parents if not near.is_dir() else ())):
        m = d / "manifest_recon.json"
        if m.exists():
            try:
                j = json.loads(m.read_text())
                return (1.0, float(j["z_um"]), float(j["xy_um"]), float(j["xy_um"]))
            except Exception:
                break
    print("(no manifest_recon.json beside the volume; using xy 0.2071607 um, z 1.0 um)")
    return (1.0, 1.0, 0.2071607, 0.2071607)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("movie", help="movie name, as in stores/<movie>/")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("EHT_DATA_ROOT") or "."),
                    help="data folder holding stores/ and reconstructed/ "
                         "(default: $EHT_DATA_ROOT, else the current folder)")
    ap.add_argument("--nodes", type=Path, default=None,
                    help="node CSV (default: stores/<movie>/motile_nodes_<movie>.csv)")
    ap.add_argument("--labels", type=Path, default=None,
                    help="label tif (default: reconstructed/<movie>_seeded/"
                         "<movie>_seeded_relabeled_recon.tif)")
    ap.add_argument("--membrane", type=Path, default=None,
                    help="membrane tif shown under the masks "
                         "(default: reconstructed/<movie>_seeded/membrane_full_recon.tif)")
    ap.add_argument("--no-membrane", action="store_true",
                    help="show the masks without the membrane")
    ap.add_argument("--no-resume", action="store_true",
                    help="open <movie> itself even when a <movie>_pass<N> store exists")
    ap.add_argument("--check", action="store_true",
                    help="load and check the graph, then exit without opening napari")
    a = ap.parse_args()

    S, root = a.movie, a.root

    def build_labels(store: str) -> Path:
        return root / "reconstructed" / f"{store}_seeded" / f"{store}_seeded_relabeled_recon.tif"

    # open the latest <movie>_passN store, which holds the later identity edits
    if not a.no_resume and not re.search(r"_pass[0-9]+", S):
        def _pass_order(path):
            """Sort key: pass number, then the suffix with digit runs compared numerically."""
            m = re.search(r"_pass([0-9]+)(.*)$", Path(path).name)
            if not m:
                return (-1, ())
            suffix = tuple((int(tok), "") if tok.isdigit() else (-1, tok)
                           for tok in re.findall(r"[0-9]+|[^0-9]+", m.group(2)))
            return (int(m.group(1)), suffix)

        passes = sorted((p for p in glob.glob(f"{root}/stores/{S}_pass[0-9]*")
                         if Path(p).is_dir()), key=_pass_order)
        if passes:
            store = Path(passes[-1]).name
            if len(passes) > 1:
                print(f"{len(passes)} pass stores present; taking the latest: {store}",
                      flush=True)
            if not build_labels(store).is_file():
                raise SystemExit(f"No build of stores/{store}; run ./build.sh {store} "
                                 f"or use --no-resume.")
            S = store
            print(f"Opening {S}, the latest pass store (--no-resume opens {a.movie}).", flush=True)

    nodes = a.nodes or root / "stores" / S / f"motile_nodes_{S}.csv"
    labels = a.labels or build_labels(S)
    if not nodes.is_file():
        raise SystemExit(f"No node table at {nodes}; make it with scripts/make_motile_csv.py "
                         f"or pass --nodes.")
    if not labels.is_file():
        raise SystemExit(f"No build at {labels}; run ./build.sh {S} or pass --labels.")
    if labels.name == f"{S}_relabeled_recon.tif":
        raise SystemExit(f"{labels} is the Cellpose label volume, not a build; run ./build.sh {S} "
                         f"or pass the build with --labels.")
    membrane = a.membrane
    if membrane is None:
        # build.sh copies the membrane beside the labels it writes
        beside = root / "reconstructed" / f"{S}_seeded" / "membrane_full_recon.tif"
        membrane = beside if beside.is_file() else None
    print(f"nodes    {nodes}\nlabels   {labels}\nmembrane {membrane or '(none found)'}", flush=True)

    df = pd.read_csv(nodes)
    # A motile export lacks seg_id, so masks cannot attach to it.
    if "Tracklet ID Color" in df.columns or "Parent ID" in df.columns or "_color" in df.columns:
        raise SystemExit(
            f"{nodes.name} is a motile-tracker export, not a node table; pass it to "
            f"scripts/apply_pass2_ids.py and remake the node table with scripts/make_motile_csv.py.")
    # Every seg_id in the node table must exist in this label volume. Labels without a node
    # only warn (normal after a track split).
    if "seg_id" in df.columns:
        want = {int(v) for v in pd.to_numeric(df["seg_id"], errors="coerce").dropna()} - {0}
        have = {int(v) for v in np.unique(tifffile.imread(str(labels)))} - {0}
        missing = sorted(want - have)
        if missing:
            raise SystemExit(
                f"{len(missing)} of {len(want)} seg_ids in {nodes.name} are absent from "
                f"{labels.name} ({missing[:12]}{' ...' if len(missing) > 12 else ''}); remake the "
                f"node table from this build with scripts/make_motile_csv.py.")
        extra = sorted(have - want)
        if extra:
            print(f"note: {len(extra)} label(s) in the volume have no node "
                  f"({extra[:12]}{' ...' if len(extra) > 12 else ''}); they show without a "
                  f"tree entry.", flush=True)

    # funtracks derives identity from the parent links
    graph_df = df.drop(columns=["track_id"], errors="ignore")

    from funtracks.import_export.csv._import import tracks_from_df
    from funtracks.import_export.magic_imread import magic_imread

    seg = np.asarray(magic_imread(str(labels)))

    # Scale goes on the layers, not tracks_from_df: node coordinates are voxel indices.
    sc4 = voxel_scale(labels)                                    # (t, z, y, x) in um
    print(f"voxel scale (t,z,y,x): {tuple(round(v, 4) for v in sc4)}; "
          f"z is {sc4[1] / sc4[2]:.1f}x the xy pitch", flush=True)
    tracks = tracks_from_df(graph_df, segmentation=seg)
    g = tracks.graph
    ncells = df.track_id.nunique() if "track_id" in df else "?"
    print(f"loaded {g.num_nodes()} nodes, {g.num_edges()} edges, {ncells} cells "
          f"| segmentation {seg.shape} {seg.dtype}", flush=True)

    if a.check:
        import networkx as nx
        nxg = nx.DiGraph()
        nxg.add_nodes_from(list(g.node_ids()))
        nxg.add_edges_from([tuple(e) for e in g.edge_list()])
        comps = list(nx.weakly_connected_components(nxg))
        # divisions join parent and daughters, so components count lineages
        tl = dict(zip(df.id, df.track_id)) if "track_id" in df else {}
        divisions = sum(1 for n, p in zip(df.id, df.parent_id)
                        if p > 0 and tl.get(p) != tl.get(n)) if tl else 0
        expect = (ncells - divisions) if tl else len(comps)
        ok = bool(comps) and len(comps) == expect
        print(f"connected components: {len(comps)} (cells {ncells} - {divisions} division "
              f"link(s) = {expect} lineages expected)")
        print("graph ok" if ok else "mismatch: cells were split or merged on load")
        return 0 if ok else 2

    import napari
    from motile_tracker.application_menus.main_app import MainAppWidget
    from motile_tracker.data_views.views_coordinator.tracks_viewer import TracksViewer

    viewer = napari.Viewer(title=f"EHT pass 2: {S}")

    # Membrane first so it sits under the masks; memmap keeps it lazy.
    if membrane is not None and not a.no_membrane:
        # tifffile.memmap fails on compressed TIFFs
        try:
            mem = tifffile.memmap(str(membrane))
        except (ValueError, OSError):
            mem = tifffile.imread(str(membrane))
        viewer.add_image(mem, name="membrane", colormap="gray", blending="additive",
                         scale=sc4)

    # Create the widgets before adding tracks, or the tree view comes up empty.
    viewer.window.add_dock_widget(MainAppWidget(viewer), name="Motile Tracker", area="right")

    # add_tracks (not update_tracks) also creates the Results List row with save/export.
    tv = TracksViewer.get_instance(viewer)
    tv.tracks_list.add_tracks(tracks, f"{S}_pass2", select=True)

    # Apply the anisotropic scale after motile has created its layers.
    for _l in viewer.layers:
        try:
            if len(getattr(_l, "scale", [])) == len(sc4):
                _l.scale = sc4
        except Exception:
            pass

    print(f"\nSave or export from the Tracks List tab, row '{S}_pass2'; the exported CSV goes "
          f"to scripts/apply_pass2_ids.py.", flush=True)

    napari.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
