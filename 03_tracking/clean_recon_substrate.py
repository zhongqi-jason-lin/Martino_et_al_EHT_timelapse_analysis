"""Remove short-lived or small labels from the annotation substrate of one movie.

A label is dropped if it is present in fewer than life_min frames or its largest per-frame volume is
below vol_min_um3. Label ids are kept. The other TIFs are copied; the manifest records the filter.

Usage:
    python clean_recon_substrate.py --src-recon <recon_dir>/<movie> --out-recon <clean_dir>/<movie> \
        [--life-min 3] [--vol-min-um3 10] [--xy-um <um> --z-um <um>]
The voxel size is read from the folder's manifest_recon.json unless --xy-um and --z-um are given.
"""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import tifffile


def _label_tif(recon_dir: Path) -> Path:
    hits = sorted(recon_dir.glob("*relabeled_recon.tif"))
    if not hits:
        raise FileNotFoundError(f"no *relabeled_recon.tif in {recon_dir}")
    return hits[0]


def clean_substrate(src_recon: Path, out_recon: Path, life_min: int, vol_min_um3: float,
                    xy_um: float, z_um: float):
    src_recon, out_recon = Path(src_recon), Path(out_recon)
    out_recon.mkdir(parents=True, exist_ok=True)
    lab_path = _label_tif(src_recon)
    a = tifffile.imread(lab_path)
    T = a.shape[0]
    vox_um3 = xy_um * xy_um * z_um

    nfr: dict[int, int] = {}
    maxv: dict[int, int] = {}
    for f in range(T):
        ids, cts = np.unique(a[f], return_counts=True)
        for i, c in zip(ids.tolist(), cts.tolist()):
            if i == 0:
                continue
            nfr[i] = nfr.get(i, 0) + 1
            if c > maxv.get(i, 0):
                maxv[i] = c
    ids = sorted(nfr)
    drop = {int(i) for i in ids
            if nfr[i] < life_min or maxv[i] * vox_um3 < vol_min_um3}
    n_transient = sum(1 for i in ids if nfr[i] < life_min)

    cleaned = a.copy()
    cleaned[np.isin(cleaned, list(drop))] = 0
    before = [int((np.unique(a[f]) > 0).sum()) for f in range(T)]
    after = [int((np.unique(cleaned[f]) > 0).sum()) for f in range(T)]

    out_lab = out_recon / lab_path.name
    tifffile.imwrite(out_lab, cleaned.astype(a.dtype))
    for extra in src_recon.glob("*.tif"):
        if extra.name != lab_path.name:
            shutil.copy2(extra, out_recon / extra.name)
    man_path = src_recon / "manifest_recon.json"
    if man_path.exists():
        man = json.loads(man_path.read_text())
        man["relabeled_tif"] = str(out_lab)
        man["clean_filter"] = {"life_min_frames": life_min, "vol_min_um3": vol_min_um3,
                               "note": "short-lived or small labels removed; ids kept"}
        (out_recon / "manifest_recon.json").write_text(json.dumps(man, indent=2))

    return {"labels_total": len(ids), "labels_kept": len(ids) - len(drop),
            "labels_dropped": len(drop), "transient_dropped": n_transient,
            "per_frame_before_med": int(np.median(before)),
            "per_frame_after_med": int(np.median(after)), "out": str(out_lab)}


def main():
    ap = argparse.ArgumentParser(description="Remove short-lived or small labels from an annotation substrate.")
    ap.add_argument("--src-recon", required=True, help="reconstructed/<movie> folder from make_recon.py")
    ap.add_argument("--out-recon", required=True, help="output folder")
    ap.add_argument("--life-min", type=int, default=3,
                    help="drop labels present in fewer than this many frames (default 3)")
    ap.add_argument("--vol-min-um3", type=float, default=10.0,
                    help="drop labels whose max per-frame volume is below this (default 10 um^3)")
    ap.add_argument("--xy-um", type=float, default=None, help="lateral pixel size in um (default: xy_um in the manifest)")
    ap.add_argument("--z-um", type=float, default=None, help="axial step in um (default: z_um in the manifest)")
    a = ap.parse_args()
    man_path = Path(a.src_recon) / "manifest_recon.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    xy_um = a.xy_um if a.xy_um is not None else man.get("xy_um")
    z_um = a.z_um if a.z_um is not None else man.get("z_um")
    if xy_um is None or z_um is None:
        ap.error(f"no voxel size in {man_path}; pass --xy-um and --z-um")
    r = clean_substrate(Path(a.src_recon), Path(a.out_recon), a.life_min, a.vol_min_um3,
                        xy_um=float(xy_um), z_um=float(z_um))
    print(f"{Path(a.src_recon).name}: {r['labels_total']} -> {r['labels_kept']} labels "
          f"(dropped {r['labels_dropped']}: {r['transient_dropped']} transient); "
          f"per-frame med {r['per_frame_before_med']} -> {r['per_frame_after_med']}")


if __name__ == "__main__":
    main()
