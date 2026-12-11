#!/usr/bin/env python
"""Write per_cell_medians.csv: one row per cell, the median of each shape feature and of relative G3BP1 over its frames.

    python 06_tables/make_per_cell_table.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "movies.json").read_text())
MOVIES = sorted(m for m, s in SETTINGS.items() if s["analysed"])
FRAME_CAP = {m: SETTINGS[m]["frame_cap"] for m in MOVIES if "frame_cap" in SETTINGS[m]}
MIN_FRAMES = 3
FLOOR_UM3 = 5.0                  # um3; smaller masks are fragments
G3 = "g3bp1_volume_mean"
SHAPES = {                       # column -> label
    "elongation":         "elongation (major/minor)",
    "circularity_center": "circularity (centre plane)",
    "area_center_um2":    "area (centre plane)",
    "solidity_center":    "solidity",
    "sphericity_3d":      "sphericity (3-D)",
    "volume_um3":         "volume",
}


def _loo_med(s):
    a = s.to_numpy(float); n = len(a)
    if n == 1:
        return np.full(1, np.nan)
    out = np.empty(n)
    for i in range(n):
        out[i] = np.median(np.delete(a, i))
    return out


def load_mraw(tables):
    """Cell-frames after the frame cap, the fragment floor and dropping cell-frames with no G3BP1 reference
    (alone in their frame, or a zero or missing reference); returns (mraw, n_noref)."""
    raw = []
    for mv in MOVIES:
        f = Path(tables) / f"features_{mv}.csv"
        if not f.exists():
            sys.exit(f"missing {f}")
        d = pd.read_csv(f); d["movie"] = mv; raw.append(d)
    m = pd.concat(raw, ignore_index=True)
    m["elongation"] = m.major_axis_length_um / m.minor_axis_length_um.replace(0, np.nan)

    for mv, cap in FRAME_CAP.items():
        m = m[~((m.movie == mv) & (m.t > cap))].reset_index(drop=True)
    m = m[~(m.volume_um3 < FLOOR_UM3)].reset_index(drop=True)

    # G3BP1 relative to the median of the other cells in the same frame
    m["g3bp1_rel"] = m[G3] / pd.Series(
        m.groupby(["movie", "t"])[G3].transform(_loo_med), index=m.index).replace(0, np.nan)
    noref = m.g3bp1_rel.isna()
    n_noref = int(noref.sum())
    m = m[~noref].reset_index(drop=True)
    return m, n_noref


def build(tables):
    m, n_noref = load_mraw(tables)

    keep = m.groupby(["movie", "cell_id"]).t.transform("nunique") >= MIN_FRAMES
    cols = list(SHAPES) + ["g3bp1_rel"]
    c = m[keep].groupby(["movie", "cell_id"])[cols].median().reset_index()
    c["n_frames"] = m[keep].groupby(["movie", "cell_id"]).t.nunique().values
    c["t_first"] = m[keep].groupby(["movie", "cell_id"]).t.min().values
    c["t_last"] = m[keep].groupby(["movie", "cell_id"]).t.max().values
    return c, n_noref


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=ROOT / "notebook" / "data" / "morphology" / "manual_tracks",
                    help="folder with features_<movie>.csv (default: notebook/data/morphology/manual_tracks)")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "tables",
                    help="output folder (default: output/tables)")
    a = ap.parse_args()

    c, n_noref = build(a.tables)
    per_movie = ", ".join(f"{mv} {int((c.movie == mv).sum())}" for mv in MOVIES)
    print(f"{n_noref} cell-frames without a G3BP1 reference dropped; n = {len(c)} cells ({per_movie})")
    for col, label in SHAPES.items():
        print(f"  {label:<28} rho = {spearmanr(c[col], c.g3bp1_rel).correlation:+.3f}")

    out = c.rename(columns={"g3bp1_rel": "g3bp1_relative_median"})
    out = out[["movie", "cell_id", "n_frames", "t_first", "t_last"] + list(SHAPES) + ["g3bp1_relative_median"]]
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / "per_cell_medians.csv"
    out.to_csv(p, index=False)
    print(f"wrote {p} ({len(out)} rows)")


if __name__ == "__main__":
    main()
