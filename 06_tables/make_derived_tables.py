#!/usr/bin/env python
"""Write the flat-to-round survival tables: per_cell_survival.csv, per_cell_survival_intervals.csv and survival_thresholds.json.

    python 06_tables/make_derived_tables.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_per_cell_table import load_mraw, MOVIES, FLOOR_UM3, ROOT  # noqa: E402

FLAT_PCTL, ROUND_PCTL, SMOOTH, PRE = 40, 70, 3, 2  # percentiles; smoothing and pre-entry frames


def smooth(m):
    m = m.sort_values(["movie", "cell_id", "t"]).copy()
    m["circ_s"] = (m.groupby(["movie", "cell_id"]).circularity_center
                    .transform(lambda s: s.rolling(SMOOTH, center=False, min_periods=1).median()))
    return m


def survival(m):
    thr_f = {mv: float(np.nanpercentile(g.circ_s, FLAT_PCTL)) for mv, g in m.groupby("movie")}
    thr_r = {mv: float(np.nanpercentile(g.circ_s, ROUND_PCTL)) for mv, g in m.groupby("movie")}
    cells, iv = [], []
    for (mv, cid), g in m.groupby(["movie", "cell_id"]):
        g = g.dropna(subset=["circ_s", "g3bp1_rel"]).sort_values("t")
        if len(g) < 3:
            continue
        t, c, g3 = g.t.to_numpy(int), g.circ_s.to_numpy(float), g.g3bp1_rel.to_numpy(float)
        flat = np.flatnonzero(c <= thr_f[mv])
        if not len(flat) or t.max() <= t[flat[0]]:
            continue
        t0 = t[flat[0]]
        after = np.flatnonzero((t > t0) & (c >= thr_r[mv]))
        t_ev, ev = (int(t[after[0]] - t0), 1) if len(after) else (int(t.max() - t0), 0)
        pm = (t >= t0 - PRE) & (t <= t0)
        cells.append(dict(movie=mv, cell_id=int(cid), t_enter_flat=int(t0),
                          t_end=int(t0 + t_ev), time=t_ev, event=ev,
                          g3bp1_at_flat=float(np.median(g3[pm])),
                          circ_s_at_flat=float(c[flat[0]]), n_frames_observed=len(g),
                          flat_threshold=thr_f[mv], round_threshold=thr_r[mv]))
        # (start, stop] intervals carrying G3BP1 at the interval start
        idx = np.flatnonzero(t > t0); idx = idx[t[idx] - t0 <= t_ev]; prev = 0
        for k in idx:
            stop = int(t[k] - t0)
            if stop <= prev:
                continue
            j = max(np.searchsorted(t, t0 + prev, side="right") - 1, 0)
            iv.append(dict(movie=mv, cell_id=int(cid), start=prev, stop=stop,
                           event=int(ev and stop == t_ev), g3bp1_tv=float(g3[j])))
            prev = stop
    E, IV = pd.DataFrame(cells), pd.DataFrame(iv)
    E["g3bp1_group"] = np.where(E.g3bp1_at_flat > E.groupby("movie").g3bp1_at_flat.transform("median"),
                                "high", "low")
    return E, IV, thr_f, thr_r


def cox(df, xcol, status, stop, entry=None):
    """Cox PH per SD of the covariate (Breslow ties); entry times shifted by +0.5 frame."""
    x = df[[xcol]].to_numpy(float); x = (x - x.mean(0)) / x.std(0).clip(1e-12)
    if entry is not None:
        entry = np.asarray(entry, float) + 0.5
    mod = PHReg(df[stop].to_numpy(float), x, status=status, entry=entry, ties="breslow").fit()
    b, se = float(mod.params[0]), float(mod.bse[0])
    return dict(HR=float(np.exp(b)), lo=float(np.exp(b - 1.96 * se)),
                hi=float(np.exp(b + 1.96 * se)), p=float(2 * norm.sf(abs(b / se))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=ROOT / "notebook" / "data" / "morphology" / "manual_tracks",
                    help="folder with features_<movie>.csv (default: notebook/data/morphology/manual_tracks)")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "tables",
                    help="output folder (default: output/tables)")
    a = ap.parse_args()

    m, n_noref = load_mraw(a.tables)
    m = smooth(m)
    E, IV, thr_f, thr_r = survival(m)

    per_movie = ", ".join(f"{mv} {int((E.movie == mv).sum())}" for mv in MOVIES)
    print(f"at risk: {len(E)} cells ({per_movie}); rounded: {int(E.event.sum())}")
    print(f"median time to rounding among those that rounded: {E.loc[E.event == 1, 'time'].median():.0f} frames")

    # cells pooled, no strata
    fits = {
        "baseline_g3bp1_per_sd": cox(E.assign(_s=E.time.astype(float)), "g3bp1_at_flat",
                                     E.event.to_numpy(int), "_s"),
        "time_varying_g3bp1_per_sd": cox(IV.assign(_s=IV.stop.astype(float)), "g3bp1_tv",
                                         IV.event.to_numpy(int), "_s", entry=IV.start.to_numpy(float)),
    }
    for label, f in zip(("baseline", "time-varying"), fits.values()):
        print(f"Cox, cells pooled: {label} G3BP1 HR per SD = {f['HR']:.2f} [{f['lo']:.2f}, {f['hi']:.2f}], p = {f['p']:.3f}")

    a.out.mkdir(parents=True, exist_ok=True)
    E.to_csv(a.out / "per_cell_survival.csv", index=False)
    IV.to_csv(a.out / "per_cell_survival_intervals.csv", index=False)
    side = dict(
        note=("Per-movie percentiles of the 3-frame trailing-median circularity over all analysed cell-frames "
              "(after the frame cap, the mask-fragment floor and dropping cell-frames with no G3BP1 reference); "
              "Cox proportional hazards per SD of G3BP1, cells pooled."),
        mask_fragment_floor_um3=FLOOR_UM3,
        flat_percentile=FLAT_PCTL, round_percentile=ROUND_PCTL, smoothing_frames=SMOOTH,
        g3bp1_at_entry_window_frames=PRE + 1,   # the entry frame and the PRE frames before it
        flat_threshold=thr_f, round_threshold=thr_r,
        cells_at_risk=len(E), events=int(E.event.sum()), no_reference_frames_dropped=n_noref,
        fits=fits)
    (a.out / "survival_thresholds.json").write_text(json.dumps(side, indent=2))
    print(f"wrote per_cell_survival.csv ({len(E)} rows), per_cell_survival_intervals.csv ({len(IV)} rows), "
          f"survival_thresholds.json to {a.out}")


if __name__ == "__main__":
    main()
