"""Bleach-correct the membrane of the annotation substrate, in place.

The corrected membrane is shown in the annotation tools and is the image the seeded watershed of
build_from_seeds.py runs on. Each frame is scaled so its smoothed brightness matches the first kept
frame (cf. Fiji "Simple Ratio"). Labels are not changed; the original is kept as membrane_full_recon.orig.tif.
Then the first "frames_dropped_after_bleach" frames of the movie in movies.json (if any) are dropped from every
substrate file. The source movie is the one 8-bit <movie>_*stabilized_cropped.tif in --source-dir.

Usage:
  python bleach_correct_membrane.py --clean-recon <clean_dir> --source-dir <data_dir>/stabilized_cropped \
      [--movies <movie> ...] [--qc-out bleach_qc.png]
"""
from __future__ import annotations
import argparse
import glob
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

P_HI = 75           # percentile of nonzero voxels taken as membrane
W = 15              # rolling-median window (frames)
SCALE_CAP = 5.0     # max per-frame gain
MOVIES_JSON = Path(__file__).resolve().parents[1] / "movies.json"


def _frame_stat(frame: np.ndarray) -> float:
    """Mean of the nonzero voxels at or above the P_HI percentile."""
    v = frame[frame > 0]
    if v.size == 0:
        return 0.0
    thr = np.percentile(v, P_HI)
    hi = v[v >= thr]
    return float(hi.mean()) if hi.size else float(v.mean())


def _cut_leading(path: Path, k: int, axes: str, imagej: bool) -> None:
    """Drop the first k frames of a TIF in place."""
    a = tifffile.imread(path)
    tifffile.imwrite(path, np.ascontiguousarray(a[k:]), imagej=imagej, metadata={"axes": axes})


def correct_one(movie: str, source_tif: Path, recon_dir: Path, cut: int):
    """Bleach-correct one substrate, then drop its first `cut` frames (frames_dropped_after_bleach)."""
    man_path = recon_dir / "manifest_recon.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    already = int(man.get("frames_dropped_after_bleach", 0))   # set when this script ran before
    if already not in (0, cut):
        raise SystemExit(f"{movie}: substrate was cut by {already} frames, movies.json asks for {cut}")

    mov = tifffile.imread(source_tif)              # TZCYX
    if mov.ndim != 5:
        raise SystemExit(f"{movie}: expected a TZCYX movie, got {mov.shape}")
    if mov.dtype != np.uint8:
        raise SystemExit(f"{movie}: expected an 8-bit movie, got {mov.dtype}")
    mem = np.ascontiguousarray(mov[:, :, int(man.get("membrane_channel", 0))])   # membrane, TZYX
    del mov
    T = mem.shape[0]

    existing = recon_dir / "membrane_full_recon.tif"
    if not existing.exists():
        raise SystemExit(f"{movie}: no membrane at {existing}")
    exist_shape = tifffile.TiffFile(existing).series[0].shape
    n = T - exist_shape[0] - already                # leading frames dropped by make_recon.py
    if n < 0 or mem.shape[1:] != tuple(exist_shape[1:]):
        raise SystemExit(f"{movie}: source {mem.shape} does not match substrate {exist_shape}")

    stat = np.array([_frame_stat(mem[t]) for t in range(T)], dtype=np.float64)
    smoothed = pd.Series(stat).rolling(W, center=True, min_periods=1).median().to_numpy()
    ref = smoothed[n]                               # first kept frame
    scale = np.clip(ref / np.maximum(smoothed, 1e-6), 0.0, SCALE_CAP)

    out = np.empty((T - n,) + mem.shape[1:], dtype=np.uint8)
    for i, t in enumerate(range(n, T)):
        out[i] = np.clip(mem[t].astype(np.float32) * scale[t], 0, 255).astype(np.uint8)

    # back up once, then overwrite
    backup = recon_dir / "membrane_full_recon.orig.tif"
    if not backup.exists():
        shutil.copy2(existing, backup)
    tifffile.imwrite(existing, out[cut:])

    # drop the same leading frames from the other substrate files (once)
    if cut and not already:
        _cut_leading(backup, cut, "TZYX", imagej=True)
        _cut_leading(recon_dir / f"{movie}_relabeled_recon.tif", cut, "TZYX", imagej=False)
        _cut_leading(recon_dir / f"{movie}_stabilized_cropped_recon.tif", cut, "TZCYX", imagej=True)

    # record the correction in the manifest
    if man:
        man["membrane_bleach_correction"] = {
            "method": "ratio to the smoothed per-frame brightness curve; labels unchanged",
            "stat": f"mean of voxels >= P{P_HI} of nonzero per frame",
            "rolling_median_W": W, "scale_cap": SCALE_CAP,
            "ref_frame": "first kept frame", "n_leading_frames_dropped": int(n),
            "backup": backup.name,
        }
        if cut:
            man["frames_dropped_after_bleach"] = cut
            man["total_frames"] = int(out.shape[0] - cut)
        man_path.write_text(json.dumps(man, indent=2))

    raw_kept = stat[n:]
    corr_kept = np.array([_frame_stat(out[i]) for i in range(out.shape[0])])
    decay = float(stat[-1] / max(stat[n], 1e-6))
    print(f"{movie}: T {T} -> kept {out.shape[0] - cut} (dropped {n} before and {cut} after the correction); "
          f"raw last/first={decay:.2f}; corrected last/first={corr_kept[-1]/max(corr_kept[0],1e-6):.2f}; "
          f"max scale={scale[n:].max():.2f}")
    return {"movie": movie, "raw": raw_kept, "corrected": corr_kept,
            "n_dropped": int(n), "decay": decay, "max_scale": float(scale[n:].max())}


def make_qc(results, qc_out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(results)
    fig, axes = plt.subplots(k, 1, figsize=(9, 2.4 * k), squeeze=False)
    for ax, r in zip(axes[:, 0], results):
        ax.plot(r["raw"], label="raw (bleached)", color="#c0504d", lw=1.5)
        ax.plot(r["corrected"], label="bleach-corrected", color="#4472c4", lw=1.5)
        ax.set_title(f"{r['movie']}: raw last/first={r['decay']:.2f}, max scale={r['max_scale']:.1f}",
                     fontsize=10)
        ax.set_ylabel("membrane brightness")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, loc="lower left")
    axes[-1, 0].set_xlabel("kept frame index")
    fig.suptitle("Membrane bleach correction: per-frame brightness", y=1.005)
    fig.tight_layout()
    fig.savefig(qc_out, dpi=110, bbox_inches="tight")
    print(f"QC plot -> {qc_out}")


def main():
    ap = argparse.ArgumentParser(description="Bleach-correct the membrane of annotation substrates, in place.")
    ap.add_argument("--clean-recon", required=True, help="folder with one <movie>/ substrate folder per movie")
    ap.add_argument("--source-dir", required=True, help="folder with the stabilized, cropped source movies")
    ap.add_argument("--movies", nargs="*", default=None, help="movies to correct (default: every folder in --clean-recon)")
    ap.add_argument("--qc-out", default=None, help="optional PNG of the per-frame brightness before and after")
    ap.add_argument("--movies-json", type=Path, default=MOVIES_JSON,
                    help="per-movie settings (default: movies.json at the repository root)")
    a = ap.parse_args()

    recon_root = Path(a.clean_recon)
    src_dir = Path(a.source_dir)
    movies = a.movies or sorted(p.name for p in recon_root.iterdir() if p.is_dir())
    results = []
    settings = json.loads(a.movies_json.read_text())
    for m in movies:
        hits = glob.glob(str(src_dir / f"{m}_*stabilized_cropped.tif"))
        if len(hits) != 1:
            raise SystemExit(f"{m}: expected one {m}_*stabilized_cropped.tif in {src_dir}, found {len(hits)}")
        cut = int(settings.get(m, {}).get("frames_dropped_after_bleach", 0))
        results.append(correct_one(m, Path(hits[0]), recon_root / m, cut))
    if results and a.qc_out:
        make_qc(results, Path(a.qc_out))
    print(f"corrected {len(results)} movie(s)")


if __name__ == "__main__":
    main()
