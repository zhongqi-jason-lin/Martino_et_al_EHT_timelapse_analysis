"""Make the annotation substrate of one movie: the tracked labels and the movie without their leading frames.

Writes <out-dir>/<movie>/ with <movie>_relabeled_recon.tif (uncompressed, so the annotation tools can
memory-map it), membrane_full_recon.tif, <movie>_stabilized_cropped_recon.tif and manifest_recon.json.
The number of leading frames dropped is "frames_dropped" for the movie in movies.json.

Usage: python make_recon.py <movie> --stabilized <stem>.tif --relabeled <stem>_relabeled.tif
           --out-dir <reconstructed_dir>
The voxel size (default 0.2071607 um x 1.0 um, used for every movie) is recorded in manifest_recon.json for the later steps.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import tifffile

MOVIES_JSON = Path(__file__).resolve().parents[1] / "movies.json"


def main():
    ap = argparse.ArgumentParser(description="Drop a movie's leading frames and write its annotation substrate.")
    ap.add_argument("movie", help="movie id, a key of movies.json")
    ap.add_argument("--stabilized", required=True, type=Path, help="TZCYX movie from crop_stabilized.py")
    ap.add_argument("--relabeled", required=True, type=Path, help="TZYX labels from run_tracking.py")
    ap.add_argument("--out-dir", required=True, type=Path, help="reconstructed/ folder; the movie gets a subfolder")
    ap.add_argument("--xy-um", type=float, default=0.2071607,
                    help="lateral pixel size in um (default 0.2071607, used for every movie)")
    ap.add_argument("--z-um", type=float, default=1.0, help="axial step in um (default 1.0)")
    ap.add_argument("--membrane-channel", type=int, default=0)
    ap.add_argument("--g3bp1-channel", type=int, default=1)
    ap.add_argument("--movies-json", type=Path, default=MOVIES_JSON,
                    help="per-movie settings (default: movies.json at the repository root)")
    a = ap.parse_args()

    settings = json.loads(a.movies_json.read_text()).get(a.movie)
    if settings is None or "frames_dropped" not in settings:
        raise SystemExit(f"{a.movies_json} has no frames_dropped for {a.movie}")
    n = int(settings["frames_dropped"])

    movie = tifffile.imread(a.stabilized)        # TZCYX
    labels = tifffile.imread(a.relabeled)        # TZYX
    if movie.ndim != 5 or labels.ndim != 4 or movie[:, :, 0].shape != labels.shape:
        raise SystemExit(f"movie {movie.shape} (TZCYX) and labels {labels.shape} (TZYX) do not match")
    n_src = movie.shape[0]
    if not 0 <= n < n_src:
        raise SystemExit(f"frames_dropped {n} is outside 0..{n_src - 1}")

    out = a.out_dir / a.movie
    out.mkdir(parents=True, exist_ok=True)
    rel_out = out / f"{a.movie}_relabeled_recon.tif"
    tifffile.imwrite(rel_out, labels[n:], metadata={"axes": "TZYX"})
    tifffile.imwrite(out / "membrane_full_recon.tif", movie[n:, :, a.membrane_channel],
                     imagej=True, metadata={"axes": "TZYX"})
    tifffile.imwrite(out / f"{a.movie}_stabilized_cropped_recon.tif", movie[n:],
                     imagej=True, metadata={"axes": "TZCYX"})

    manifest = {
        "movie": a.stabilized.stem,
        "source_tif": str(a.stabilized.resolve()),
        "relabeled_tif": str(rel_out.resolve()),
        "membrane_channel": a.membrane_channel,
        "g3bp1_channel": a.g3bp1_channel,
        "total_frames": n_src - n,
        "xy_um": a.xy_um,
        "z_um": a.z_um,
        "frames_dropped": n,
    }
    (out / "manifest_recon.json").write_text(json.dumps(manifest, indent=2))
    print(f"{a.movie}: {n_src} -> {n_src - n} frames (dropped {n}) in {out}")


if __name__ == "__main__":
    main()
