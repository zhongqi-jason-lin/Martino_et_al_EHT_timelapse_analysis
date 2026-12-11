"""Track one TZYX label movie; write the relabeled TIF and a tracks parquet.

Usage: python run_tracking.py --input <stem>_labels.tif --output-dir <dir>
"""
from __future__ import annotations
import argparse
from pathlib import Path
import tifffile

from track_cells import track_masks


def main():
    ap = argparse.ArgumentParser(description="Link Cellpose labels over time by Hungarian matching on IoU.")
    ap.add_argument("--input", required=True, type=Path, help="TZYX labels from run_cellpose_3d.py")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--iou-threshold", type=float, default=0.1,
                    help="link on IoU above this (default 0.1)")
    ap.add_argument("--max-centroid-dist-xy", type=float, default=30.0,
                    help="below the IoU threshold, link if the XY centroid distance is at most this, in px (default 30)")
    ap.add_argument("--max-centroid-dist-z", type=float, default=3.0,
                    help="below the IoU threshold, link if the Z centroid distance is at most this, in planes (default 3)")
    ap.add_argument("--max-frame-gap", type=int, default=8,
                    help="frames to look back for an unmatched cell (default 8; 1 = previous frame only)")
    args = ap.parse_args()
    if args.max_centroid_dist_xy <= 0 or args.max_centroid_dist_z < 0:
        ap.error("--max-centroid-dist-xy must be > 0 and --max-centroid-dist-z >= 0")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stack = tifffile.imread(args.input)
    print(f"[load] {args.input}  shape={stack.shape} dtype={stack.dtype}")
    assert stack.ndim == 4, f"expected TZYX; got {stack.shape}"
    print(f"[args] iou_threshold={args.iou_threshold} "
          f"max_xy={args.max_centroid_dist_xy} max_z={args.max_centroid_dist_z} "
          f"max_frame_gap={args.max_frame_gap}")
    relabeled, tracks = track_masks(
        stack,
        iou_threshold=args.iou_threshold,
        max_centroid_dist_xy=args.max_centroid_dist_xy,
        max_centroid_dist_z=args.max_centroid_dist_z,
        max_frame_gap=args.max_frame_gap,
    )

    stem = args.input.stem.removesuffix("_labels")
    rel_tif = args.output_dir / f"{stem}_relabeled.tif"
    tracks_pq = args.output_dir / f"{stem}_tracks.parquet"
    tifffile.imwrite(rel_tif, relabeled, compression="zlib",
                     metadata={"axes": "TZYX"})
    tracks.to_parquet(tracks_pq, engine="pyarrow", index=False)
    n_cells = int(tracks["cell_id"].nunique())
    T = stack.shape[0]
    print(f"[done] {rel_tif}")
    print(f"       n_unique_cells={n_cells}  n_rows={len(tracks)}  T={T}")
    print(f"       tracks: {tracks_pq}")


if __name__ == "__main__":
    main()
