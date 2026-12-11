"""Crop stabilized movies to the region that holds data in every frame.

Validity is taken from the membrane channel; both channels are cropped the same way.
Usage: python crop_stabilized.py <stabilized_dir> [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import tifffile


def crop_one(stab_path: str, out_dir: str) -> None:
    name = os.path.splitext(os.path.basename(stab_path))[0]
    out_path = os.path.join(out_dir, f"{name}_cropped.tif")

    print(f"\n{name}")
    data = tifffile.imread(stab_path)  # (T, Z, C, Y, X)
    print(f"  Loaded shape={data.shape}")
    membrane = data[:, :, 0]  # (T, Z, Y, X)
    n_t, n_z, n_y, n_x = membrane.shape

    # YX pixels with data in every frame
    frame_valid_yx = membrane.sum(axis=1) > 0
    common_yx = frame_valid_yx.all(axis=0)
    if not common_yx.any():
        raise RuntimeError(f"No common valid (Y, X) region for {name}")
    ys, xs = np.where(common_yx)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Z slices with data in every frame
    z_valid = (membrane.sum(axis=(2, 3)) > 0).all(axis=0)
    zidx = np.where(z_valid)[0]
    if zidx.size == 0:
        raise RuntimeError(f"No common valid Z range for {name}")
    z0, z1 = int(zidx.min()), int(zidx.max()) + 1

    cropped = data[:, z0:z1, :, y0:y1, x0:x1]
    print(f"  Crop: Z[{z0}:{z1}] Y[{y0}:{y1}] X[{x0}:{x1}] → {cropped.shape}")
    kept_pct = 100.0 * cropped.shape[1] * cropped.shape[3] * cropped.shape[4] / (n_z * n_y * n_x)
    print(f"  Kept {kept_pct:.1f}% of per-frame volume")

    os.makedirs(out_dir, exist_ok=True)
    tifffile.imwrite(out_path, cropped, imagej=True, metadata={"axes": "TZCYX"})
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"  Wrote {out_path} ({size_mb:.0f} MB)")


def main():
    ap = argparse.ArgumentParser(description="Crop stabilized TIFs to common valid region")
    ap.add_argument(
        "stab_dir",
        help="Directory containing *_stabilized.tif files",
    )
    ap.add_argument("--out-dir", default=None,
                    help="Output dir (default: sibling stabilized_cropped/)")
    args = ap.parse_args()

    stab_dir = Path(args.stab_dir)
    out_dir = args.out_dir or str(stab_dir.parent / "stabilized_cropped")

    stab_tifs = sorted(glob.glob(str(stab_dir / "*_stabilized.tif")))
    print(f"Found {len(stab_tifs)} stabilized TIFs in {stab_dir}")
    for p in stab_tifs:
        crop_one(p, out_dir)


if __name__ == "__main__":
    main()
