"""Convert every CZI movie in a folder to an ImageJ hyperstack TIF (TZCYX), written beside the CZI.

Usage: python convert_czi_to_tif.py [<czi_dir>]
"""

import argparse
import os
import glob
import numpy as np
from aicspylibczi import CziFile
import tifffile


def convert_one(czi_path: str) -> str:
    """Read a CZI and write an ImageJ hyperstack TIF. Returns output path."""
    czi = CziFile(czi_path)
    name = os.path.splitext(os.path.basename(czi_path))[0]
    out_path = os.path.join(os.path.dirname(czi_path), f"{name}.tif")

    data, dims = czi.read_image()
    order = "".join(d for d, _ in dims)
    if order != "HTCZYX" or data.shape[0] != 1:
        raise SystemExit(f"{czi_path}: expected dimensions HTCZYX with one H, got {order} {data.shape}")
    data = data[0]  # (T, C, Z, Y, X)

    data = np.swapaxes(data, 1, 2)  # TZCYX for Fiji

    print(f"  Writing {out_path}")
    print(f"    shape (TZCYX): {data.shape}, dtype: {data.dtype}")

    tifffile.imwrite(
        out_path,
        data,
        imagej=True,
        metadata={"axes": "TZCYX"},
    )

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"    Done, {size_mb:.0f} MB")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Convert CZI movies to TZCYX TIF hyperstacks.")
    ap.add_argument("czi_dir", nargs="?", default=".",
                    help="folder with the CZI files (default: current folder)")
    args = ap.parse_args()

    czis = sorted(glob.glob(os.path.join(os.path.abspath(args.czi_dir), "*.czi")))
    print(f"Found {len(czis)} CZI files\n")
    for i, path in enumerate(czis, 1):
        print(f"[{i}/{len(czis)}] {os.path.basename(path)}")
        convert_one(path)
        print()
    print("All done.")


if __name__ == "__main__":
    main()
