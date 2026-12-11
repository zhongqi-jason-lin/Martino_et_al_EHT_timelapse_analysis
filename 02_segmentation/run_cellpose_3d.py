"""Segment each frame of a TZCYX movie with Cellpose-SAM: 2D per Z plane on the membrane channel, stitched in Z.

Writes <stem>_labels.tif (TZYX) and <stem>.json (input, model, parameters, run time) to the output folder.
Usage: python run_cellpose_3d.py --input <movie.tif> --model <model> --output-dir <dir> [--params <json>]
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import tifffile

DEFAULT_PARAMS = Path(__file__).resolve().parent / "cellpose_params.json"
REQUIRED = {"diameter", "flow_threshold", "cellprob_threshold", "min_size", "stitch_threshold"}


def run_3d_stitch(vol_zyx: np.ndarray, model, params: dict) -> np.ndarray:
    masks, flows, styles = model.eval(
        vol_zyx,
        do_3D=False,
        z_axis=0,
        stitch_threshold=params["stitch_threshold"],
        diameter=params["diameter"] or None,
        flow_threshold=params["flow_threshold"],
        cellprob_threshold=params["cellprob_threshold"],
        min_size=params["min_size"],
    )
    return masks.astype(np.uint16)


def main():
    ap = argparse.ArgumentParser(description="Cellpose-SAM segmentation of a TZCYX movie, 2D per plane stitched in Z.")
    ap.add_argument("--input", required=True, type=Path, help="stabilized, cropped TZCYX movie")
    ap.add_argument("--model", required=True, type=Path, help="Cellpose model weights")
    ap.add_argument("--params", type=Path, default=DEFAULT_PARAMS,
                    help="Cellpose parameters (default: cellpose_params.json beside this script)")
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    params = json.loads(args.params.read_text())
    missing = REQUIRED - params.keys()
    if missing:
        raise SystemExit(f"{args.params} is missing {sorted(missing)}")
    if not float(params["stitch_threshold"] or 0) > 0:
        raise SystemExit(f"stitch_threshold must be > 0 in {args.params}")

    print(f"[load] TIF {args.input}")
    arr = tifffile.imread(args.input)
    print(f"       shape={arr.shape} dtype={arr.dtype}")
    if arr.ndim != 5 or arr.shape[2] != 2:
        raise SystemExit(f"expected a TZCYX movie with 2 channels, got shape {arr.shape}")
    img = arr[:, :, 0, :, :]  # membrane, TZYX

    if not Path(args.model).is_file():
        raise SystemExit(f"no model file at {args.model}")  # Cellpose would fall back to its generic model
    print(f"[load] model {args.model}")
    from cellpose import models  # slow import
    model = models.CellposeModel(pretrained_model=str(args.model), gpu=True)

    stem = args.input.stem
    t0 = time.time()
    T = img.shape[0]
    out_labels = np.zeros_like(img, dtype=np.uint16)
    for t in range(T):
        mt = run_3d_stitch(img[t], model, params)
        out_labels[t] = mt
        print(f"  t={t}/{T-1}: {int(mt.max())} cells")
    out_tif = args.output_dir / f"{stem}_labels.tif"
    tifffile.imwrite(out_tif, out_labels, compression="zlib", metadata={"axes": "TZYX"})
    n_cells = int(out_labels.max())

    dt = time.time() - t0
    record = {
        "input": str(args.input),
        "model": str(args.model),
        "params": params,
        "runtime_s": round(dt, 2),
        "output_tif": str(out_tif),
        "n_labels_max": n_cells,
    }
    (args.output_dir / f"{stem}.json").write_text(json.dumps(record, indent=2))
    print(f"[done] {out_tif}  runtime={dt:.1f}s  n_cells_max={n_cells}")


if __name__ == "__main__":
    main()
