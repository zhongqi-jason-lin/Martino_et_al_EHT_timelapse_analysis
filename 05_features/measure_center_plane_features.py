#!/usr/bin/env python
"""Measure centre-plane shape, 3D volume and G3BP1 intensity for every tracked cell and frame.

Usage: python measure_center_plane_features.py --movie <tif> --relabeled <tif> --output <parquet|csv>
The voxel size is read from the manifest_recon.json beside --movie (written by make_recon.py) unless --xy-um and --z-um
are given.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage.measure import marching_cubes, mesh_surface_area, regionprops


def center_plane_for_label(volume_zyx: np.ndarray, cell_id: int) -> int:
    coords = np.argwhere(volume_zyx == cell_id)
    if coords.size == 0:
        raise ValueError(f"cell_id={cell_id} not present")
    z_coords = coords[:, 0]
    counts = np.bincount(z_coords, minlength=volume_zyx.shape[0])
    max_count = counts.max()
    candidates = np.flatnonzero(counts == max_count)
    z_centroid = float(z_coords.mean())
    return int(candidates[np.argmin(np.abs(candidates - z_centroid))])


def _safe_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _intensity_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    if values.size == 0:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_median": float("nan"),
            f"{prefix}_max": float("nan"),
            f"{prefix}_sum": 0.0,
        }
    vals = values.astype(float)
    return {
        f"{prefix}_mean": float(vals.mean()),
        f"{prefix}_median": float(np.median(vals)),
        f"{prefix}_max": float(vals.max()),
        f"{prefix}_sum": float(vals.sum()),
    }


def _sphericity(mask_zyx: np.ndarray, xy_um: float, z_um: float) -> tuple[float, float]:
    volume_um3 = float(mask_zyx.sum()) * xy_um * xy_um * z_um
    if volume_um3 <= 0:
        return float("nan"), float("nan")
    padded = np.pad(mask_zyx.astype(np.uint8), 1, mode="constant")
    try:
        verts, faces, _normals, _values = marching_cubes(
            padded,
            level=0.5,
            spacing=(z_um, xy_um, xy_um),
        )
        surface_um2 = float(mesh_surface_area(verts, faces))
    except Exception:
        return float("nan"), float("nan")
    if surface_um2 <= 0:
        return float("nan"), surface_um2
    sph = (math.pi ** (1.0 / 3.0)) * ((6.0 * volume_um3) ** (2.0 / 3.0)) / surface_um2
    return float(sph), surface_um2


_LCC_STRUCT = ndi.generate_binary_structure(2, 1)      # 4-connectivity


def largest_component_2d(mask_yx: np.ndarray) -> np.ndarray:
    """Largest connected component of a 2D mask, so detached slivers do not count."""
    labelled, n = ndi.label(mask_yx, structure=_LCC_STRUCT)
    if n <= 1:
        return mask_yx
    sizes = ndi.sum(mask_yx, labelled, range(1, n + 1))
    return labelled == (int(np.argmax(sizes)) + 1)


def _shape_2d(mask_yx: np.ndarray, xy_um: float) -> dict[str, float]:
    mask_yx = largest_component_2d(mask_yx)
    props = regionprops(mask_yx.astype(np.uint8))
    area_px = int(mask_yx.sum())
    if not props:
        return {
            "area_center_px": 0,
            "area_center_um2": 0.0,
            "perimeter_center_um": 0.0,
            "circularity_center": float("nan"),
            "eccentricity_center": float("nan"),
            "solidity_center": float("nan"),
            "major_axis_length_um": float("nan"),
            "minor_axis_length_um": float("nan"),
            "equivalent_diameter_um": float("nan"),
            "centroid_y": float("nan"),
            "centroid_x": float("nan"),
        }
    prop = props[0]
    perimeter_px = _safe_float(prop.perimeter)
    circularity = (
        float(4.0 * math.pi * area_px / (perimeter_px * perimeter_px))
        if perimeter_px > 0
        else float("nan")
    )
    if not math.isnan(circularity):
        circularity = min(circularity, 1.0)
    return {
        "area_center_px": area_px,
        "area_center_um2": float(area_px * xy_um * xy_um),
        "perimeter_center_um": float(perimeter_px * xy_um),
        "circularity_center": circularity,
        "eccentricity_center": _safe_float(prop.eccentricity),
        "solidity_center": _safe_float(prop.solidity),
        "major_axis_length_um": _safe_float(prop.major_axis_length) * xy_um,
        "minor_axis_length_um": _safe_float(prop.minor_axis_length) * xy_um,
        "equivalent_diameter_um": _safe_float(prop.equivalent_diameter_area) * xy_um,
        "centroid_y": _safe_float(prop.centroid[0]),
        "centroid_x": _safe_float(prop.centroid[1]),
    }


def measure_stack(
    *,
    movie_tzcyx: np.ndarray,
    labels_tzyx: np.ndarray,
    g3bp1_channel: int,
    projection_radius: int,
    xy_um: float,
    z_um: float,
) -> list[dict[str, float | int]]:
    if movie_tzcyx.ndim != 5:
        raise ValueError(f"expected TZCYX movie, got shape={movie_tzcyx.shape}")
    if labels_tzyx.ndim != 4:
        raise ValueError(f"expected TZYX labels, got shape={labels_tzyx.shape}")
    if movie_tzcyx.shape[0] != labels_tzyx.shape[0] or movie_tzcyx.shape[1] != labels_tzyx.shape[1]:
        raise ValueError(f"movie/labels TZ mismatch: {movie_tzcyx.shape} vs {labels_tzyx.shape}")
    if projection_radius < 0:
        raise ValueError("projection_radius must be >= 0")

    g3bp1 = movie_tzcyx[:, :, g3bp1_channel]
    rows: list[dict[str, float | int]] = []
    voxel_um3 = xy_um * xy_um * z_um

    for t in range(labels_tzyx.shape[0]):
        frame = labels_tzyx[t]
        for cell_id_raw in np.unique(frame):
            cell_id = int(cell_id_raw)
            if cell_id == 0:
                continue
            mask_zyx = frame == cell_id
            z = center_plane_for_label(frame, cell_id)
            mask_yx = mask_zyx[z]
            z0 = max(0, z - projection_radius)
            z1 = min(g3bp1.shape[1], z + projection_radius + 1)

            center_vals = g3bp1[t, z][mask_yx]
            local_stack = g3bp1[t, z0:z1]
            local_max_vals = local_stack.max(axis=0)[mask_yx]
            local_mean_vals = local_stack.mean(axis=0)[mask_yx]
            volume_vals = g3bp1[t][mask_zyx]
            sphericity, surface_um2 = _sphericity(mask_zyx, xy_um=xy_um, z_um=z_um)

            row: dict[str, float | int] = {
                "cell_id": cell_id,
                "t": int(t),
                "center_z": int(z),
                "z_min": int(np.argwhere(mask_zyx)[:, 0].min()),
                "z_max": int(np.argwhere(mask_zyx)[:, 0].max()),
                "volume_vox": int(mask_zyx.sum()),
                "volume_um3": float(mask_zyx.sum() * voxel_um3),
                "surface_area_um2": surface_um2,
                "sphericity_3d": sphericity,
            }
            row.update(_shape_2d(mask_yx, xy_um=xy_um))
            row.update(_intensity_stats(center_vals, "g3bp1_center"))
            row.update(_intensity_stats(local_max_vals, "g3bp1_local_maxproj"))
            row.update(_intensity_stats(local_mean_vals, "g3bp1_local_meanproj"))
            row.update(_intensity_stats(volume_vals, "g3bp1_volume"))
            rows.append(row)
    return rows


def write_table(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if output.suffix == ".parquet":
        df.to_parquet(output, engine="pyarrow", index=False)
    elif output.suffix == ".csv":
        df.to_csv(output, index=False)
    else:
        raise ValueError(f"output must end with .parquet or .csv: {output}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Per cell and frame: centre-plane shape, 3D volume and G3BP1 intensity.")
    ap.add_argument("--movie", required=True, type=Path,
                    help="TZCYX movie with the same frames as the labels (<movie>_stabilized_cropped_recon.tif)")
    ap.add_argument("--relabeled", required=True, type=Path, help="TZYX label volume with one id per cell")
    ap.add_argument("--output", required=True, type=Path, help=".parquet or .csv output")
    ap.add_argument("--g3bp1-channel", type=int, default=1)
    ap.add_argument("--projection-radius", type=int, default=1,
                    help="planes on each side of the centre plane for the g3bp1_local_* projections (default 1)")
    ap.add_argument("--xy-um", type=float, default=None,
                    help="lateral pixel size in um (default: xy_um in the manifest_recon.json beside --movie)")
    ap.add_argument("--z-um", type=float, default=None,
                    help="axial step in um (default: z_um in the manifest_recon.json beside --movie)")
    args = ap.parse_args()
    if args.xy_um is None or args.z_um is None:
        man = args.movie.parent / "manifest_recon.json"
        if not man.is_file():
            raise SystemExit(f"No voxel size: {man} not found; give --xy-um and --z-um.")
        m = json.loads(man.read_text())
        args.xy_um = float(m["xy_um"]) if args.xy_um is None else args.xy_um
        args.z_um = float(m["z_um"]) if args.z_um is None else args.z_um

    movie = tifffile.imread(args.movie)
    labels = tifffile.imread(args.relabeled)
    rows = measure_stack(
        movie_tzcyx=movie,
        labels_tzyx=labels,
        g3bp1_channel=args.g3bp1_channel,
        projection_radius=args.projection_radius,
        xy_um=args.xy_um,
        z_um=args.z_um,
    )
    write_table(rows, args.output)
    print(f"[done] rows={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()
