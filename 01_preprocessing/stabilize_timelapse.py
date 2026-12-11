"""Correct Y and Z drift in timelapse movies by frame-to-frame phase cross-correlation.

Y from max-Z projections, Z from max-Y projections; X is not corrected (vessel growth).
Usage: python stabilize_timelapse.py <tif_dir>
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import tifffile
from skimage.registration import phase_cross_correlation

# max single-frame shift (px)
MAX_DZ = 8
MAX_DY = 15
SMOOTH_WINDOW = 5  # frames, Z-shift moving average

# shifts are zero-centred on the median of these frames
REF_START = 10
REF_END = 20


def find_tifs(data_dir: str) -> list[str]:
    """Find input TIFs, skipping stabilized outputs."""
    all_tifs = sorted(glob.glob(os.path.join(os.path.abspath(data_dir), "*.tif")))
    return [f for f in all_tifs if "_stabilized" not in os.path.basename(f)]


def _detrend_range(n_t: int) -> tuple[int, int]:
    """Choose detrend window, falling back to the middle third for short movies."""
    if n_t >= REF_END:
        return REF_START, REF_END
    mid = n_t // 2
    half = max(2, n_t // 6)
    return mid - half, mid + half


def compute_shifts(membrane: np.ndarray) -> np.ndarray:
    """Integer (dz, dy, 0) shift per frame for a TZYX membrane stack."""
    n_t = membrane.shape[0]
    if n_t < SMOOTH_WINDOW:
        raise SystemExit(f"drift correction needs at least {SMOOTH_WINDOW} frames, got {n_t}")
    cumul_y = np.zeros(n_t, dtype=float)
    cumul_z = np.zeros(n_t, dtype=float)
    rej_y = 0
    rej_z = 0

    mips = membrane.max(axis=1)       # (T, Y, X)
    xz_projs = membrane.max(axis=2)   # (T, Z, X)

    for t in range(1, n_t):
        delta_yx, _, _ = phase_cross_correlation(
            mips[t - 1], mips[t], upsample_factor=10
        )
        dy = float(delta_yx[0])
        if abs(dy) > MAX_DY:
            cumul_y[t] = cumul_y[t - 1]
            rej_y += 1
        else:
            cumul_y[t] = cumul_y[t - 1] + dy

        delta_zx, _, _ = phase_cross_correlation(
            xz_projs[t - 1], xz_projs[t], upsample_factor=10
        )
        dz = float(delta_zx[0])
        if abs(dz) > MAX_DZ:
            cumul_z[t] = cumul_z[t - 1]
            rej_z += 1
        else:
            cumul_z[t] = cumul_z[t - 1] + dz

        print(f"  T={t:3d}: dz={dz:+5.2f} dy={dy:+5.1f}  "
              f"cumul=({cumul_z[t]:+6.2f},{cumul_y[t]:+6.1f})")

    if rej_y:
        print(f"  {rej_y}/{n_t - 1} Y shifts above MAX_DY ignored")
    if rej_z:
        print(f"  {rej_z}/{n_t - 1} Z shifts above MAX_DZ ignored")

    r0, r1 = _detrend_range(n_t)
    z_offset = float(np.median(cumul_z[r0:r1]))
    y_offset = float(np.median(cumul_y[r0:r1]))
    print(f"  Detrend window: frames [{r0}:{r1}], "
          f"z_offset={z_offset:+.2f}, y_offset={y_offset:+.2f}")
    cumul_z -= z_offset
    cumul_y -= y_offset

    # smooth Z so rounding does not flicker by ±1
    kernel = np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW
    cumul_z_smooth = np.convolve(cumul_z, kernel, mode='same')
    half = SMOOTH_WINDOW // 2
    cumul_z_smooth[:half] = cumul_z[:half]
    cumul_z_smooth[-half:] = cumul_z[-half:]

    shifts = np.column_stack([
        np.round(cumul_z_smooth).astype(int),
        np.round(cumul_y).astype(int),
        np.zeros(n_t, dtype=int),
    ])
    return shifts


def shift_volume(vol: np.ndarray, dz: int, dy: int, dx: int) -> np.ndarray:
    """Shift a ZYX volume by whole pixels; borders are zero-filled."""
    out = np.zeros_like(vol)
    if abs(dz) >= vol.shape[0] or abs(dy) >= vol.shape[1] or abs(dx) >= vol.shape[2]:
        return out  # shifted out of the volume

    def _slices(size, d):
        if d > 0:
            return slice(0, size - d), slice(d, size)
        elif d < 0:
            return slice(-d, size), slice(0, size + d)
        else:
            return slice(None), slice(None)

    sz_src, sz_dst = _slices(vol.shape[0], dz)
    sy_src, sy_dst = _slices(vol.shape[1], dy)
    sx_src, sx_dst = _slices(vol.shape[2], dx)

    out[sz_dst, sy_dst, sx_dst] = vol[sz_src, sy_src, sx_src]
    return out


def stabilize_one(tif_path: str, out_dir: str | None = None) -> None:
    """Stabilize one TIF; output defaults to a sibling stabilized/ folder."""
    name = os.path.splitext(os.path.basename(tif_path))[0]
    if out_dir is None:
        input_dir = os.path.dirname(os.path.abspath(tif_path))
        out_dir = os.path.join(os.path.dirname(input_dir), "stabilized")
    os.makedirs(out_dir, exist_ok=True)
    out_tif = os.path.join(out_dir, f"{name}_stabilized.tif")
    out_csv = os.path.join(out_dir, f"{name}_shifts.csv")

    print(f"\n{'=' * 60}")
    print(f"Processing: {name}")
    print(f"{'=' * 60}")

    data = tifffile.imread(tif_path)  # (T, Z, C, Y, X)
    print(f"  Loaded: shape={data.shape}, dtype={data.dtype}")

    n_t, n_z, n_c, n_y, n_x = data.shape

    membrane = data[:, :, 0, :, :]  # (T, Z, Y, X)

    print("  Computing shifts (sequential frame-to-frame)...")
    shifts = compute_shifts(membrane)

    max_shift = np.abs(shifts).max(axis=0)
    print(f"  Max absolute cumulative shifts: dz={max_shift[0]}, dy={max_shift[1]}, dx={max_shift[2]}")

    print("  Applying shifts...")
    corrected = np.empty_like(data)
    for t in range(n_t):
        dz, dy, dx = shifts[t]
        if dz == 0 and dy == 0 and dx == 0:
            corrected[t] = data[t]
        else:
            for c in range(n_c):
                corrected[t, :, c] = shift_volume(data[t, :, c], dz, dy, dx)

    print(f"  Writing {out_tif}")
    tifffile.imwrite(out_tif, corrected, imagej=True, metadata={"axes": "TZCYX"})
    size_mb = os.path.getsize(out_tif) / 1e6
    print(f"    {size_mb:.0f} MB")

    df = pd.DataFrame(shifts, columns=["dz", "dy", "dx"])
    df.insert(0, "timepoint", range(len(shifts)))
    df.to_csv(out_csv, index=False)
    print(f"  Shifts saved to {out_csv}")


def main():
    parser = argparse.ArgumentParser(
        description="Correct Y and Z drift by phase cross-correlation of 2D projections "
                    "(Y from max-Z, Z from max-Y); writes to a stabilized/ folder beside <data_dir>."
    )
    parser.add_argument(
        "data_dir",
        help="folder with the TZCYX TIF hyperstacks",
    )
    args = parser.parse_args()

    tifs = find_tifs(args.data_dir)
    print(f"Found {len(tifs)} TIF files to stabilize\n")

    for i, path in enumerate(tifs, 1):
        print(f"[{i}/{len(tifs)}] {os.path.basename(path)}")
        stabilize_one(path)

    print(f"\n{'=' * 60}")
    print("All done.")


if __name__ == "__main__":
    main()
