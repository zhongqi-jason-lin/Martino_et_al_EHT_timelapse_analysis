"""Open one movie in the mask annotator (needs napari).

The data root is --data-root, else $EHT_DATA_ROOT, else the current folder. It holds
reconstructed/<movie>/ (<movie>_relabeled_recon.tif, membrane_full_recon.tif, manifest_recon.json),
which is never modified, and stores/<movie>/, where edits are saved.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

import tifffile


def _data_root(arg=None) -> Path:
    """The data root: `arg` (--data-root), else $EHT_DATA_ROOT, else the current folder."""
    return Path(arg or os.environ.get("EHT_DATA_ROOT") or ".")


def _resolve_input(value, root, what):
    """Resolve a path as given, else relative to the data root."""
    p = Path(value)
    if p.exists():
        return p
    if root is not None:
        alt = Path(root) / value
        if alt.exists():
            print(f"[load] {what}: {alt}")
            return alt
    sys.exit(f"error: {what} not found: {value}")


def _resolve_paths(a) -> tuple[Path, Path, Path | None]:
    """(reconstructed/<movie>, stores/<movie>, data root) for the parsed arguments."""
    if a.recon_dir or a.store_dir:
        if not (a.recon_dir and a.store_dir):
            sys.exit("error: give both --recon-dir and --store-dir")
        return Path(a.recon_dir), Path(a.store_dir), None
    if not a.sample:
        sys.exit("error: give --sample <movie>")
    root = _data_root(a.data_root)
    return root / "reconstructed" / a.sample, root / "stores" / a.sample, root


def _list_samples(data_root):
    rd = Path(data_root) / "reconstructed"
    if not rd.is_dir():
        sys.exit(f"error: {rd} not found")
    samples = sorted(p.name for p in rd.iterdir() if p.is_dir())
    print(f"movies under {rd}:")
    for s in samples:
        ok = (rd / s / f"{s}_relabeled_recon.tif").exists()
        print(f"  {s}{'' if ok else '   (no relabeled_recon.tif)'}")


def _load(recon_dir: Path):
    movie = recon_dir.name
    manifest_path = recon_dir / "manifest_recon.json"
    labels_path = recon_dir / f"{movie}_relabeled_recon.tif"
    membrane_path = recon_dir / "membrane_full_recon.tif"
    for p in (manifest_path, labels_path, membrane_path):
        if not p.exists():
            sys.exit(f"error: file not found: {p}")
    manifest = json.loads(manifest_path.read_text())
    labels = _read_tzyx(labels_path)
    membrane = _read_tzyx(membrane_path)
    return movie, manifest, labels_path, labels, membrane


def _read_tzyx(path: Path):
    """Memory-map the TIFF, or read it into memory if it is compressed."""
    try:
        return tifffile.memmap(path, mode="r")               # TZYX, read-only
    except ValueError:
        arr = tifffile.imread(path)
        print(f"[load] {path.name} is compressed; read into memory ({arr.nbytes / 1e6:.0f} MB).")
        return arr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", metavar="MOVIE", help="movie name (a folder under reconstructed/)")
    ap.add_argument("--data-root", help="folder holding reconstructed/ and stores/ "
                                        "(default: $EHT_DATA_ROOT, else the current folder)")
    ap.add_argument("--recon-dir", help="reconstructed/<movie> folder; with --store-dir, "
                                        "instead of --sample")
    ap.add_argument("--store-dir", help="folder where edits are saved; with --recon-dir")
    ap.add_argument("--list", action="store_true", help="list the movies under the data root")
    ap.add_argument("--proposals", metavar="DIR",
                    help="proposal set to step through (Shift-A accept, Shift-R reject); "
                         "format in eht_annot/app/proposals.py")
    a = ap.parse_args(argv)

    if a.list:
        _list_samples(_data_root(a.data_root))
        return

    recon_dir, store_dir, data_root = _resolve_paths(a)
    # check paths before the large load
    proposals_path = (_resolve_input(a.proposals, data_root, "--proposals directory")
                      if a.proposals else None)
    movie, manifest, labels_path, labels, membrane = _load(recon_dir)

    import napari  # here, so --help and --list work without napari
    from eht_annot.store.annotation_store import AnnotationStore
    from eht_annot.app.model import AppModel
    from eht_annot.app.viewer import AnnotationViewer

    store_dir.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.open(labels_path, store_dir)     # checks the base labels' hash
    model = AppModel(store)

    print(f"[eht-annot] {movie}: {labels.shape[0]} frames, store {store_dir}")
    av = AnnotationViewer(model=model, movie=movie, manifest=manifest,
                          labels=labels, membrane=membrane, proposals_dir=proposals_path)
    av.info()
    napari.run()


if __name__ == "__main__":
    main()
