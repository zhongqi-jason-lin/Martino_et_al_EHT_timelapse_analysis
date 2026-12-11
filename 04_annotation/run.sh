#!/bin/bash
# Open a movie or a build (<movie>_seeded) in the mask annotator (conda env eht_napari).
# Usage: ./run.sh <movie> [run.py options]   or   ./run.sh --list
# Run from the data folder (holding stores/ and reconstructed/) or set EHT_DATA_ROOT.
here="$(cd "$(dirname "$0")" && pwd)"
ROOT="${EHT_DATA_ROOT:-$PWD}"
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
if [ "$1" = "--list" ]; then
  exec python -m eht_annot.app.run --list --data-root "$ROOT"
fi
if [ $# -lt 1 ] || [ "${1#-}" != "$1" ]; then
  echo "usage: ./run.sh <movie> [run.py options]   or   ./run.sh --list"; exit 2
fi
S="$1"; shift
exec python -m eht_annot.app.run --data-root "$ROOT" --sample "$S" "$@"
