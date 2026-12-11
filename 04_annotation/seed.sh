#!/bin/bash
# Seed annotation: click the centre of each cell on the membrane (conda env eht_napari).
# Usage: ./seed.sh <movie> [frame_interval, default 3] [seed.py options]   or   ./seed.sh --list
# Run from the data folder (holding stores/ and reconstructed/) or set EHT_DATA_ROOT.
here="$(cd "$(dirname "$0")" && pwd)"
ROOT="${EHT_DATA_ROOT:-$PWD}"
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
if [ "$1" = "--list" ]; then
  exec python -m eht_annot.app.seed --list --data-root "$ROOT"
fi
if [ $# -lt 1 ] || [ "${1#-}" != "$1" ]; then
  echo "usage: ./seed.sh <movie> [frame_interval] [seed.py options]   or   ./seed.sh --list"; exit 2
fi
S="$1"; shift
every=()
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then every=(--every "$1"); shift; fi
exec python -m eht_annot.app.seed --data-root "$ROOT" --sample "$S" "${every[@]}" "$@"
