#!/bin/bash
# Review the proposed cell identities in napari and fix swaps before building (conda env eht_napari).
# Usage: ./review.sh <movie> [frame_interval] [--decisions <csv>] [seed.py options]
# Run from the data folder (holding stores/ and reconstructed/) or set EHT_DATA_ROOT.
here="$(cd "$(dirname "$0")" && pwd)"
ROOT="${EHT_DATA_ROOT:-$PWD}"
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
if [ $# -lt 1 ] || [ "${1#-}" != "$1" ]; then
  echo "usage: ./review.sh <movie> [frame_interval] [--decisions <csv>] [seed.py options]"; exit 2
fi
S="$1"; shift
every=()
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then every=(--every "$1"); shift; fi
exec python -m eht_annot.app.seed --review --data-root "$ROOT" --sample "$S" "${every[@]}" "$@"
