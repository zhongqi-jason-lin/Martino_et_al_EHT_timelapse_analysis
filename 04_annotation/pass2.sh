#!/bin/bash
# Pass 2: correct cell identity over time (join fragments, split merged cells) in motile-tracker
# (conda env eht_motile).
# Usage: ./pass2.sh <movie> [open_pass2.py options, e.g. --check]
# Run from the data folder (holding stores/ and reconstructed/) or set EHT_DATA_ROOT.
here="$(cd "$(dirname "$0")" && pwd)"
ROOT="${EHT_DATA_ROOT:-$PWD}"
if [ $# -lt 1 ] || [ "${1#-}" != "$1" ]; then
  echo "usage: ./pass2.sh <movie> [open_pass2.py options]"; exit 2
fi
S="$1"; shift
exec python "$here/scripts/open_pass2.py" "$S" --root "$ROOT" "$@"
