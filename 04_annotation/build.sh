#!/bin/bash
# Build masks and tracks from the seed clicks of one movie (conda env eht_napari); the result
# opens as "<movie>_seeded".
# Usage: ./build.sh <movie> [build_from_seeds.py options]   (or <movie>_pass<N> after pass 2)
# Run from the data folder (holding stores/ and reconstructed/) or set EHT_DATA_ROOT.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
BUILDER="$here/scripts/build_from_seeds.py"
ROOT="${EHT_DATA_ROOT:-$PWD}"
if [ $# -lt 1 ] || [ "${1#-}" != "$1" ]; then
  echo "usage: ./build.sh <movie> [build_from_seeds.py options]"; exit 2
fi
S="$1"; shift

# a plain name keeps the rm -rf below inside $ROOT/stores
case "$S" in
  ""|*/*|*..*|.*) echo "Movie name '$S' must be a plain folder name."; exit 2;;
esac
if [ ! -d "$ROOT/stores" ] || [ ! -d "$ROOT/reconstructed" ]; then
  echo "No stores/ and reconstructed/ in $ROOT; run from the data folder or set EHT_DATA_ROOT."; exit 2
fi

# The review store of the previous build is cleared after the build, unless it holds hand edits.
SEEDED_STORE="$ROOT/stores/${S}_seeded"
_has_curation() {  # 0 if store $1 holds edits that exist nowhere else; reason in CURATION_WHY
  CURATION_WHY=""
  [ -d "$1" ] || return 1
  if [ -d "$1/patches" ] \
     && [ -n "$(find "$1/patches" -maxdepth 1 -name '*.npz' -print -quit 2>/dev/null)" ]; then
    CURATION_WHY="mask edits in patches/"
    return 0
  fi
  for _f in review_progress.json cell_fates.csv skipped_cells.csv; do
    if [ -s "$1/$_f" ]; then
      CURATION_WHY="$_f"
      return 0
    fi
  done
  # committed edits in the event log (an undone edit still counts)
  if [ -s "$1/annotation_events.jsonl" ]; then
    _all=$(grep -c '"operation_type"' "$1/annotation_events.jsonl" 2>/dev/null || true)
    _ur=$(grep -cE '"operation_type"[[:space:]]*:[[:space:]]*"(undo|redo)"' "$1/annotation_events.jsonl" 2>/dev/null || true)
    _all=${_all:-0}; _ur=${_ur:-0}
    if [ "$_all" -gt "$_ur" ]; then
      CURATION_WHY="$((_all - _ur)) edit(s) in annotation_events.jsonl"
      return 0
    fi
  fi
  return 1
}
if _has_curation "$SEEDED_STORE"; then
  if [ "${EHT_DISCARD_CURATION:-0}" = "1" ]; then
    echo "EHT_DISCARD_CURATION=1: $SEEDED_STORE will be deleted ($CURATION_WHY)." >&2
  else
    echo "Review store $SEEDED_STORE holds edits ($CURATION_WHY); move it, or set EHT_DISCARD_CURATION=1 to delete it." >&2
    exit 2
  fi
fi

# A <movie>_passN store has its own seeds and uses the base movie's membrane and Cellpose labels.
BASE="$(printf '%s' "$S" | sed -E 's/_pass[0-9]+.*$//')"
if [ "$BASE" = "$S" ]; then
  for p in "$ROOT/stores/${S}"_pass[0-9]*; do
    if [ -d "$p" ] && [ "${EHT_BUILD_BASE:-0}" != "1" ]; then
      echo "$p holds later identity edits; build it with ./build.sh $(basename "$p"), or set EHT_BUILD_BASE=1 to build $S."
      exit 2
    fi
  done
fi
R="$ROOT/reconstructed/$BASE"
ST="$ROOT/stores/$S"
OUT="$ROOT/reconstructed/${S}_seeded"
MEMBRANE="$R/membrane_full_recon.tif"
CELLPOSE="$R/${BASE}_relabeled_recon.tif"
[ -f "$ST/seeds.csv" ] || { echo "No seeds at $ST/seeds.csv; run ./seed.sh $S first."; exit 1; }
[ -f "$MEMBRANE" ] || { echo "No membrane at $MEMBRANE"; exit 1; }
[ -f "$CELLPOSE" ] || { echo "No Cellpose labels at $CELLPOSE"; exit 1; }
echo "seeds:     $ST/seeds.csv"
echo "membrane:  $MEMBRANE"
echo "cellpose:  $CELLPOSE"
mkdir -p "$OUT"
python "$BUILDER" \
  --seeds "$ST/seeds.csv" \
  --membrane "$MEMBRANE" \
  --cellpose "$CELLPOSE" \
  --out-labels "$OUT/${S}_seeded_relabeled_recon.tif" \
  --out-tracks "$ST/tracks.csv" \
  "$@"
cp -f "$MEMBRANE" "$OUT/membrane_full_recon.tif"
cp -f "$R/manifest_recon.json" "$OUT/manifest_recon.json"
# new labels invalidate the old review store (the seeds in stores/<movie>/ are kept)
if [ -d "$SEEDED_STORE" ]; then
  # checked again: the annotator may have saved edits during the build
  if [ "${EHT_DISCARD_CURATION:-0}" != "1" ] && _has_curation "$SEEDED_STORE"; then
    echo "Build written, but $SEEDED_STORE now holds edits ($CURATION_WHY) and was kept; set EHT_DISCARD_CURATION=1 to clear it." >&2
    exit 2
  fi
  rm -rf "$SEEDED_STORE"
fi
echo "Done. Masks: $OUT   Tracks: $ST/tracks.csv   Review: ./run.sh ${S}_seeded"
