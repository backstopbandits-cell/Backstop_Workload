#!/bin/bash
# Catcher strain study: build the per-season catcher game log + framing for every season.
# Usage: bash run_all.sh <raw dir with statcast_<y>.csv.gz, runners_<y>.csv.gz, abs_<y>.csv.gz> <fg csv> <out dir> [years...]
set -e
RAW=$1; FG=$2; OUT=$3; shift 3
YEARS=${@:-2021 2022 2023 2024 2025 2026}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
for y in $YEARS; do
  echo "=== $y ==="
  SC="$RAW/statcast_$y.csv.gz"; ABS="$RAW/abs_$y.csv.gz"; [ -f "$ABS" ] || ABS=none
  python "$HERE/gamelog.py" "$SC" "$OUT/gamelog_$y.csv"
  python "$HERE/pressure_difficulty.py" "$SC" "$OUT/gamelog_$y.csv" "$OUT"
  python "$HERE/add_runners.py" "$SC" "$RAW/runners_$y.csv.gz" "$ABS" "$OUT/gamelog_$y.csv"
  python "$HERE/framing.py" "$SC" "$FG" "$OUT" "$ABS"
done
echo done
