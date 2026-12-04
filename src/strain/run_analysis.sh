#!/bin/bash
# Strain analysis, after run_all.sh has built data/derived/strain. Run from the repo root.
set -e
H=$(cd "$(dirname "$0")" && pwd)
mkdir -p data/derived/strain/work
for y in 2021 2022 2023 2024 2025 2026; do python "$H/extract_extra.py" "data/raw/statcast_$y.csv.gz" data/derived/strain/work; done
for s in build_daily windows analyze outcomes2 schedule_vars recovery score chronic chronic_bat il_test zones_evidence export_report; do
  echo "=== $s ==="; python "$H/$s.py"
done
