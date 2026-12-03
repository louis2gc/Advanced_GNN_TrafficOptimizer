#!/usr/bin/env bash
# Download NYC TLC yellow taxi + HVFHV trip records (Jan-Jun 2026) and taxi-zone lookup/shapes.
# Usage: bash scripts/download_tlc.sh [out_dir] [YYYY-MM ...]
set -euo pipefail
OUT="${1:-data/raw/tlc}"; mkdir -p "$OUT"
if (( $# > 0 )); then shift; fi
if (( $# == 0 )); then set -- 2026-01 2026-02 2026-03 2026-04 2026-05 2026-06; fi
for month in "$@"; do
  if [[ ! $month =~ ^[0-9]{4}-(0[1-9]|1[0-2])$ ]]; then
    echo "Invalid month: $month (expected YYYY-MM)" >&2
    exit 2
  fi
done
BASE="https://d37ci6vzurychx.cloudfront.net"
for t in yellow_tripdata fhvhv_tripdata; do
  for month in "$@"; do
    f="${t}_${month}.parquet"
    curl -fL --retry 3 -C - -o "$OUT/$f" "$BASE/trip-data/$f"
  done
done
curl -fL --retry 3 -o "$OUT/taxi_zone_lookup.csv" "$BASE/misc/taxi_zone_lookup.csv"
curl -fL --retry 3 -o "$OUT/taxi_zones.zip" "$BASE/misc/taxi_zones.zip"
echo "TLC download complete"
