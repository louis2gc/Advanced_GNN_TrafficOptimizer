#!/usr/bin/env bash
# Download NYC TLC yellow taxi + HVFHV trip records (Jan-Jun 2026) and taxi-zone lookup/shapes.
# Usage: bash scripts/download_tlc.sh [out_dir]
set -euo pipefail
OUT="${1:-data/raw/tlc}"; mkdir -p "$OUT"
BASE="https://d37ci6vzurychx.cloudfront.net"
for t in yellow_tripdata fhvhv_tripdata; do
  for m in 01 02 03 04 05 06; do
    f="${t}_2026-${m}.parquet"
    curl -fL --retry 3 -C - -o "$OUT/$f" "$BASE/trip-data/$f"
  done
done
curl -fL --retry 3 -o "$OUT/taxi_zone_lookup.csv" "$BASE/misc/taxi_zone_lookup.csv"
curl -fL --retry 3 -o "$OUT/taxi_zones.zip" "$BASE/misc/taxi_zones.zip"
echo "TLC download complete"
