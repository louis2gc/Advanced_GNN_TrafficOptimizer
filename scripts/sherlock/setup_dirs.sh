#!/bin/bash
# One-time, on a login node: put generated demand and training runs on scratch and link them into the repo.
#   bash scripts/sherlock/setup_dirs.sh        (from the repository root)
set -euo pipefail
D=${TRAFFIC_DATA:-$GROUP_SCRATCH/$USER/traffic}
mkdir -p "$D/demand" "$D/runs/logs" "$D/tlc"
for link in data/sumo/demand:$D/demand runs:$D/runs; do
  [ -e "${link%%:*}" ] || ln -s "${link#*:}" "${link%%:*}"
done
cp -n data/raw/tlc/taxi_zone_lookup.csv data/raw/tlc/taxi_zones.zip "$D/tlc/"
ls -ld data/sumo/demand runs
