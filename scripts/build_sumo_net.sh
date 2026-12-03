#!/usr/bin/env bash
# Convert the OSM extract (Lower Manhattan, bounds in data/map.osm) into a SUMO network.
# Usage: bash scripts/build_sumo_net.sh   (run with .venv activated or SUMO on PATH)
set -euo pipefail
OSM="${1:-data/map.osm}"; OUT="${2:-data/sumo}"; mkdir -p "$OUT"
BBOX="-74.0209900,40.7003600,-74.0023600,40.7098600"   # minlon,minlat,maxlon,maxlat from <bounds>
SH="${SUMO_HOME:-$(python -c 'import sumo;print(sumo.SUMO_HOME)')}"
netconvert \
  --osm-files "$OSM" \
  --type-files "$SH/data/typemap/osmNetconvert.typ.xml" \
  --keep-edges.in-geo-boundary "$BBOX" \
  --keep-edges.by-vclass passenger \
  --remove-edges.isolated \
  --geometry.remove --roundabouts.guess --ramps.guess \
  --junctions.join --junctions.corner-detail 5 \
  --tls.guess-signals --tls.discard-simple --tls.join \
  --tls.unset 42451375 --tls.join-exclude 246858654,42451375,cluster_1772136801_246923513_4145439094_4207802391 \
  --tls.default-type static \
  --junctions.right-before-left.speed-threshold 0 \
  --no-turnarounds.except-deadend \
  --osm.turn-lanes --osm.lane-access \
  --output.street-names --output.original-names \
  --edges.join \
  -o "$OUT/lower_manhattan.net.xml" 2>&1 | grep -v "^Warning: Discarding" | tail -25

# Roads cut exactly at a junction by the bbox get a 60 m stub beyond the map edge (README, section 3).
python scripts/extend_boundary.py "$OUT/lower_manhattan.net.xml" | tail -1

# Hand corrections from imagery (lane connections), then rebuild signal programs for the changed junctions.
netconvert -s "$OUT/lower_manhattan.net.xml" --node-files data/sumo/fixes/nodes.nod.xml \
  --edge-files data/sumo/fixes/edges.edg.xml \
  --connection-files data/sumo/fixes/connections.con.xml \
  --tls.rebuild -o "$OUT/lower_manhattan.net.xml" 2>&1 | grep -E "^Error|Success"

# Give merging highway streams the same green (netconvert splits them as if they crossed).
python scripts/fix_tls.py "$OUT/lower_manhattan.net.xml"
