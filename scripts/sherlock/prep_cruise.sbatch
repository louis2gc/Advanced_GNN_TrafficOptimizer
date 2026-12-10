#!/bin/bash
#SBATCH --job-name=cruise-prep
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --array=0-61
#SBATCH --output=runs/logs/%x-%A_%a.out
# Cruise scenarios (~50% ride-hailing on the road) for every day of data/splits/*.txt, 2 days per array task:
# prepare (100% TLC requests, background thinned per hour from data/sumo/cruise_calibration.json) and hourly
# snapshots at background levels 0.8 / 1.0 / 1.2. Output: $TRAFFIC_DATA/cruise/<date>/. Rerunning skips done days.
source scripts/sherlock/env.sh
OUT=$TRAFFIC_DATA/cruise; mkdir -p $OUT
DAYS=($(cat data/splits/*.txt | sort))
fail=0
for D in ${DAYS[@]:$((SLURM_ARRAY_TASK_ID * 2)):2}; do
  S=$OUT/$D; t0=$SECONDS
  if [ -f $S/states/1.2/fleet_82800.pkl ]; then echo "$D done already"; continue; fi
  [ -f $S/requests.json ] || python -m sim.rides.cruise prepare --date $D --raw $TLC --output $S > $OUT/$D.prepare.log 2>&1 \
    || { echo "$D prepare FAILED"; fail=1; continue; }
  if python -m sim.rides.cruise snapshot $S > $OUT/$D.snapshot.log 2>&1; then   # SUMO warnings: gzip the log
    gzip -f $OUT/$D.snapshot.log; mv $OUT/$D.prepare.log $OUT/$D.snapshot.log.gz $S/; echo "$D ok $((SECONDS - t0)) s"
  else
    echo "$D snapshot FAILED"; fail=1
  fi
done
exit $fail
