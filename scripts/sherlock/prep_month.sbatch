#!/bin/bash
#SBATCH --job-name=traffic-prep
#SBATCH --partition=normal
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --array=1-6
#SBATCH --output=runs/logs/%x-%A_%a.out
# One array task per month 2026-0<N>: download that month's TLC trips, then prepare + calibrate every weekday of
# data/splits/*.txt in it, for the whole day (--end 86400). ~2.5 min per day, ~1 h per month. Rerunning skips done days.
source scripts/sherlock/env.sh
M=2026-0$SLURM_ARRAY_TASK_ID
for f in yellow fhvhv; do
  [ -f $TLC/${f}_tripdata_$M.parquet ] || env -u LD_LIBRARY_PATH curl -fL --retry 3 -o $TLC/${f}_tripdata_$M.parquet \
      https://d37ci6vzurychx.cloudfront.net/trip-data/${f}_tripdata_$M.parquet
done
mkdir -p $SCEN
fail=0
for D in $(cat data/splits/*.txt | grep "^$M" | sort); do
  S=$SCEN/$D; t0=$SECONDS
  if [ -f $S/balanced.sumocfg ]; then echo "$D done already"; continue; fi
  rm -rf $S   # an interrupted earlier attempt leaves a partial directory that prepare refuses
  if python -m sim.rides prepare --date $D --raw $TLC --end 86400 --output $S > $S.prepare.log 2>&1 \
     && python -m sim.rides calibrate $S > $S.calibrate.log 2>&1; then
    mv $S.prepare.log $S.calibrate.log $S/; echo "$D ok $((SECONDS - t0)) s"
  else
    echo "$D FAILED, see $S.*.log"; fail=1
  fi
done
exit $fail
