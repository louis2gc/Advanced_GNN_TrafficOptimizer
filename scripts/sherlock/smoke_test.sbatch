#!/bin/bash
#SBATCH --job-name=traffic-smoke
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=runs/logs/%x-%j.out
# End-to-end check on one day (~11 min): background demand, tests, whole-day fleet scenario, 2 PPO iterations,
# evaluation, and a whole-day run at 60% background demand (top of the training range).
source scripts/sherlock/env.sh
set -x
[ -f $TLC/fhvhv_tripdata_2026-03.parquet ] || env -u LD_LIBRARY_PATH bash scripts/download_tlc.sh $TLC 2026-03
[ -f data/sumo/demand/through.rou.xml ] || time python -m sim.build_demand --day weekday
python -m pytest tests/test_rl.py -q
S=$SCEN/2026-03-18
[ -f $S/requests.json ] || time python -m sim.rides prepare --date 2026-03-18 --raw $TLC --end 86400 --output $S
[ -f $S/balanced.sumocfg ] || time python -m sim.rides calibrate $S
time python -m rl.train --env sumo --variant fleet_routes --scenarios $S --window-s 1800 --start 0 --end 86400 \
    --demand-range 0.4 0.6 --iters 2 --episodes-per-iter 2 --name smoke
time python -m rl.evaluate --env sumo --policies webster runs/smoke --scenarios $S --seeds 1 --window-s 1800 \
    --start 0 --end 86400 --out runs/smoke/eval.csv
(cd $S && time sumo -c balanced.sumocfg --scale 1.2 --end 86400 --duration-log.statistics --no-step-log 2>&1 \
    | grep -iE "inserted|waiting|teleport|jam|duration|statistics" | head -30)
