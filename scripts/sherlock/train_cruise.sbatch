#!/bin/bash
#SBATCH --job-name=cruise-train
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --array=0-3
#SBATCH --output=runs/logs/%x-%A_%a.out
# PPO on the cruise scenarios (~50% ride-hailing on the road, cruising drivers) of the Jan-Apr training days:
# 16 parallel SUMO workers = 16 episodes per iteration, whole-day 30-min windows started from hourly snapshots,
# background level drawn from 0.8 / 1.0 / 1.2, a venue event (train venues) in 25% of episodes.
# One array task per variant; resubmit the same command to continue (--resume).
#   ITERS=300 sbatch scripts/sherlock/train_cruise.sbatch
source scripts/sherlock/env.sh
ITERS=${ITERS:-300}
VARIANTS=(traffic fleet_routes all_routes fleet_routes)
EXTRA=("" "" "" "--no-graph")
NAMES=(cruise_traffic cruise_fleet_routes cruise_all_routes cruise_fleet_routes_nograph)
i=$SLURM_ARRAY_TASK_ID
SCENARIOS=$(sed "s|^|$TRAFFIC_DATA/cruise/|" data/splits/train.txt)
for s in $SCENARIOS; do [ -f $s/states/1.2/fleet_82800.pkl ] || { echo "missing scenario $s"; exit 1; }; done
python -m rl.train --env sumo --variant ${VARIANTS[$i]} ${EXTRA[$i]} --scenarios $SCENARIOS \
    --window-s 1800 --start 0 --end 86400 --demand-levels 0.8 1.0 1.2 --event-prob 0.25 \
    --workers $SLURM_CPUS_PER_TASK --minibatch 256 --iters $ITERS --ckpt-every 25 --resume --seed 0 \
    --name ${NAMES[$i]} 2>&1 | grep --line-buffered -vE "emergency braking|^Warning|Error: Answered|Retrying in"
mkdir -p $TRAFFIC_RESULTS/${NAMES[$i]}
cp -r runs/${NAMES[$i]}/. $TRAFFIC_RESULTS/${NAMES[$i]}/
