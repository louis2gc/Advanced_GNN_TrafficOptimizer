#!/bin/bash
#SBATCH --job-name=final-train
#SBATCH --partition=normal
#SBATCH --time=09:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --array=0-2
#SBATCH --output=runs/logs/%x-%A_%a.out
# Final runs with the setting chosen on May validation (AdamW, lambda_bg 2, 175 iterations) for the variants
# not trained with it yet; fleet_routes is runs/lam_adamw_2 (checkpoint 175). Same data/setup as train_lambda.sbatch.
#   ITERS=175 sbatch scripts/sherlock/train_final.sbatch
source scripts/sherlock/env.sh
ITERS=${ITERS:-175}
VARIANTS=(traffic all_routes fleet_routes)
EXTRA=("" "" "--no-graph")
NAMES=(final_traffic final_all_routes final_fleet_routes_nograph)
i=$SLURM_ARRAY_TASK_ID
SCENARIOS=$(sed "s|^|$TRAFFIC_DATA/cruise/|" data/splits/train.txt)
for s in $SCENARIOS; do [ -f $s/states/1.2/fleet_82800.pkl ] || { echo "missing scenario $s"; exit 1; }; done
python -m rl.train --env sumo --variant ${VARIANTS[$i]} ${EXTRA[$i]} --scenarios $SCENARIOS \
    --window-s 1800 --start 0 --end 86400 --demand-levels 0.8 1.0 1.2 --event-prob 0.25 \
    --lambda-bg 2 --optimizer adamw \
    --workers $SLURM_CPUS_PER_TASK --minibatch 256 --iters $ITERS --ckpt-every 25 --resume --seed 0 \
    --name ${NAMES[$i]} 2>&1 | grep --line-buffered -vE "emergency braking|^Warning|Error: Answered|Retrying in"
mkdir -p $TRAFFIC_RESULTS/${NAMES[$i]}
cp -r runs/${NAMES[$i]}/. $TRAFFIC_RESULTS/${NAMES[$i]}/
