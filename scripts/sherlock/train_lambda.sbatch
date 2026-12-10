#!/bin/bash
#SBATCH --job-name=lambda-train
#SBATCH --partition=normal
#SBATCH --time=09:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --array=0-3
#SBATCH --output=runs/logs/%x-%A_%a.out
# Lambda study on fleet_routes (same setup as train_cruise.sbatch): AdamW with lambda_bg 0.5 / 1 / 2, plus an
# Adam control at lambda_bg 1 to see whether AdamW helps. The checkpoint and lambda are chosen on May
# (rl/validate.py). Resubmit the same command to continue (--resume).
#   ITERS=200 sbatch scripts/sherlock/train_lambda.sbatch
source scripts/sherlock/env.sh
ITERS=${ITERS:-200}
LAMBDAS=(0.5 1 2 1)
OPTS=(adamw adamw adamw adam)
NAMES=(lam_adamw_0.5 lam_adamw_1 lam_adamw_2 lam_adam_1)
i=$SLURM_ARRAY_TASK_ID
SCENARIOS=$(sed "s|^|$TRAFFIC_DATA/cruise/|" data/splits/train.txt)
for s in $SCENARIOS; do [ -f $s/states/1.2/fleet_82800.pkl ] || { echo "missing scenario $s"; exit 1; }; done
python -m rl.train --env sumo --variant fleet_routes --scenarios $SCENARIOS \
    --window-s 1800 --start 0 --end 86400 --demand-levels 0.8 1.0 1.2 --event-prob 0.25 \
    --lambda-bg ${LAMBDAS[$i]} --optimizer ${OPTS[$i]} \
    --workers $SLURM_CPUS_PER_TASK --minibatch 256 --iters $ITERS --ckpt-every 25 --resume --seed 0 \
    --name ${NAMES[$i]} 2>&1 | grep --line-buffered -vE "emergency braking|^Warning|Error: Answered|Retrying in"
mkdir -p $TRAFFIC_RESULTS/${NAMES[$i]}
cp -r runs/${NAMES[$i]}/. $TRAFFIC_RESULTS/${NAMES[$i]}/
