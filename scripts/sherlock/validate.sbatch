#!/bin/bash
#SBATCH --job-name=validate
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=runs/logs/%x-%A_%a.out
# May validation (rl/validate.py), one array task per policy listed in $POLICIES (one per line):
#   printf '%s\n' webster maxpressure > runs/val/policies.txt
#   POLICIES=runs/val/policies.txt sbatch --array=0-1 scripts/sherlock/validate.sbatch
source scripts/sherlock/env.sh
export PYTHONPATH=$PWD
P=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${POLICIES:?})
TAG=$(echo "$P" | sed -E 's|^runs/||; s|/ckpt/policy_0*|_|; s|\.pt$||; s|/|_|g')
python -m rl.validate --policy "$P" --scenario-root $TRAFFIC_DATA/cruise --workers $SLURM_CPUS_PER_TASK \
    --out runs/val/$TAG.csv 2>&1 | grep --line-buffered -vE "emergency braking|^Warning|Error: Answered|Retrying in"
mkdir -p $TRAFFIC_RESULTS/val && cp runs/val/$TAG.csv $TRAFFIC_RESULTS/val/
