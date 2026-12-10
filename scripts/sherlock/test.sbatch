#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=normal
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=runs/logs/%x-%A_%a.out
# June test (rl/validate.py --days data/splits/test.txt): one array task per (policy, condition).
# $POLICIES lists one policy per line; tasks = n_policies x 4 conditions.
#   POLICIES=runs/test/policies.txt sbatch --array=0-23 scripts/sherlock/test.sbatch
source scripts/sherlock/env.sh
export PYTHONPATH=$PWD
CONDITIONS=(normal train_event heldout_event surge)
DAYS=${DAYS:-data/splits/test.txt}
P=$(sed -n "$((SLURM_ARRAY_TASK_ID / 4 + 1))p" ${POLICIES:?})
C=${CONDITIONS[$((SLURM_ARRAY_TASK_ID % 4))]}
TAG=$(echo "$P" | sed -E 's|^runs/||; s|/ckpt/policy_0*|_|; s|\.pt$||; s|/|_|g')
OUT=${OUT:-runs/test}
python -m rl.validate --policy "$P" --condition $C --days $DAYS --scenario-root $TRAFFIC_DATA/cruise \
    --workers $SLURM_CPUS_PER_TASK --out $OUT/$C/$TAG.csv 2>&1 \
    | grep --line-buffered -vE "emergency braking|^Warning|Error: Answered|Retrying in"
mkdir -p $TRAFFIC_RESULTS/$(basename $OUT)/$C && cp $OUT/$C/$TAG.csv $TRAFFIC_RESULTS/$(basename $OUT)/$C/
