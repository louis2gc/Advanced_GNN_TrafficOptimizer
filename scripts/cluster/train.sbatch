#!/bin/bash
#SBATCH --job-name=traffic-train
#SBATCH --partition=normal
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-3
#SBATCH --output=runs/logs/%x-%A_%a.out
# PPO on the Jan-Apr training weekdays (data/splits/train.txt), 30-min windows anywhere in 00:00-24:00,
# background demand drawn in [0.4, 0.6] per episode. One array task per variant. ~4-5 min per iteration on
# the cluster, so 1000 iterations exceed the 48 h limit: resubmit the same command and each run continues (--resume).
#   ITERS=1000 sbatch scripts/cluster/train.sbatch
source scripts/cluster/env.sh
ITERS=${ITERS:-1000}
VARIANTS=(traffic fleet_routes all_routes fleet_routes)
EXTRA=("" "" "" "--no-graph")
NAMES=(big_traffic big_fleet_routes big_all_routes big_fleet_routes_nograph)
i=$SLURM_ARRAY_TASK_ID
SCENARIOS=$(sed "s|^|$SCEN/|" data/splits/train.txt)
for s in $SCENARIOS; do [ -f $s/balanced.sumocfg ] || { echo "missing scenario $s"; exit 1; }; done
python -m rl.train --env sumo --variant ${VARIANTS[$i]} ${EXTRA[$i]} --scenarios $SCENARIOS \
    --window-s 1800 --start 0 --end 86400 --demand-range 0.4 0.6 --iters $ITERS --episodes-per-iter 2 \
    --ckpt-every 50 --resume --seed 0 --name ${NAMES[$i]}
mkdir -p $TRAFFIC_RESULTS/${NAMES[$i]}
cp -r runs/${NAMES[$i]}/. $TRAFFIC_RESULTS/${NAMES[$i]}/
