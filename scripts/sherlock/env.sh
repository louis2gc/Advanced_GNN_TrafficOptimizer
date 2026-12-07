# Sourced by the Sherlock job scripts (submit them from the repository root).
# Override any of these before sbatch, e.g. TRAFFIC_DATA=$SCRATCH/traffic sbatch ...
set -euo pipefail
export REPO=${SLURM_SUBMIT_DIR:-$PWD}
export TRAFFIC_ENV=${TRAFFIC_ENV:-$GROUP_HOME/$USER/envs/traffic}         # conda env (not purged)
export TRAFFIC_DATA=${TRAFFIC_DATA:-$GROUP_SCRATCH/$USER/traffic}         # demand/, runs/, tlc/ (regenerable, purged after 90 days)
export TRAFFIC_RESULTS=${TRAFFIC_RESULTS:-$GROUP_HOME/$USER/results}      # non-purged copy of finished runs
export TLC=$TRAFFIC_DATA/tlc SCEN=$TRAFFIC_DATA/demand/scenarios
export PIP_CACHE_DIR=$SCRATCH/.cache/pip XDG_CACHE_HOME=$SCRATCH/.cache MPLCONFIGDIR=$SCRATCH/.cache/mpl
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
if [ "${TRAFFIC_NO_ACTIVATE:-0}" != 1 ]; then
  source ~/miniforge3/etc/profile.d/conda.sh
  conda activate "$TRAFFIC_ENV"
  # The eclipse-sumo binary links libXrender/libGL, which the env provides but the compute nodes lack.
  # This shadows the system libcurl, so downloads run under `env -u LD_LIBRARY_PATH`.
  export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  # run the sumo binaries directly instead of the pip Python launcher (one interpreter start per episode on NFS)
  export PATH=$(python -c "import sumo, os; print(os.path.join(sumo.SUMO_HOME, 'bin'))"):$PATH
  cd "$REPO"
  echo "host $(hostname) job ${SLURM_JOB_ID:-none} commit $(git rev-parse --short HEAD) $(sumo --version | head -1) torch $(python -c 'import torch;print(torch.__version__)')"
fi
