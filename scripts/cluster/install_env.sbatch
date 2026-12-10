#!/bin/bash
#SBATCH --job-name=traffic-env
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=runs/logs/%x-%j.out
# Conda env for SUMO + PyTorch on the cluster (glibc 2.17): scientific stack from conda-forge (pip would build
# pyarrow from source), torch 2.5.1 CPU (last manylinux2014 wheel), eclipse-sumo 1.28.0 (manylinux2014 wheel).
TRAFFIC_NO_ACTIVATE=1 source scripts/cluster/env.sh
export CONDA_PKGS_DIRS=$SCRATCH/.cache/conda-pkgs
source ~/miniforge3/etc/profile.d/conda.sh
[ -d "$TRAFFIC_ENV" ] || conda create -y -p "$TRAFFIC_ENV" python=3.11 pip
conda install -y -p "$TRAFFIC_ENV" -c conda-forge python=3.11 "numpy<2.3" pandas pyarrow scipy shapely pyproj pyshp \
    matplotlib-base requests pytest xorg-libxrender libgl
conda activate "$TRAFFIC_ENV"
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
pip install --only-binary=:all: eclipse-sumo==1.28.0 traci==1.28.0 sumolib==1.28.0
pip freeze > "$TRAFFIC_ENV/../traffic-requirements.txt"
conda list -p "$TRAFFIC_ENV" --explicit > "$TRAFFIC_ENV/../traffic-conda-explicit.txt"
python -c "import torch, traci, sumolib, pandas, pyarrow; print('torch', torch.__version__, 'pandas', pandas.__version__)"
LD_LIBRARY_PATH=$TRAFFIC_ENV/lib sumo --version | head -1
