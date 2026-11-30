#!/bin/bash
# Step 0 for ROICaT: roicat + torch import, GPU visible, ROInet weights present.
#   sbatch tracking/slurm/roicat_smoke.sbatch
#SBATCH -J trk_roicat_smoke
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:15:00
#SBATCH -o /oscar/home/rtripp/data/rtripp/caiman_classifier_model/logs/%x_%j.out
set -euo pipefail
source "${TRK_REPO:-/oscar/home/rtripp/data/rtripp/caiman_reader_RT}/tracking/slurm/_common.sh"
ROICAT_PY=${ROICAT_PY:-$HOME/.conda/envs/oll_roicat_env/bin/python}
nvidia-smi || true
"$ROICAT_PY" "$REPO/tracking/scripts/roicat_smoke.py"
