#!/bin/bash
# Pass-1 method A: ROICaT (OLL_Processing/oll_roicat.py) on Segmentation_caImAn_002, all
# sessions, all components (no filtering: rejected ROIs stay as context), fixed seed.
# One plane per array task (task index = plane number). Output goes to
# CellTracking_002/_roicat_raw/<RUN>/<mouse>/plane<n>/; oll_roicat.py stops if that exists.
#   sbatch --array=0-1 tracking/slurm/roicat.sbatch RB06
#   (then: sbatch --array=0-1 tracking/slurm/import_roicat.sbatch --mouse RB06)
#SBATCH -J trk_roicat
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -o /oscar/home/rtripp/data/rtripp/caiman_classifier_model/logs/%x_%A_%a.out
set -euo pipefail
source "${TRK_REPO:-/oscar/home/rtripp/data/rtripp/caiman_reader_RT}/tracking/slurm/_common.sh"
MOUSE=${1:?usage: sbatch --array=0-1 roicat.sbatch <mouse>}
PLANE=${SLURM_ARRAY_TASK_ID:?run as an array job: task index = plane number}
RUN=${ROICAT_RUN:-v01}
SEED=${ROICAT_SEED:-0}
UM=${UM_PER_PIXEL:-0.937}
ROICAT_PY=${ROICAT_PY:-$HOME/.conda/envs/oll_roicat_env/bin/python}
OLL_PROC_REPO=${OLL_PROC_REPO:-/oscar/home/rtripp/OLL_Processing}
PROC=/oscar/home/rtripp/data/rtripp/OLL_DATA_S2026_Processed
echo "OLL_Processing @ $(git -C "$OLL_PROC_REPO" rev-parse --short HEAD)"
grep -q -- '--seed' "$OLL_PROC_REPO/oll_roicat.py" || { echo "oll_roicat.py has no --seed: git pull OLL_Processing"; exit 1; }
"$ROICAT_PY" "$OLL_PROC_REPO/oll_roicat.py" --mouse-id "$MOUSE" --plane "$PLANE" --um-per-pixel "$UM" \
    --seg-root "$PROC/Segmentation_caImAn_002" --out-root "$PROC/CellTracking_002/_roicat_raw/$RUN" \
    --seed "$SEED" "${@:2}"
