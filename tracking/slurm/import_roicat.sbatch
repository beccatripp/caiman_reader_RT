#!/bin/bash
# ROICaT output -> canonical track tables (after roicat.sbatch has finished)
#   sbatch --array=0-1 tracking/slurm/import_roicat.sbatch --mouse RB06
#SBATCH -J trk_import_roicat
#SBATCH -p batch
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -o /oscar/home/rtripp/data/rtripp/caiman_classifier_model/logs/%x_%A_%a.out
set -euo pipefail
source "${TRK_REPO:-/oscar/home/rtripp/data/rtripp/caiman_reader_RT}/tracking/slurm/_common.sh"
"$PY" "$REPO/tracking/scripts/import_roicat.py" "$@"
