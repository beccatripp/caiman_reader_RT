#!/bin/bash
# Pass-1 method B: registration + footprint IoU + Hungarian (tracking/trk/baseline.py)
#   sbatch --array=0-1 tracking/slurm/match_baseline.sbatch --mouse RB06
#SBATCH -J trk_baseline
#SBATCH -p batch
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -o /oscar/home/rtripp/data/rtripp/caiman_classifier_model/logs/%x_%A_%a.out
set -euo pipefail
source "${TRK_REPO:-/oscar/home/rtripp/data/rtripp/caiman_reader_RT}/tracking/slurm/_common.sh"
"$PY" "$REPO/tracking/scripts/match_baseline.py" "$@"
