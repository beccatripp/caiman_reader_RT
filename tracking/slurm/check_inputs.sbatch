#!/bin/bash
# Step 0: are the inputs of each plane fit for tracking? (read-only on the data)
#   sbatch --array=0-1 tracking/slurm/check_inputs.sbatch --mouse RB06      (task 0 = plane0, 1 = plane1)
#SBATCH -J trk_check_inputs
#SBATCH -p batch
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:45:00
#SBATCH -o /oscar/home/rtripp/data/rtripp/caiman_classifier_model/logs/%x_%A_%a.out
set -euo pipefail
source "${TRK_REPO:-/oscar/home/rtripp/data/rtripp/caiman_reader_RT}/tracking/slurm/_common.sh"
"$PY" "$REPO/tracking/scripts/check_inputs.py" "$@"
