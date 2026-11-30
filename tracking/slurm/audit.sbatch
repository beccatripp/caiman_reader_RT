#!/bin/bash
# Audit (compute, then figures) of the newest baseline-* and roicat-* folders of each plane.
#   sbatch --array=0-1 tracking/slurm/audit.sbatch --mouse RB06 [--methods baseline-v01 roicat-v01]
#SBATCH -J trk_audit
#SBATCH -p batch
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o /oscar/home/rtripp/data/rtripp/caiman_classifier_model/logs/%x_%A_%a.out
set -euo pipefail
source "${TRK_REPO:-/oscar/home/rtripp/data/rtripp/caiman_reader_RT}/tracking/slurm/_common.sh"
"$PY" "$REPO/tracking/scripts/audit_compute.py" "$@"
ARGS=()
while [[ $# -gt 0 ]]; do case "$1" in --methods) shift; while [[ $# -gt 0 && "$1" != --* ]]; do shift; done;; *) ARGS+=("$1"); shift;; esac; done
"$PY" "$REPO/tracking/scripts/audit_plots.py" "${ARGS[@]}"
