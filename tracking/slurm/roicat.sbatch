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

# Never fall back to CPU silently (ROICaT would just run on CPU if torch can't see CUDA)
"$ROICAT_PY" -c "import sys, torch; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA', torch.version.cuda, '->', torch.cuda.get_device_name(0) if ok else 'CUDA NOT AVAILABLE'); sys.exit(0 if ok else 1)" \
    || { [ "${ALLOW_CPU:-0}" = 1 ] || { echo "refusing to run ROICaT without a usable GPU (set ALLOW_CPU=1 to override)"; exit 1; }; }

# GPU use: sample utilisation and memory every 15 s for the whole run; summary at exit
GPULOG=/oscar/home/rtripp/data/rtripp/caiman_classifier_model/logs/trk_roicat_gpu_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${PLANE}.csv
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 15 > "$GPULOG" &
SMI=$!
gpu_summary() {
    kill "$SMI" 2>/dev/null || true
    awk -F', ' '{n++; if ($2 > mu) mu = $2; if ($3 > mm) mm = $3; if ($2 >= 10) busy++; s += $2}
        END {if (n) printf "GPU summary: %d samples (15 s), mean util %.0f%%, max util %d%%, busy (>=10%%) %.0f%% of samples, peak memory %d MiB\n", n, s / n, mu, 100 * busy / n, mm;
             else print "GPU summary: no samples"}' "$GPULOG"
    echo "per-sample log: $GPULOG"
}
trap gpu_summary EXIT
"$ROICAT_PY" "$OLL_PROC_REPO/oll_roicat.py" --mouse-id "$MOUSE" --plane "$PLANE" --um-per-pixel "$UM" \
    --seg-root "$PROC/Segmentation_caImAn_002" --out-root "$PROC/CellTracking_002/_roicat_raw/$RUN" \
    --seed "$SEED" "${@:2}"
