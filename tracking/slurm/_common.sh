# Sourced by the tracking sbatch scripts: repo, python, threads, header.
REPO=${TRK_REPO:-/oscar/home/rtripp/data/rtripp/caiman_reader_RT}
PY=${TRK_PY:-$HOME/.conda/envs/caiman_classifier_env/bin/python}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
echo "host $(hostname)  job ${SLURM_JOB_ID:-}  task ${SLURM_ARRAY_TASK_ID:-}  $(date)"
echo "repo $REPO @ $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
