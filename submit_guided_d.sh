#!/bin/bash
# ==============================================================================
# Slurm Launcher for Classifier-Guided D-Enantiomer Generation (`run_guided_d.sh`)
#
# Role in Pipeline (Section 3.5):
#   Resolves trained `HemolyticHybridNet` checkpoints across specified random
#   seeds and feature modes (`md`, `aaindex`, or `both`) and submits GPU jobs
#   on Narval running `vae_guided.py` to generate novel, unsimulated D-peptide
#   candidates (`novel_D_candidates_index.txt`).
# ==============================================================================

set -euo pipefail

#SET PATHS FOR NARVAL
ACCOUNT="#ACCOUNTNAME"
WORK_DIR=""
VENV_DIR="./venvs/peptide"
VENV_ACTIVATE="$VENV_DIR/bin/activate"
PYTHON_BIN="$VENV_DIR/bin/python"

SCRIPT_PATH="${WORK_DIR}/vae_guided.py"
INDEX_FILE="${WORK_DIR}/simulated_peptide_index.txt"
AAINDEX_CSV="${WORK_DIR}/Peptide_Amino_features.csv"

LOG_ROOT="${WORK_DIR}/logs/guided_d"
OUT_ROOT="${WORK_DIR}/guided_d_out"
CLASSIFIER_ROOT="${WORK_DIR}/new_hybrid_hemolytic_multitask_out"
CACHE_ROOT="${WORK_DIR}/new_hybdrid_extractions"

# Checkpoint & sweep settings
TRAIN_CHIRALITY="L"           # Chirality used when training the hybrid classifier ('L', 'D', or 'ALL')
TASK_MODE="multitask"         # Must match the saved hybrid_classifier checkpoint task mode
FEATURE_MODES=("both")        # e.g. ("md" "aaindex" "both")
SEEDS=(151)                   # Seeds matching trained hybrid_classifier checkpoints
CHECKPOINT_OVERRIDE=""        # Optional explicit .pt path (leave "" to auto-resolve per seed & mode)
EXTRA_SIM_FILES=()            # Optional extra CSV/index files to exclude

# Guided evolutionary & gradient-relaxation hyperparameters
MAX_RESIDUES="50"
MIN_GEN_LEN="6"
MAX_GEN_LEN="25"
MAX_LOW_HEMO_PCT="10.0"
GENERATIONS="25"
POPULATION_SIZE="128"
ELITE_SIZE="32"
TOP_K="50"
START_PEPTIDE_ID="20000"

# Slurm compute resources
TIME_LIMIT="04:00:00"
CPUS_PER_TASK="4"
MEM_LIMIT="16G"
GPUS_PER_NODE="1"

for seed in "${SEEDS[@]}"; do
  for mode in "${FEATURE_MODES[@]}"; do
    if [[ -n "${CHECKPOINT_OVERRIDE}" ]]; then
      ckpt_path="${CHECKPOINT_OVERRIDE}"
    else
      ckpt_path="${CLASSIFIER_ROOT}/${mode}/seed_${seed}/${TRAIN_CHIRALITY}_mode-${mode}_task-${TASK_MODE}_${seed}/hemolytic_hybrid_${TRAIN_CHIRALITY}_${mode}_${TASK_MODE}.pt"
    fi

    run_out_dir="${OUT_ROOT}/${mode}"
    run_log_dir="${LOG_ROOT}/${mode}/seed_${seed}"

    if [[ ! -f "${ckpt_path}" ]]; then
      echo "Skipping [mode=${mode}, seed=${seed}]: checkpoint not found at ${ckpt_path}" >&2
      continue
    fi

    mkdir -p "${run_out_dir}" "${run_log_dir}"

    extra_args=()
    if [[ "${mode}" == "aaindex" || "${mode}" == "both" ]]; then
      extra_args+=(--aaindex-csv "${AAINDEX_CSV}")
    fi
    if [[ -d "${CACHE_ROOT}" ]]; then
      extra_args+=(--cache-dir "${CACHE_ROOT}")
    fi
    if [[ ${#EXTRA_SIM_FILES[@]} -gt 0 ]]; then
      extra_args+=(--extra-simulated-files "${EXTRA_SIM_FILES[@]}")
    fi

    sbatch <<EOF
#!/bin/bash
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=guideD_${mode}_s${seed}
#SBATCH --output=${run_log_dir}/%x_%j.out
#SBATCH --error=${run_log_dir}/%x_%j.err
#SBATCH --time=${TIME_LIMIT}
#SBATCH --cpus-per-task=${CPUS_PER_TASK}
#SBATCH --mem=${MEM_LIMIT}
#SBATCH --gpus-per-node=${GPUS_PER_NODE}

set -euo pipefail

module load python/3.11
source "${VENV_ACTIVATE}"
cd "${WORK_DIR}"

echo "=== [seed=${seed}] Running vae_guided.py (mode=${mode}, ckpt=${ckpt_path}) ==="
"${PYTHON_BIN}" "${SCRIPT_PATH}" \
  --input "${INDEX_FILE}" \
  --checkpoint "${ckpt_path}" \
  --base-dir "${WORK_DIR}" \
  --output-dir "${run_out_dir}" \
  --seed "${seed}" \
  --max-residues "${MAX_RESIDUES}" \
  --min-gen-len "${MIN_GEN_LEN}" \
  --max-gen-len "${MAX_GEN_LEN}" \
  --max-low-hemo-pct "${MAX_LOW_HEMO_PCT}" \
  --generations "${GENERATIONS}" \
  --population-size "${POPULATION_SIZE}" \
  --elite-size "${ELITE_SIZE}" \
  --top-k "${TOP_K}" \
  --start-peptide-id "${START_PEPTIDE_ID}" \
  ${extra_args[@]+"${extra_args[@]}"}
EOF
  done
done
