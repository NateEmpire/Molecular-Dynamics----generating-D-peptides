#!/bin/bash
# ==============================================================================
# Slurm Training & Evaluation Sweep Launcher (`run_hybrid_classifier.sh`)
#
# Role in Pipeline (Section 3.3 & 4.1):
#   Submits GPU batch jobs on Narval to run MDAnalysis feature extraction,
#   caching (`CACHE_ROOT`), training, and optional cross-chirality evaluation
#   for `hybrid_classifier.py` across specified random seeds and feature modes
#   (`md`, `aaindex`, or `both`).
# ==============================================================================

set -euo pipefail

#SET PATHS FOR NARVAL
ACCOUNT="#ACCOUNTNAME"
WORK_DIR=""
VENV_DIR="./venvs/peptide"
VENV_ACTIVATE="$VENV_DIR/bin/activate"
PYTHON_BIN="$VENV_DIR/bin/python"

SCRIPT_PATH="${WORK_DIR}/hybrid_classifier.py"
INDEX_FILE="${WORK_DIR}/simulated_peptide_index.txt"
AAINDEX_CSV="${WORK_DIR}/Peptide_Amino_features.csv"

LOG_ROOT="${WORK_DIR}/logs/new_hybrid_hemolytic_clf"
OUT_ROOT="${WORK_DIR}/new_hybrid_hemolytic_multitask_out"
CACHE_ROOT="${WORK_DIR}/new_hybdrid_extractions"

# Chirality & mode sweeps
CHIRALITY="L"                 # Training chirality filter: 'L', 'D', or 'ALL'
EVAL_CHIRALITY=""             # Optional target chirality ('L' or 'D') to score after training
CHECKPOINT_PATH=""            # Optional existing .pt checkpoint to skip training
FEATURE_MODES=("both")        # Feature subsets to sweep: ("md" "aaindex" "both")
TASK_MODE="multitask"         # Objective: 'multitask', 'regression', or 'classification'
SEEDS=(151)                   # Reproducibility random seeds

# Loss weights & path overrides
REG_LOSS_WEIGHT="0.05"
CLS_LOSS_WEIGHT="1.0"
TOPO_ROOT=""                  # Optional override for <folder_name>/system.prmtop
TRAJ_ROOT=""                  # Optional override for XTC directory
PREFIX_TEMPLATE='sim_{folder_name}'
LABEL_THRESHOLD="10.0"

# Trajectory & neural network training hyperparameters
MAX_RESIDUES="50"
STRIDE="5"
EPOCHS="50"
BATCH_SIZE="16"
LR="1e-3"
WEIGHT_DECAY="1e-4"
VAL_SIZE="0.2"
PATIENCE="12"

# Slurm compute resources
TIME_LIMIT="08:00:00"
CPUS_PER_TASK="4"
MEM_LIMIT="16G"
GPUS_PER_NODE="1"

# Boolean toggle flags ("true" or "false")
REQUIRE_HAS_XTC="false"
REUSE_FEATURES="true"
TUNE_THRESHOLD="true"

for seed in "${SEEDS[@]}"; do
  for mode in "${FEATURE_MODES[@]}"; do
    run_out_dir="${OUT_ROOT}/${mode}/seed_${seed}"
    run_log_dir="${LOG_ROOT}/${mode}/seed_${seed}"

    if [[ -n "${CHECKPOINT_PATH}" && ! -f "${CHECKPOINT_PATH}" ]]; then
      echo "Skipping [mode=${mode}, seed=${seed}]: checkpoint not found at ${CHECKPOINT_PATH}" >&2
      continue
    fi

    mkdir -p "${run_out_dir}" "${run_log_dir}" "${CACHE_ROOT}"

    extra_args=()
    if [[ -n "${EVAL_CHIRALITY}" ]]; then
      extra_args+=(--eval-chirality "${EVAL_CHIRALITY}")
    fi
    if [[ -n "${CHECKPOINT_PATH}" ]]; then
      extra_args+=(--checkpoint "${CHECKPOINT_PATH}")
    fi
    if [[ "${mode}" == "aaindex" || "${mode}" == "both" ]]; then
      extra_args+=(--aaindex-csv "${AAINDEX_CSV}")
    fi
    if [[ -n "${TOPO_ROOT}" ]]; then
      extra_args+=(--topo-root "${TOPO_ROOT}")
    fi
    if [[ -n "${TRAJ_ROOT}" ]]; then
      extra_args+=(--traj-root "${TRAJ_ROOT}")
    fi
    if [[ "${REQUIRE_HAS_XTC}" == "true" ]]; then
      extra_args+=(--require-has-xtc)
    fi
    if [[ "${REUSE_FEATURES}" == "true" ]]; then
      extra_args+=(--reuse-features)
    fi
    if [[ "${TUNE_THRESHOLD}" == "true" ]]; then
      extra_args+=(--tune-threshold)
    fi

    sbatch <<EOF
#!/bin/bash
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=hem_${CHIRALITY}_${mode}_s${seed}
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

echo "=== [seed=${seed}] Running hybrid_classifier.py (chirality=${CHIRALITY}, eval_chirality=${EVAL_CHIRALITY:-none}, mode=${mode}, task=${TASK_MODE}) ==="
"${PYTHON_BIN}" "${SCRIPT_PATH}" \
  --index "${INDEX_FILE}" \
  --chirality "${CHIRALITY}" \
  --feature-mode "${mode}" \
  --task-mode "${TASK_MODE}" \
  --reg-loss-weight "${REG_LOSS_WEIGHT}" \
  --cls-loss-weight "${CLS_LOSS_WEIGHT}" \
  --base-dir "${WORK_DIR}" \
  --prefix-template "${PREFIX_TEMPLATE}" \
  --label-threshold "${LABEL_THRESHOLD}" \
  --output-dir "${run_out_dir}" \
  --cache-dir "${CACHE_ROOT}" \
  --max-residues "${MAX_RESIDUES}" \
  --stride "${STRIDE}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --val-size "${VAL_SIZE}" \
  --patience "${PATIENCE}" \
  --seed "${seed}" \
  ${extra_args[@]+"${extra_args[@]}"}
EOF
  done
done
