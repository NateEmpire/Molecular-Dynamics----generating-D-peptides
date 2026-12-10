#!/bin/bash
# ==============================================================================
# Narval HPC Slurm Job Array Submission Script (`submit_narval_peptides.sh`)
#
# Role in Pipeline (Section 3.2.3 & 3.5.2):
#   Queries `Peptide_Amino_features.csv` via an embedded Python filter to select
#   peptides matching target-cell (`HUMAN_ONLY`) and hemolysis criteria, cross-checks
#   that `tleap` input directories exist under `INPUT_DIR`, excludes peptides that
#   already have completed `.xtc` trajectories in `OUTPUT_DIR`, and dispatches
#   a throttled NVIDIA A100 GPU Slurm job array executing `nathan_simon.py`.
# ==============================================================================

set -euo pipefail

# Narval allocation and Slurm GPU array resources
SLURM_ACCOUNT="#ACCOUNT NAME"
SLURM_JOB_NAME="simulation.py"
SLURM_GPUS="a100:1"
SLURM_CPUS=4
SLURM_MEM="16G"
SLURM_TIME="8:00:00"
SLURM_MAX_CONCURRENT=16

# Filesystem & Python environment paths SET FOR NARVAL
WORK_DIR=""
INPUT_DIR="./inputs"
OUTPUT_DIR="./sim_results"
LOG_DIR="./logs"
CSV_FILE="./Peptide_Amino_features.csv"

VENV_DIR="./venvs/peptide"
PYTHON_BIN="$VENV_DIR/bin/python"

# Optional reference CSV mapping if Peptide IDs were re-indexed
REF_CSV_FILE=""

REPLICATE_ID=50
PEPTIDE_PREFIX="peptide"

# Target cell filter ("1"/"true" -> human target cells only; "0"/"false" -> all targets)
HUMAN_ONLY="1"

# Hemolysis filtering parameters ("le" <=, "ge" >=, "eq" ==)
HEMOLYSIS_OP="ge"
HEMOLYSIS_THRESHOLD="0"
MAX_COUNT="112"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
cd "$WORK_DIR"

# Resolve comma-separated list of pending Peptide IDs for Slurm --array
INDEX_LIST=$(
	"$PYTHON_BIN" - \
		"$CSV_FILE" \
		"$REF_CSV_FILE" \
		"$INPUT_DIR" \
		"$REPLICATE_ID" \
		"$HUMAN_ONLY" \
		"$HEMOLYSIS_OP" \
		"$HEMOLYSIS_THRESHOLD" \
		"$MAX_COUNT" \
		"$OUTPUT_DIR" \
		"$PEPTIDE_PREFIX" << 'EOF'

import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

(csv_path, ref_csv_path, input_root, rep_id, human_only_str, op, threshold_str, max_count_str, output_root, prefix) = sys.argv[1:11]

human_only = human_only_str.strip().lower() in {"1", "true", "yes", "y"}
threshold = float(threshold_str)
max_count = int(max_count_str)

df = pd.read_csv(csv_path, low_memory=False)
df.columns = df.columns.str.strip()

id_col = "Peptide ID" if "Peptide ID" in df.columns else None
seq_col = "Peptide Sequence" if "Peptide Sequence" in df.columns else "Peptide Sequence"
target_col = "Target Cell" if "Target Cell" in df.columns else "Target"
hemo_col = "Hemolysis Percentage" if "Hemolysis Percentage" in df.columns else "Hemolysis"

valid_seqs = df.dropna(subset=[seq_col]).copy()
valid_seqs["_seq"] = valid_seqs[seq_col].astype(str).str.strip()
valid_seqs = valid_seqs[valid_seqs["_seq"] != ""]
valid_seqs["_hemo"] = pd.to_numeric(valid_seqs[hemo_col], errors="coerce")

if id_col is not None:
	valid_seqs["_pid"] = pd.to_numeric(
		valid_seqs[id_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True),
		errors="coerce",
	)
	valid_seqs = valid_seqs.dropna(subset=["_pid"]).copy()
	valid_seqs["_pid"] = valid_seqs["_pid"].astype(int)
else:
	valid_seqs["_pid"] = np.arange(1, len(valid_seqs) + 1)

work_df = valid_seqs.copy()

if human_only:
	if target_col not in work_df.columns:
		raise KeyError(f"Column '{target_col}' not found in {csv_path}")
	normalized_target = (
		work_df[target_col].fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
	)
	work_df = work_df[normalized_target.str.contains(r"\bhuman\b", case=False, regex=True)].copy()

# Deduplicate repeated sequences by retaining the lowest hemolysis percentage
work_df = (
	work_df.sort_values(by=["_hemo", "_pid"], ascending=[True, True], na_position="last")
	.drop_duplicates(subset=["_seq"], keep="first")
	.copy()
)

if op == "le":
	matched = work_df[work_df["_hemo"] <= threshold]
elif op == "ge":
	matched = work_df[work_df["_hemo"] >= threshold]
elif op == "eq":
	matched = work_df[np.isclose(work_df["_hemo"], threshold, atol=1e-6)]
else:
	raise ValueError(f"Unsupported hemolysis operation (HEMOLYSIS_OP): {op}")

if ref_csv_path.strip():
	ref_df = pd.read_csv(ref_csv_path)
	ref_df.columns = ref_df.columns.str.strip()
	ref_seq_col = "Peptide Sequence" if "Peptide Sequence" in ref_df.columns else "Peptide Sequence"
	ref_map = {}
	for idx, s in enumerate(ref_df[ref_seq_col].dropna().astype(str).str.strip(), start=1):
		if s:
			ref_map.setdefault(s, idx)
	ids = [ref_map[s] for s in matched["_seq"].tolist() if s in ref_map]
else:
	ids = matched["_pid"].tolist()

pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)_replicate_{re.escape(str(rep_id))}$")

# Keep only IDs that have prepared Amber input folders
input_path = Path(input_root)
if input_path.exists():
	existing_in_ids = {
		int(m.group(1))
		for p in input_path.iterdir()
		if p.is_dir() and (m := pattern.match(p.name))
	}
	if existing_in_ids:
		ids = [pid for pid in ids if pid in existing_in_ids]

# Skip IDs whose .xtc trajectories already exist in OUTPUT_DIR
out_path = Path(output_root)
if out_path.exists():
	already_done = set()
	for p in out_path.iterdir():
		if p.is_dir() and (m := pattern.match(p.name)):
			pid_found = int(m.group(1))
			if any(p.glob("*.xtc")):
				already_done.add(pid_found)
	if already_done:
		ids = [pid for pid in ids if pid not in already_done]

unique_ids = list(dict.fromkeys(ids))[:max_count]
print(",".join(str(pid) for pid in unique_ids))
EOF
)

if [ -z "$INDEX_LIST" ]; then
	echo "No matching peptide indices found for (human only = ${HUMAN_ONLY}, ${HEMOLYSIS_OP} ${HEMOLYSIS_THRESHOLD}) -> Aborting."
	exit 0
fi

echo "Submitting Peptide IDs (HUMAN_ONLY=${HUMAN_ONLY}, ${HEMOLYSIS_OP} ${HEMOLYSIS_THRESHOLD}, max ${MAX_COUNT}, replicate ${REPLICATE_ID}): ${INDEX_LIST}"

sbatch \
	--account="$SLURM_ACCOUNT" \
	--job-name="$SLURM_JOB_NAME" \
	--gpus-per-node="$SLURM_GPUS" \
	--cpus-per-task="$SLURM_CPUS" \
	--mem="$SLURM_MEM" \
	--time="$SLURM_TIME" \
	--array="${INDEX_LIST}%${SLURM_MAX_CONCURRENT}" \
	--output="${LOG_DIR}/pep_%A_%a.out" \
	--error="${LOG_DIR}/pep_%A_%a.err" \
	--export="ALL,WORK_DIR=$WORK_DIR,INPUT_DIR=$INPUT_DIR,OUTPUT_DIR=$OUTPUT_DIR,REPLICATE_ID=$REPLICATE_ID,PEPTIDE_PREFIX=$PEPTIDE_PREFIX,PYTHON_BIN=$PYTHON_BIN" \
	--wrap='
set -euo pipefail
cd "$WORK_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
"$PYTHON_BIN" nathan_simon.py \
	--input_dir "$INPUT_DIR" \
	--output_dir "$OUTPUT_DIR" \
	--replicate_id "$REPLICATE_ID" \
	--peptide_prefix "$PEPTIDE_PREFIX" \
	--index "$SLURM_ARRAY_TASK_ID"
'
