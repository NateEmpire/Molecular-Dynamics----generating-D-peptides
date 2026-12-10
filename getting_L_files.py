#!/usr/bin/env python3
"""
Automated L-Enantiomer AmberTools Structure & Topology Builder (`gettings_L_files.py`).

Role in Pipeline (Section 3.2.1):
    Reads canonical L-amino acid sequences and Peptide IDs from either a CSV table
    (`Peptide_Amino_features.csv`) or a tab-delimited index file, wraps each
    sequence in neutral acetyl (ACE) N-terminal and N-methylamide (NME) C-terminal
    caps, and invokes AmberTools `tleap` to parameterize, solvate (OPC water box),
    and neutralize each peptide system using the AMBER ff19SB and GAFF2 force fields.

Outputs Generated per Peptide (`peptide_<peptide_id>_replicate_<rep>/`):
    - `system.prmtop`: Amber topology and force-field parameter file.
    - `system.inpcrd`: Initial solvated atomic coordinates and periodic box vectors.
    - `tleap_system.pdb`: Reference PDB structure used by OpenMM for coordinate loading.
"""

import argparse
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd

ONE_TO_THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}

#SET PATHS
DEFAULT_TLEAP_BIN = "./miniforge3/envs/amber_pipeline/bin/tleap"
DEFAULT_OUTPUT_PATH = "./results"
DEFAULT_CSV_PATH = "./Peptide_Amino_features.csv"


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    """Performs case-insensitive column lookup against a list of candidate header names."""
    col_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return None


def load_index_table(
    index_path: Path,
    allowed_ids: set[str] | None = None,
    require_xtc: bool = False,
) -> pd.DataFrame:
    """Loads and deduplicates a tab-delimited peptide index table."""
    df = pd.read_csv(index_path, sep="\t", comment="#", engine="python")
    df.columns = [c.strip() for c in df.columns]

    id_col = _find_column(list(df.columns), ["peptide_id", "id", "pid"])
    seq_col = _find_column(list(df.columns), ["sequence", "seq", "peptide sequence"])
    if not id_col or not seq_col:
        raise ValueError(f"Index file missing required id/sequence columns: {list(df.columns)}")

    out = pd.DataFrame({
        "peptide_id": df[id_col].astype(str).str.strip(),
        "sequence": df[seq_col].astype(str).str.strip(),
    })

    rep_col = _find_column(list(df.columns), ["replicate", "rep_id"])
    if rep_col:
        out["replicate"] = df[rep_col].astype(str).str.strip()

    xtc_col = _find_column(list(df.columns), ["has_xtc"])
    if xtc_col:
        out["has_xtc"] = df[xtc_col].astype(str).str.strip()

    out = out[
        (out["peptide_id"] != "")
        & (out["peptide_id"].str.lower() != "nan")
        & (out["sequence"] != "")
        & (out["sequence"].str.lower() != "nan")
    ].copy()

    if require_xtc and "has_xtc" in out.columns:
        out = out[out["has_xtc"].str.lower() == "true"].copy()

    if allowed_ids is not None:
        out = out[out["peptide_id"].isin(allowed_ids)].copy()

    out = out.drop_duplicates(subset=["peptide_id"], keep="first").copy()
    return out.reset_index(drop=True)


def load_csv_table(
    csv_path: Path,
    human_only: bool = False,
    dedup_by_sequence: bool = True,
    allowed_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Loads and deduplicates peptide records from a CSV database using Peptide ID."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    id_col = _find_column(list(df.columns), ["Peptide ID", "peptide_id", "id"])
    seq_col = _find_column(list(df.columns), ["Peptide Sequence", "sequence", "seq"])
    target_col = _find_column(list(df.columns), ["Target Cell", "Target", "target_cell"])
    hemo_col = _find_column(list(df.columns), ["Hemolysis Percentage", "Hemolysis", "hemolysis"])

    if not seq_col:
        raise ValueError(f"CSV file missing sequence column: {list(df.columns)}")

    work = df.dropna(subset=[seq_col]).copy()
    work["_seq"] = work[seq_col].astype(str).str.strip()
    work = work[(work["_seq"] != "") & (work["_seq"].str.lower() != "nan")].copy()

    if id_col:
        numeric_ids = pd.to_numeric(
            work[id_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True),
            errors="coerce",
        )
        work = work.dropna(subset=[id_col]).copy()
        work["_pid_num"] = numeric_ids.loc[work.index]
        work["_pid"] = np.where(
            work["_pid_num"].notna(),
            work["_pid_num"].fillna(0).astype("Int64").astype(str),
            work[id_col].astype(str).str.strip(),
        )
    else:
        work["_pid_num"] = np.arange(1, len(work) + 1)
        work["_pid"] = work["_pid_num"].astype(str)

    work["_hemo"] = pd.to_numeric(work[hemo_col], errors="coerce") if hemo_col else np.nan

    if human_only:
        if not target_col:
            raise ValueError(f"--human-only requested, but no target column found in {csv_path}")
        norm_target = (
            work[target_col]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        work = work[norm_target.str.contains(r"\bhuman\b", case=False, regex=True)].copy()

    if dedup_by_sequence:
        work = (
            work.sort_values(
                by=["_hemo", "_pid_num", "_pid"],
                ascending=[True, True, True],
                na_position="last",
            )
            .drop_duplicates(subset=["_seq"], keep="first")
            .copy()
        )

    work = (
        work.sort_values(
            by=["_hemo", "_pid_num", "_pid"],
            ascending=[True, True, True],
            na_position="last",
        )
        .drop_duplicates(subset=["_pid"], keep="first")
        .copy()
    )

    out = pd.DataFrame({
        "peptide_id": work["_pid"].astype(str).str.strip(),
        "sequence": work["_seq"].astype(str).str.strip(),
    })

    if allowed_ids is not None:
        out = out[out["peptide_id"].isin(allowed_ids)].copy()

    return out.reset_index(drop=True)


def load_peptide_table(
    source_path: Path,
    source_format: str = "auto",
    human_only: bool = False,
    dedup_by_sequence: bool = True,
    allowed_ids: set[str] | None = None,
    require_xtc: bool = False,
) -> pd.DataFrame:
    """Dispatches table loading to either `load_csv_table` or `load_index_table`."""
    fmt = source_format.lower()
    if fmt == "auto":
        fmt = "csv" if source_path.suffix.lower() == ".csv" else "index"

    if fmt == "csv":
        return load_csv_table(
            source_path,
            human_only=human_only,
            dedup_by_sequence=dedup_by_sequence,
            allowed_ids=allowed_ids,
        )
    if fmt in {"index", "tsv"}:
        return load_index_table(
            source_path,
            allowed_ids=allowed_ids,
            require_xtc=require_xtc,
        )
    raise ValueError(f"Unsupported source format: {source_format}")


def parse_sequence(seq_input: str) -> str:
    """Converts a 1-letter amino acid string into an ACE/NME-capped 3-letter tLeap sequence."""
    seq_input = str(seq_input).strip()

    if " " not in seq_input and all(c.upper() in ONE_TO_THREE for c in seq_input):
        residues = [ONE_TO_THREE[c.upper()] for c in seq_input]
        return "ACE " + " ".join(residues) + " NME"

    return seq_input


class AmberSystemGenerator:
    """
    Batch builder that generates solvated, neutralized AMBER ff19SB/OPC simulation
    inputs for natural L-enantiomer peptides via AmberTools `tleap`, keyed by Peptide ID.
    """

    def __init__(
        self,
        source_file: str | Path,
        replicate_id: int = 1,
        box_buffer: float = 10.0,
        base_dir: str | Path = DEFAULT_OUTPUT_PATH,
        tleap_bin: str = DEFAULT_TLEAP_BIN,
        source_format: str = "auto",
        allowed_ids: set[str] | None = None,
        require_xtc: bool = False,
        human_only: bool = False,
        dedup_by_sequence: bool = True,
    ):
        self.source_file = Path(source_file)
        self.replicate_id = replicate_id
        self.box_buffer = box_buffer
        self.base_dir = Path(base_dir)
        self.tleap_bin = tleap_bin
        self.source_format = source_format
        self.allowed_ids = allowed_ids
        self.require_xtc = require_xtc
        self.human_only = human_only
        self.dedup_by_sequence = dedup_by_sequence

    def generate_all(self) -> None:
        """
        Loads peptides with their `peptide_id`, writes temporary `tleap` input scripts,
        builds `.prmtop`, `.inpcrd`, and `.pdb` artifacts under `peptide_<peptide_id>_replicate_<rep>`,
        and cleans up temporary scripts upon completion.
        """
        df = load_peptide_table(
            self.source_file,
            source_format=self.source_format,
            human_only=self.human_only,
            dedup_by_sequence=self.dedup_by_sequence,
            allowed_ids=self.allowed_ids,
            require_xtc=self.require_xtc,
        )
        total = len(df)

        if total == 0:
            print("No sequences found.")
            return

        self.base_dir.mkdir(parents=True, exist_ok=True)
        print(f"Loaded {total} entries from {self.source_file}")
        print(f"Generating input files for {total} peptides, Replicate {self.replicate_id}...\n")

        for i, row in df.iterrows():
            pep_id = str(row["peptide_id"]).strip()
            raw_seq = str(row["sequence"]).strip()
            tleap_script_path = None
            try:
                capped_seq = parse_sequence(raw_seq)
                output_dir = self.base_dir / f"peptide_{pep_id}_replicate_{self.replicate_id}"
                output_dir.mkdir(parents=True, exist_ok=True)
                tleap_script_path = self.base_dir / f"tleap_L_temp_{pep_id}_{self.replicate_id}.in"

                print(f"[{i + 1}/{total}] Building files for peptide_id={pep_id}: {capped_seq}")

                script_content = f"""
source leaprc.protein.ff19SB
source leaprc.gaff2
source leaprc.water.opc

mol = sequence {{ {capped_seq} }}
solvateBox mol OPCBOX {self.box_buffer} 0.75
addIons mol Na+ 0
addIons mol Cl- 0
saveAmberParm mol "{output_dir / 'system.prmtop'}" "{output_dir / 'system.inpcrd'}"
savePDB mol "{output_dir / 'tleap_system.pdb'}"
quit
"""
                tleap_script_path.write_text(script_content.strip() + "\n", encoding="utf-8")
                result = subprocess.run(
                    [self.tleap_bin, "-f", str(tleap_script_path)],
                    capture_output=True,
                    text=True,
                )

                if result.returncode != 0:
                    raise RuntimeError(f"tleap failed:\n{result.stdout}\n{result.stderr}")

                print(f"Success! Created system.prmtop, system.inpcrd, and tleap_system.pdb in {output_dir}\n")

            except Exception as exc:
                print(f"[ERROR] Failed to build peptide_id={pep_id} ({raw_seq}): {exc}\n")

            finally:
                if tleap_script_path is not None and tleap_script_path.exists():
                    try:
                        tleap_script_path.unlink()
                    except OSError:
                        pass

        print("File generation complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Amber ff19SB/OPC topology and coordinate files for L-enantiomer peptides."
    )
    source_group = parser.add_mutually_exclusive_group(required=False)
    source_group.add_argument(
        "--index",
        type=str,
        default=None,
        help="Path to index table file (e.g., simulated_peptide_index.txt)",
    )
    source_group.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to peptide CSV file (defaults to CSV when --index is omitted)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="auto",
        choices=["auto", "csv", "index", "tsv"],
        help="Input table format (default: auto-detect from extension)",
    )
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_PATH, help="Path to output folder")
    parser.add_argument("--tleap_bin", type=str, default=DEFAULT_TLEAP_BIN, help="Path to tleap executable")
    parser.add_argument("--replicate_id", type=int, default=1, help="Replicate ID number for target directories")
    parser.add_argument("--box_buffer", type=float, default=10.0, help="Water box buffer distance in Angstroms")
    parser.add_argument("--ids", nargs="*", default=None, help="Optional subset of peptide_ids to process")
    parser.add_argument("--require-xtc", action="store_true", help="Only process index rows where has_xtc is True")
    parser.add_argument("--human-only", action="store_true", help="Keep only rows where Target Cell matches 'human'")
    parser.add_argument(
        "--keep-all-duplicates",
        action="store_true",
        help="Keep all duplicate sequences instead of deduplicating to the lowest hemolysis percentage",
    )
    args = parser.parse_args()

    index_arg = args.index.strip() if args.index else ""
    csv_arg = args.csv.strip() if args.csv else ""

    if index_arg:
        source_file = Path(index_arg)
    elif csv_arg:
        source_file = Path(csv_arg)
    else:
        source_file = Path(DEFAULT_CSV_PATH)

    allowed = {str(x).strip() for x in args.ids} if args.ids else None
    dedup_seqs = not args.keep_all_duplicates

    generator = AmberSystemGenerator(
        source_file=source_file,
        replicate_id=args.replicate_id,
        box_buffer=args.box_buffer,
        base_dir=Path(args.output_dir),
        tleap_bin=args.tleap_bin,
        source_format=args.format,
        allowed_ids=allowed,
        require_xtc=args.require_xtc,
        human_only=args.human_only,
        dedup_by_sequence=dedup_seqs,
    )
    generator.generate_all()