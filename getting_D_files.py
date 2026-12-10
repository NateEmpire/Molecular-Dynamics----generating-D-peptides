#!/usr/bin/env python3
"""
Automated D-Enantiomer Chiral Inversion & AmberTools System Builder (`getting_D_files3.py`).

Role in Pipeline (Section 3.2.1 & 3.5.2):
    Constructs simulation-ready Amber topology and coordinate files for mirror-image
    D-enantiomer peptides from either raw database CSVs (`Peptide_Amino_features.csv`)
    or tab-delimited candidate indices (`simulated_peptide_index.txt`,
    `novel_D_candidates_index.txt`).

Stereochemical Mechanism:
    Builds each chain with neutral `ACE` and `NME` terminal caps in `tleap` and issues
    explicit `flip mol.<res_idx>.CA` commands across every chiral residue (skipping
    terminal caps and achiral glycine `GLY`), inverting tetrahedral alpha-carbon
    stereocenters into exact D-enantiomers prior to OPC water solvation and ion neutralization.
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
DEFAULT_OUTPUT_PATH = "./results_D"
DEFAULT_CSV_PATH = "./Peptide_Amino_features.csv"

REPLICATE_ID_DEFAULT = 50
REQUIRED_OUTPUT_FILES = ("system.prmtop", "system.inpcrd", "tleap_system.pdb")
SIM_MARKER_FILES = ("system.prmtop", "system.inpcrd", "tleap_system.pdb")


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    """
    Performs case-insensitive column lookup against a list of candidate header names.

    Args:
        columns (list[str]): Available Dataframe column names.
        candidates (list[str]): Ordered list of candidate column names to match.

    Returns:
        str | None: Exact matching column name from `columns`, or `None` if not found.
    """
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
    """
    Loads a tab-delimited peptide index table (`simulated_peptide_index.txt`
    or `novel_D_candidates_index.txt`).

    Args:
        index_path (Path): Path to TSV index file containing `peptide_id` and `sequence`.
        allowed_ids (set[str] | None): Optional subset of `peptide_id` strings to retain.
        require_xtc (bool): If True, retains only entries where `has_xtc == 'true'`.

    Returns:
        pd.DataFrame: Cleaned DataFrame with unique `peptide_id`, `sequence`, and optional
            `replicate`, `has_xtc` columns.
    """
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
    """
    Loads peptide records from a DBAASP/AAindex CSV database. --> Peptide_Amino_features.csv on GitHub 

    Sorts repeated assays in ascending order of numeric hemolysis percentage
    so that the lowest-hemolysis entry is preserved per unique sequence and Peptide ID.

    Args:
        csv_path (Path): Path to peptide CSV file.
        human_only (bool): If True, filters rows whose target cell matches "human".
        dedup_by_sequence (bool): If True, deduplicates identical amino acid sequences.
        allowed_ids (set[str] | None): Optional set of `peptide_id` strings to retain.

    Returns:
        pd.DataFrame: Cleaned DataFrame containing `peptide_id` and `sequence`.
    """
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
    """
    Sends table loading to either `load_csv_table` or `load_index_table` based on
    explicit format selection or file extension.

    Args:
        source_path (Path): Input CSV or TSV index file path.
        source_format (str): One of "auto", "csv", "index", or "tsv".
        human_only (bool): Passed to `load_csv_table` to filter human target cells.
        dedup_by_sequence (bool): Passed to `load_csv_table` to deduplicate sequences.
        allowed_ids (set[str] | None): Optional set of `peptide_id` strings to retain.
        require_xtc (bool): Passed to `load_index_table` to filter `has_xtc == True`.

    Returns:
        pd.DataFrame: Standardized table with `peptide_id` and `sequence` columns.
    """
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


def parse_d_sequence(seq_input: str) -> tuple[str, list[int]]:
    """
    Formats a peptide sequence with `ACE`/`NME` caps and identifies 1-based residue
    indices requiring alpha-carbon chiral inversion (`flip mol.<idx>.CA`).

    Index 1 (`ACE`), the final residue (`NME`), and achiral glycine (`GLY`) are excluded
    from the returned chiral index list.

    Args:
        seq_input (str): Compact 1-letter sequence (e.g., `'KLALKLALKAWKAALKLA'`) or
            space-delimited 3-letter Amber sequence.

    Returns:
        tuple[str, list[int]]:
            - formatted_seq: Space-delimited 3-letter Amber sequence with terminal caps.
            - chiral_indices: 1-based residue indices of chiral amino acids to invert.
    """
    cleaned = str(seq_input).strip()
    if " " not in cleaned and all(c.upper() in ONE_TO_THREE for c in cleaned):
        aa_list = [c.upper() for c in cleaned]
        residues = [ONE_TO_THREE[c] for c in aa_list]
        formatted_seq = "ACE " + " ".join(residues) + " NME"
        chiral_indices = [idx + 2 for idx, aa in enumerate(aa_list) if aa != "G"]
        return formatted_seq, chiral_indices

    parts = cleaned.split()
    chiral_indices = [
        idx + 1 for idx, res in enumerate(parts)
        if res.upper() not in {"ACE", "NME", "GLY", "DGLY"}
    ]
    return cleaned, chiral_indices


def has_existing_results(out_dir: Path) -> bool:
    """
    Verifies whether a target directory already contains non-empty `system.prmtop`,
    `system.inpcrd`, and `tleap_system.pdb` files.

    Args:
        out_dir (Path): Directory path to inspect.

    Returns:
        bool: True if all required Amber artifacts exist and have non-zero size.
    """
    if not out_dir.is_dir():
        return False
    return all(
        (out_dir / fname).is_file() and (out_dir / fname).stat().st_size > 0
        for fname in REQUIRED_OUTPUT_FILES
    )


def has_existing_sim_files(sim_root: Path | None, pep_id: str, rep_id: int) -> bool:
    """
    Checks whether a corresponding simulation directory already exists under `sim_root`.

    Args:
        sim_root (Path | None): Optional simulation root directory to inspect.
        pep_id (str): Peptide identifier string.
        rep_id (int): Replicate integer identifier.

    Returns:
        bool: True if any non-empty marker file exists in `peptide_<pep_id>_replicate_<rep_id>`.
    """
    if sim_root is None or not sim_root.is_dir():
        return False
    sim_dir = sim_root / f"peptide_{pep_id}_replicate_{rep_id}"
    if not sim_dir.is_dir():
        return False
    return any(
        (sim_dir / fname).is_file() and (sim_dir / fname).stat().st_size > 0
        for fname in SIM_MARKER_FILES
    )


class AmberDSystemGenerator:
    """
    Automates AmberTools `tleap` parameterization, `CA` chiral inversion, OPC solvation,
    and counter-ion neutralization for batches of D-enantiomer peptides.
    """

    def __init__(
        self,
        source_file: Path,
        output_root: Path,
        source_format: str = "auto",
        tleap_bin: str = DEFAULT_TLEAP_BIN,
        replicate_override: int | None = None,
        box_buffer: float = 10.0,
        allowed_ids: set[str] | None = None,
        require_xtc: bool = False,
        human_only: bool = False,
        dedup_by_sequence: bool = True,
        overwrite: bool = False,
        sim_dir: Path | None = None,
        skip_existing_sim: bool = False,
    ):
        """
        Initializes the D-enantiomer Amber system generator.

        Args:
            source_file (Path): Input CSV or TSV peptide index file.
            output_root (Path): Root directory where `peptide_<id>_replicate_<rep>` folders are built.
            source_format (str): Input table format ("auto", "csv", "index", or "tsv").
            tleap_bin (str): Path to AmberTools `tleap` binary.
            replicate_override (int | None): Optional replicate ID overriding table values.
            box_buffer (float): Periodic OPC water box buffer distance in Angstroms.
            allowed_ids (set[str] | None): Optional whitelist of `peptide_id` values.
            require_xtc (bool): Only process index entries where `has_xtc == True`.
            human_only (bool): Only process CSV entries targeting human cells. <=================
            dedup_by_sequence (bool): Deduplicate repeated sequences to lowest hemolysis %.
            overwrite (bool): Rebuild directories even if output files already exist.
            sim_dir (Path | None): Optional simulation directory checked when `skip_existing_sim` is True.
            skip_existing_sim (bool): Skip peptides already present in `sim_dir`.
        """
        self.source_file = Path(source_file)
        self.output_root = Path(output_root)
        self.source_format = source_format
        self.tleap_bin = tleap_bin
        self.replicate_override = replicate_override
        self.box_buffer = box_buffer
        self.allowed_ids = allowed_ids
        self.require_xtc = require_xtc
        self.human_only = human_only
        self.dedup_by_sequence = dedup_by_sequence
        self.overwrite = overwrite
        self.sim_dir = Path(sim_dir) if sim_dir is not None else None
        self.skip_existing_sim = skip_existing_sim

    def generate_all(self) -> None:
        """
        Loads the target peptide table and builds D-enantiomer `system.prmtop`,
        `system.inpcrd`, and `tleap_system.pdb` files for every unbuilt entry.

        Returns:
            None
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
        self.output_root.mkdir(parents=True, exist_ok=True)
        print(f"Loaded {total} entries from {self.source_file}")

        built = 0
        skipped = 0
        failed = 0

        for i, row in df.iterrows():
            pep_id = str(row["peptide_id"]).strip()
            raw_seq = str(row["sequence"]).strip()

            if self.replicate_override is not None:
                rep_id = self.replicate_override
            elif "replicate" in row and str(row["replicate"]).lower() not in {"", "nan"}:
                rep_id = int(float(row["replicate"]))
            else:
                rep_id = REPLICATE_ID_DEFAULT

            out_dir = self.output_root / f"peptide_{pep_id}_replicate_{rep_id}"

            if not self.overwrite and has_existing_results(out_dir):
                skipped += 1
                print(f"[{i + 1}/{total}] Skipped {pep_id} (already complete in {out_dir})")
                continue

            if (
                self.skip_existing_sim
                and not self.overwrite
                and has_existing_sim_files(self.sim_dir, pep_id, rep_id)
            ):
                skipped += 1
                print(f"[{i + 1}/{total}] Skipped {pep_id} (existing simulation files in {self.sim_dir})")
                continue

            tleap_script_path = self.output_root / f"tleap_D_temp_{pep_id}_{rep_id}.in"
            try:
                seq_str, chiral_indices = parse_d_sequence(raw_seq)
                out_dir.mkdir(parents=True, exist_ok=True)

                flip_cmds = "\n".join(f"flip mol.{res_idx}.CA" for res_idx in chiral_indices)

                script_content = f"""
source leaprc.protein.ff19SB
source leaprc.gaff2
source leaprc.water.opc

mol = sequence {{ {seq_str} }}
{flip_cmds}
solvateBox mol OPCBOX {self.box_buffer} 0.75
addIons mol Na+ 0
addIons mol Cl- 0
saveAmberParm mol "{out_dir / 'system.prmtop'}" "{out_dir / 'system.inpcrd'}"
savePDB mol "{out_dir / 'tleap_system.pdb'}"
quit
"""
                tleap_script_path.write_text(script_content.strip() + "\n")
                result = subprocess.run(
                    [self.tleap_bin, "-f", str(tleap_script_path)],
                    capture_output=True,
                    text=True,
                )

                if result.returncode != 0:
                    raise RuntimeError(f"tleap failed:\n{result.stdout}\n{result.stderr}")
                built += 1
                print(f"[{i + 1}/{total}] Built D-peptide files for {pep_id} in {out_dir}")
            except Exception as exc:
                failed += 1
                print(f"[ERROR] Failed on peptide_id={pep_id} ({raw_seq}): {exc}")
            finally:
                if tleap_script_path.exists():
                    tleap_script_path.unlink()

        print(f"Summary: {built} built, {skipped} skipped, and {failed} failed")


AmberDSystemFromIndex = AmberDSystemGenerator


def build_parser() -> argparse.ArgumentParser:
    """
    Constructs the command-line argument parser for D-enantiomer structure generation.

    Returns:
        argparse.ArgumentParser: Configured CLI parser.
    """
    parser = argparse.ArgumentParser(
        description="Generate Amber D-peptide files from an index file or CSV"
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
    parser.add_argument("--replicate_id", type=int, default=None, help="Optional override for replicate ID")
    parser.add_argument("--box_buffer", type=float, default=10.0, help="Water box buffer distance in Angstroms")
    parser.add_argument("--ids", nargs="*", default=None, help="Optional subset of peptide_ids to process")
    parser.add_argument("--require-xtc", action="store_true", help="Only process index rows where has_xtc is True")
    parser.add_argument("--human-only", action="store_true", help="Keep only rows where Target Cell matches 'human'")
    parser.add_argument(
        "--keep-all-duplicates",
        action="store_true",
        help="Keep all duplicate sequences instead of deduplicating to the lowest hemolysis percentage",
    )
    parser.add_argument("--overwrite", action="store_true", help="Rebuild even if output files already exist")
    parser.add_argument(
        "--sim_dir",
        type=str,
        default=None,
        help="Optional existing simulation root directory to inspect for peptide_<id>_replicate_<rep>",
    )
    parser.add_argument(
        "--skip-existing-sim",
        action="store_true",
        help="Skip peptides that already have simulation files under --sim_dir",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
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

    AmberDSystemGenerator(
        source_file=source_file,
        output_root=Path(args.output_dir),
        source_format=args.format,
        tleap_bin=args.tleap_bin,
        replicate_override=args.replicate_id,
        box_buffer=args.box_buffer,
        allowed_ids=allowed,
        require_xtc=args.require_xtc,
        human_only=args.human_only,
        dedup_by_sequence=dedup_seqs,
        overwrite=args.overwrite,
        sim_dir=args.sim_dir,
        skip_existing_sim=args.skip_existing_sim,
    ).generate_all()
