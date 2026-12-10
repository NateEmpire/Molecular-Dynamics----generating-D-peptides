#!/usr/bin/env python3
"""
Unified L- and D-Enantiomer Simulation Index Builder (`Peptide_index.py`).

Role in Pipeline (Section 3.1):
    Scans completed OpenMM simulation directories for both L-enantiomers (`sim_results/`)
    and D-enantiomers (`d_sim_results/`), joins folder IDs against `Peptide_Amino_features.csv`
    to retrieve primary sequences and experimental hemolysis percentages, deduplicates
    identical `(sequence, chirality)` pairs, and writes `simulated_peptide_index.txt`.
"""
#DEFAULT PATHS IN PARSER


import argparse
from pathlib import Path
import re
import pandas as pd

FOLDER_RE = re.compile(r"^(?P<prefix>d_peptide|peptide)_(?P<pid>\d+)(?:_hemo[^_]+_row\d+)?_replicate_(?P<rep>\d+)$")


def find_col(
    df: pd.DataFrame,
    candidates: list[str],
    explicit_col: str | None,
    label: str,
) -> str:
    """
    Resolves a required DataFrame column by explicit name or case-insensitive substring match.

    Args:
        df (pd.DataFrame): Input metadata DataFrame.
        candidates (list[str]): Substring candidates to match against lowercased column headers.
        explicit_col (str | None): Optional user-supplied exact column name.
        label (str): Human-readable field name used in error messages.

    Returns:
        str: Exact matching column name in `df`.
    """
    if explicit_col:
        if explicit_col not in df.columns:
            raise KeyError(f"Column '{explicit_col}' not found. Available: {list(df.columns)}")
        return explicit_col
    for col in df.columns:
        low = col.strip().lower()
        if any(cand in low for cand in candidates):
            return col
    raise KeyError(f"Could not find {label} column. Available: {list(df.columns)}")


def format_pct(val: float) -> str:
    """
    Formats a numeric hemolysis value as a compact percentage string (e.g., "12.5%" or "NA").

    Args:
        val (float): Numeric hemolysis percentage.

    Returns:
        str: Formatted percentage string or "NA" if NaN.
    """
    if pd.isna(val):
        return "NA"
    return f"{val:g}%"


def collect_entries(
    results_dir: Path,
    chirality: str,
    meta_map: dict[str, tuple[str, float]],
    only_xtc: bool,
    seen_pairs: set[tuple[str, str]],
) -> tuple[list[str], int, int, int]:
    """
    Scans a chirality-specific simulation output directory and builds deduplicated TSV index rows.

    Args:
        results_dir (Path): Directory containing `peptide_<id>_replicate_<rep>` folders.
        chirality (str): Stereochemical label assigned to entries ("L" or "D").
        meta_map (dict[str, tuple[str, float]]): Mapping of `peptide_id` -> `(sequence, hemolysis_pct)`.
        only_xtc (bool): If True, skips folders lacking an `.xtc` trajectory file.
        seen_pairs (set[tuple[str, str]]): Mutable set of `(sequence, chirality)` tuples used to
            prevent duplicate entries across folders.

    Returns:
        tuple[list[str], int, int, int]:
            - rows: Tab-separated index lines.
            - matched: Count of folders matched to `meta_map`.
            - missing: Count of folders whose `peptide_id` was absent from `meta_map`.
            - skipped_dupes: Count of duplicate `(sequence, chirality)` folders skipped.
    """
    rows: list[str] = []
    matched = 0
    missing = 0
    skipped_dupes = 0

    if not results_dir.exists():
        raise FileNotFoundError(f"Sim results directory not found: {results_dir}")

    for sub in sorted(results_dir.iterdir()):
        if not sub.is_dir():
            continue
        m = FOLDER_RE.match(sub.name)
        if not m:
            continue

        pid = m.group("pid")
        rep = m.group("rep")

        has_xtc = any(sub.glob("*.xtc"))
        if only_xtc and not has_xtc:
            continue

        if pid in meta_map:
            seq, hemo_val = meta_map[pid]
            hemo_str = format_pct(hemo_val)
            dedup_key = (seq, chirality)
            if dedup_key in seen_pairs:
                skipped_dupes += 1
                continue
            seen_pairs.add(dedup_key)
            matched += 1
        else:
            seq = "UNKNOWN_ID"
            hemo_str = "UNKNOWN"
            dedup_key = (f"UNKNOWN_ID:{pid}", chirality)
            if dedup_key in seen_pairs:
                skipped_dupes += 1
                continue
            seen_pairs.add(dedup_key)
            missing += 1

        rows.append(f"{sub.name}\t{pid}\t{rep}\t{chirality}\t{seq}\t{hemo_str}\t{has_xtc}")

    return rows, matched, missing, skipped_dupes


def main() -> None:
    """
    Entry point that merges L- and D-enantiomer simulation folders with CSV metadata
    into a unified tab-delimited index file (`simulated_peptide_index.txt`).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(
        description="Build a .txt index of simulated peptides, sequences, chirality, and hemolysis %."
    )
    parser.add_argument("--l-results-dir", default="./sim_results", help="Directory containing L-enantiomer folders")
    parser.add_argument("--d-results-dir", default="./d_sim_results", help="Directory containing D-enantiomer folders")
    parser.add_argument("--csv", default="./Peptide_Amino_features.csv", help="Path to Peptide_Amino_features.csv")
    parser.add_argument("--seq-col", default=None, help="Optional explicit sequence column name")
    parser.add_argument("--hemo-col", default=None, help="Optional explicit hemolysis column name")
    parser.add_argument("--only-xtc", action="store_true", help="Only include folders that have an .xtc trajectory")
    parser.add_argument("--out", default="simulated_peptide_index.txt", help="Output .txt path")
    args = parser.parse_args()

    df = pd.read_csv(args.csv, low_memory=False)
    df.columns = df.columns.str.strip()

    id_col = find_col(df, ["peptide id", "peptide_id"], None, "Peptide ID")
    seq_col = find_col(df, ["peptide sequence", "peptide se", "sequence", "seq"], args.seq_col, "sequence")
    hemo_col = find_col(df, ["hemolysis percentage"], args.hemo_col, "Hemolysis")

    df = df.copy()
    df["_id_str"] = (
        df[id_col]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    df["_seq_str"] = df[seq_col].astype(str).str.strip()

    hemo_clean = df[hemo_col].astype(str).str.strip().str.rstrip("%")
    df["_hemo_num"] = pd.to_numeric(hemo_clean, errors="coerce")

    meta_map: dict[str, tuple[str, float]] = {}
    for _, row in df.iterrows():
        pid = row["_id_str"]
        if pid not in meta_map:
            meta_map[pid] = (row["_seq_str"], row["_hemo_num"])

    seen_pairs: set[tuple[str, str]] = set()
    header = "folder_name\tpeptide_id\treplicate\tchirality\tsequence\themolysis_pct\thas_xtc"
    lines = [header]

    l_rows, l_matched, l_missing, l_skipped = collect_entries(
        Path(args.l_results_dir), "L", meta_map, args.only_xtc, seen_pairs
    )
    d_rows, d_matched, d_missing, d_skipped = collect_entries(
        Path(args.d_results_dir), "D", meta_map, args.only_xtc, seen_pairs
    )

    lines.extend(l_rows)
    lines.extend(d_rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")

    total_written = len(l_rows) + len(d_rows)
    total_matched = l_matched + d_matched
    total_missing = l_missing + d_missing
    total_skipped = l_skipped + d_skipped

    print(f"Wrote {total_written} entries to {out_path} ({total_matched} matched, {total_missing} missing ID in CSV).")
    print(f"{total_skipped} duplicate sequence+chirality (skipped)")
    print(f"L: {len(l_rows)} written and {l_skipped} skipped | D: {len(d_rows)} written and {d_skipped} skipped")


if __name__ == "__main__":
    main()
