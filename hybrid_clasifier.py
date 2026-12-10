#!/usr/bin/env python3
"""
Stereochemistry-Aware MDAnalysis Feature Extractor & Dual-Branch Hybrid Neural Network
(`hybrid_classifier.py`).

Role in Pipeline (Sections 3.3 & 3.4):
    1. Extracts 16 global scalar MD & topology observables (backbone RMSD statistics,
       mass-weighted radius of gyration Rg, intra-protein hydrogen bonds, net partial
       charge, and D-chirality ratios) alongside a 24-channel x 50-residue sequence,
       stereochemistry, partial charge, mass, and CA-RMSF tensor via MDAnalysis.
    2. Optionally merges ~500+ AAindex1/2/3 physicochemical descriptors from CSV.
    3. Trains and evaluates `HemolyticHybridNet`—a dual-branch PyTorch architecture
       fusing a tabular MLP branch with a 1D convolutional sequence-dynamics branch—
       across `md`, `aaindex`, and `both` feature modalities and `multitask`,
       `regression`, and `classification` learning objectives using sequence-grouped
       splits (`GroupShuffleSplit`) to prevent data leakage.
    4. Provides cross-chirality inference (`evaluate_or_predict_dataset`) and raw
       sequence scoring (`score_generated_sequences`) for `vae_guided.py`.
"""

import argparse
from pathlib import Path
import re
import warnings

import MDAnalysis as mda
from MDAnalysis.analysis import rms
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import (
        HydrogenBondAnalysis as HBA,
    )

    HBA_AVAILABLE = True
except ImportError:
    HBA_AVAILABLE = False

# Paths and defaults (SET PATHS)
BASE_DIR_PATH = ""
DEFAULT_STRIDE = 5
DEFAULT_THRESHOLD = 10.0
DONOR_A_CUTOFF = 3.5
DONOR_H_A_ANGLE_CUTOFF = 130.0
TEST_SAMPLE_SIZE = 0.2

AA3_TO_IDX = {
    "ALA": 0, "CYS": 1, "ASP": 2, "GLU": 3, "PHE": 4,
    "GLY": 5, "HIS": 6, "ILE": 7, "LYS": 8, "LEU": 9,
    "MET": 10, "ASN": 11, "PRO": 12, "GLN": 13, "ARG": 14,
    "SER": 15, "THR": 16, "VAL": 17, "TRP": 18, "TYR": 19,
}
AA1_TO_IDX = {
    "A": 0, "C": 1, "D": 2, "E": 3, "F": 4,
    "G": 5, "H": 6, "I": 7, "K": 8, "L": 9,
    "M": 10, "N": 11, "P": 12, "Q": 13, "R": 14,
    "S": 15, "T": 16, "V": 17, "W": 18, "Y": 19,
}

NUM_AA = 20
# Per-residue channels (24 total):
#   0..19: 20 one-hot amino acid identity
#   20:    is_d_residue (1.0 if D-enantiomer residue, 0.0 if L/achiral)
#   21:    residue net partial charge
#   22:    residue mass / 100.0
#   23:    mean CA RMSF across sampled trajectory frames
RESIDUE_CHANNELS = NUM_AA + 4

AAINDEX_META_COLS = {
    "peptide_id", "peptide id", "id", "pid",
    "sequence", "seq", "group_id",
    "chirality", "enantiomer",
    "replicate", "rep",
    "folder_name", "folder",
    "hemolysis_pct", "hemolysis", "hemolytic_label", "label",
    "has_xtc",
    "target cell", "activity", "activity measure",
    "peptide concentration", "unit", "note", "reference", "threshold",
}


def set_seed(seed: int) -> None:
    """
    Sets random seeds for NumPy and PyTorch (CPU & CUDA).

    Args:
        seed (int): Random seed integer.

    Returns:
        None
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_rg(atom_group) -> float:
    """
    Computes the mass-weighted radius of gyration (Rg) for an MDAnalysis atom_group.

    Args:
        atom_group (MDAnalysis.core.groups.AtomGroup): Atoms for the current frame.

    Returns:
        float: Radius of gyration in Angstroms, or `np.nan` if empty/zero mass.
    """
    coords = atom_group.positions
    masses = atom_group.masses
    total_mass = float(np.sum(masses))
    if len(coords) == 0 or total_mass <= 0.0:
        return np.nan
    com = atom_group.center_of_mass()
    diff = coords - com
    return float(np.sqrt(np.sum(masses * np.sum(diff ** 2, axis=1)) / total_mass))


def extract_peptide_features(
    topology_path: Path,
    trajectory_path: Path,
    chirality: str = "L",
    max_residues: int = 50,
    stride: int = 1,
    backbone_sel: str = "protein and backbone",
    d_a_cutoff: float = DONOR_A_CUTOFF,
    d_h_a_angle_cutoff: float = DONOR_H_A_ANGLE_CUTOFF,
) -> tuple[dict[str, float], np.ndarray, list[str]]:
    """
    Extracts 16 scalar MD/topology summary features and a (24, max_residues) per-residue
    sequence/dynamics tensor from an Amber `.prmtop` + OpenMM `.xtc` trajectory.

    Args:
        topology_path (Path): Path to Amber `.prmtop` topology file.
        trajectory_path (Path): Path to GROMACS/OpenMM `.xtc` trajectory file.
        chirality (str): Peptide chirality ("L" or "D") used to flag D-residues.
        max_residues (int): Fixed sequence padding&truncation length for Conv1d.
        stride (int): Frame subsampling (stride) across the trajectory.
        backbone_sel (str): MDAnalysis atom selection string for backbone RMSD&Rg.
        d_a_cutoff (float): Donor-acceptor distance cutoff (Angstroms) for H-bonds. 
        d_h_a_angle_cutoff (float): Donor-H-acceptor angle cutoff (degrees) for H-bonds. (note -> doesnt get over 140)

    Returns:
        tuple[dict[str, float], np.ndarray, list[str]]:
            - tabular_dict: Scalar MD & topology features (RMSD, Rg, H-bonds, charge, etc.).
            - seq_tensor: Float32 array of shape `(RESIDUE_CHANNELS, max_residues)`.
            - empty_el_details: Diagnostic strings for atoms missing element metadata. --> check angles cutoffs if filling up
    """
    if not topology_path.exists():
        raise FileNotFoundError(f"Topology not found: {topology_path}")
    if not trajectory_path.exists():
        raise FileNotFoundError(f"Trajectory not found: {trajectory_path}")

    norm_chirality = parse_chirality_arg(chirality)
    u = mda.Universe(
        str(topology_path),
        str(trajectory_path),
        to_guess=["elements"],
        refresh_offsets=True,
    )

    if not hasattr(u.atoms, "elements") or np.any(u.atoms.elements == ""):
        u.guess_TopologyAttrs(to_guess=["elements"])

    n_total_frames = len(u.trajectory)
    if n_total_frames == 0:
        raise ValueError(f"Trajectory has 0 frames: {trajectory_path}")

    frame_indices = list(range(0, n_total_frames, max(1, stride)))

    protein = u.select_atoms("protein")
    backbone = u.select_atoms(backbone_sel)
    if len(backbone) == 0:
        backbone = protein

    # 1. Backbone RMSD relative to first sampled frame
    rmsd_analyzer = rms.RMSD(u, select=backbone_sel, ref_frame=frame_indices[0])
    rmsd_analyzer.run(frames=frame_indices)
    rmsd_vals = rmsd_analyzer.results.rmsd[:, 2]

    # 2. Radius of gyration across sampled frames
    rg_vals = []
    for idx in frame_indices:
        u.trajectory[idx]
        rg_vals.append(compute_rg(backbone))
    rg_arr = np.asarray(rg_vals, dtype=float)

    # 3. Intra-protein hydrogen bonds across sampled frames
    total_hbonds = np.nan
    unique_hbonds = np.nan
    if HBA_AVAILABLE and len(protein) > 0:
        try:
            start_f = frame_indices[0]
            stop_f = frame_indices[-1] + 1
            hba = HBA(
                universe=u,
                between=[["protein", "protein"]],
                d_a_cutoff=d_a_cutoff,
                d_h_a_angle_cutoff=d_h_a_angle_cutoff,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                hba.run(start=start_f, stop=stop_f, step=max(1, stride))
            hb = np.asarray(hba.results.hbonds)
            total_hbonds = float(len(hb))
            if len(hb) > 0 and hb.shape[1] >= 4:
                pairs = {(int(r[1]), int(r[2]), int(r[3])) for r in hb}
                unique_hbonds = float(len(pairs))
            else:
                unique_hbonds = 0.0
        except Exception as exc:
            warnings.warn(f"H-bond analysis skipped due to error: {exc}")

    # 4. Per-residue topology, chirality & CA RMSF tensor for Conv1d branch
    residues = list(protein.residues)[:max_residues]
    ca_group = protein.select_atoms("name CA")
    rmsf_by_resid: dict[int, float] = {}
    if len(ca_group) > 0:
        aligner = rms.RMSF(ca_group).run(frames=frame_indices)
        for atom, val in zip(ca_group, aligner.results.rmsf):
            rmsf_by_resid[atom.resid] = float(val)

    seq_tensor = np.zeros((RESIDUE_CHANNELS, max_residues), dtype=np.float32)
    net_charge = 0.0
    d_residue_count = 0

    for i, res in enumerate(residues):
        raw_resname = res.resname.strip().upper()
        is_d_res = False
        resname = raw_resname

        # Detect explicit D-residue naming (e.g., DALA) or D-chirality peptide (non-GLY --> GLY is achiral, note ILE and THR have 2 chiral centers)
        if len(raw_resname) == 4 and raw_resname.startswith("D") and raw_resname[1:] in AA3_TO_IDX:
            resname = raw_resname[1:]
            is_d_res = True
        elif norm_chirality == "D" and raw_resname in AA3_TO_IDX and raw_resname != "GLY":
            is_d_res = True

        aa_idx = AA3_TO_IDX.get(resname)
        if aa_idx is not None:
            seq_tensor[aa_idx, i] = 1.0

        if is_d_res:
            d_residue_count += 1

        res_charge = float(np.sum(res.atoms.charges)) if hasattr(res.atoms, "charges") else 0.0
        res_mass = float(np.sum(res.atoms.masses)) if hasattr(res.atoms, "masses") else 0.0
        res_rmsf = float(rmsf_by_resid.get(res.resid, 0.0))

        seq_tensor[NUM_AA + 0, i] = 1.0 if is_d_res else 0.0
        seq_tensor[NUM_AA + 1, i] = res_charge
        seq_tensor[NUM_AA + 2, i] = res_mass / 100.0
        seq_tensor[NUM_AA + 3, i] = res_rmsf
        net_charge += res_charge

    n_prot_res = max(1, len(protein.residues))
    tabular_dict = {
        "chirality_is_d": 1.0 if norm_chirality == "D" else 0.0,
        "d_residue_fraction": float(d_residue_count) / float(n_prot_res),
        "n_atoms": float(len(u.atoms)),
        "n_protein_atoms": float(len(protein)),
        "n_residues": float(len(protein.residues)),
        "net_charge": float(net_charge),
        "n_sampled_frames": float(len(frame_indices)),
        "rmsd_mean": float(np.nanmean(rmsd_vals)),
        "rmsd_std": float(np.nanstd(rmsd_vals)),
        "rmsd_max": float(np.nanmax(rmsd_vals)),
        "rg_mean": float(np.nanmean(rg_arr)),
        "rg_std": float(np.nanstd(rg_arr)),
        "rg_min": float(np.nanmin(rg_arr)),
        "rg_max": float(np.nanmax(rg_arr)),
        "total_hbonds": total_hbonds,
        "unique_hbonds": unique_hbonds,
    }
    empty_el_details = [
        f"{a.resname}:{a.resid}:{a.name}(q={getattr(a, 'charge', 0.0):.2f},an={getattr(a, 'atomic_number', 'NA')})"
        for a in u.atoms
        if not getattr(a, "element", "")
    ]
    return tabular_dict, seq_tensor, empty_el_details


def load_index_table(index_path: Path) -> pd.DataFrame:
    """
    Loads a CSV, TSV, or whitespace-delimited peptide index table.

    Args:
        index_path (Path): Path to the peptide index file.

    Returns:
        pd.DataFrame: Parsed index Dataframe with stripped column names.
    """
    first_line = ""
    for line in index_path.read_text().splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            first_line = stripped
            break
    sep = "," if "," in first_line and "\t" not in first_line else r"\s+"
    df = pd.read_csv(index_path, sep=sep, comment="#", engine="python")
    df.columns = [c.strip() for c in df.columns]
    return df


def parse_hemolysis_pct(val) -> float:
    """
    Parses a hemolysis percentage value (e.g., `'45.2%'` or `45.2`) into a float.

    Args:
        val (Any): Raw value from index table.

    Returns:
        float: Numeric percentage value, or `np.nan` if missing/unparseable.
    """
    if pd.isna(val):
        return np.nan
    cleaned = str(val).replace("%", "").strip()
    if not cleaned or cleaned.upper() in {"NA", "NAN", "NONE"}:
        return np.nan
    return float(cleaned)


def parse_chirality_arg(val: str) -> str:
    """
    Validates and normalizes a chirality string ("L", "D", or "ALL").

    Args:
        val (str): Raw chirality string from index column.

    Returns:
        str: Uppercase normalized chirality ("L", "D", or "ALL").
    """
    normalized = val.strip().upper()
    if normalized not in {"L", "D", "ALL"}:
        raise argparse.ArgumentTypeError(
            "Invalid chirality value. Must be 'L', 'D', or 'ALL'."
        )
    return normalized


def parse_feature_mode_arg(val: str) -> str:
    """
    Validates and normalizes the feature modality argument.

    Args:
        val (str): Raw feature mode string.

    Returns:
        str: Normalized mode ("md", "aaindex", or "both").
    """
    normalized = val.strip().lower()
    if normalized not in {"md", "aaindex", "both"}:
        raise argparse.ArgumentTypeError(
            "Invalid --feature-mode value. Must be 'md', 'aaindex', or 'both'."
        )
    return normalized


def parse_task_mode_arg(val: str) -> str:
    """
    Validates and normalizes the learning objective mode argument.

    Args:
        val (str): Raw task mode string.

    Returns:
        str: Normalized task mode ("multitask", "regression", or "classification").
    """
    normalized = val.strip().lower()
    if normalized not in {"multitask", "regression", "classification"}:
        raise argparse.ArgumentTypeError(
            "Invalid --task-mode value. Must be 'multitask', 'regression', or 'classification'."
        )
    return normalized


def _normalize_key(val) -> str:
    """
    Converts a DataFrame scalar value into a stripped string key.

    Args:
        val (Any): Input cell value.

    Returns:
        str: Stripped string representation, or empty string if NaN.
    """
    if pd.isna(val):
        return ""
    return str(val).strip()


def _sequence_candidates(seq: str) -> list[str]:
    """
    Generates normalized lookup variants for L- and D-peptide sequence strings
    (stripping trailing "d" or leading "D-" prefixes for AAindex matching).

    Args:
        seq (str): Raw amino acid sequence string.

    Returns:
        list[str]: Ordered deduplicated candidate lookup tags.
    """
    s = seq.strip()
    if not s:
        return []
    candidates = [s, s.upper()]
    if len(s) > 1 and s[-1].lower() == "d":
        candidates.extend([s[:-1], s[:-1].upper()])
    stripped_prefix = re.sub(r"^[dD][-_]?", "", s)
    if stripped_prefix and stripped_prefix != s:
        candidates.extend([stripped_prefix, stripped_prefix.upper()])
    seen = []
    for c in candidates:
        if c not in seen:
            seen.append(c)
    return seen


def load_aaindex_table(
    aaindex_csv: Path,
) -> tuple[pd.DataFrame, list[str], dict[str, int], dict[str, int]]:
    """
    Loads an AAindex1/2/3 feature CSV and builds fast ID and sequence lookup maps.

    Args:
        aaindex_csv (Path): Path to AAindex CSV file.

    Returns:
        tuple[pd.DataFrame, list[str], dict[str, int], dict[str, int]]:
            - aa_num_df: Numeric DataFrame with `aaindex_`-prefixed feature columns.
            - feature_cols: List of numeric AAindex column names.
            - id_to_row: Map from normalized peptide/folder ID to row index.
            - seq_to_row: Map from normalized sequence variant to row index.
    """
    if not aaindex_csv.exists():
        raise FileNotFoundError(f"AAindex CSV not found: {aaindex_csv}")

    raw_df = None
    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            raw_df = pd.read_csv(aaindex_csv, encoding=enc, low_memory=False)
            break
        except UnicodeDecodeError:
            continue
    if raw_df is None:
        raw_df = pd.read_csv(aaindex_csv, encoding="latin1", errors="replace", low_memory=False)

    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    col_lower_map = {c.lower(): c for c in raw_df.columns}
    id_col = next(
        (col_lower_map[k] for k in ("peptide_id", "peptide id", "id", "pid") if k in col_lower_map),
        None,
    )
    seq_col = next(
        (col_lower_map[k] for k in ("peptide sequence", "sequence", "seq", "group_id") if k in col_lower_map),
        None,
    )

    if id_col is None and seq_col is None:
        raise ValueError(
            f"AAindex CSV '{aaindex_csv}' must contain an ID column ('peptide_id'/'ID') "
            "or a 'sequence' column for matching."
        )

    feature_cols = []
    numeric_data = {}
    for c in raw_df.columns:
        if c.lower() in AAINDEX_META_COLS:
            continue
        series_num = pd.to_numeric(raw_df[c], errors="coerce")
        if series_num.notna().any():
            prefixed = c if c.startswith("aaindex_") else f"aaindex_{c}"
            numeric_data[prefixed] = series_num.astype(float)
            feature_cols.append(prefixed)

    if not feature_cols:
        raise ValueError(f"No numeric AAindex feature columns found in '{aaindex_csv}'.")

    aa_num_df = pd.DataFrame(numeric_data, index=raw_df.index)

    id_to_row: dict[str, int] = {}
    seq_to_row: dict[str, int] = {}

    for idx, r in raw_df.iterrows():
        if id_col is not None:
            pid_k = _normalize_key(r[id_col])
            if pid_k and pid_k not in id_to_row:
                id_to_row[pid_k] = idx
            if pid_k.upper() and pid_k.upper() not in id_to_row:
                id_to_row[pid_k.upper()] = idx
        if seq_col is not None:
            seq_k = _normalize_key(r[seq_col])
            for cand in _sequence_candidates(seq_k):
                if cand not in seq_to_row:
                    seq_to_row[cand] = idx

    return aa_num_df, feature_cols, id_to_row, seq_to_row


def lookup_aaindex_row(
    pep_id: str,
    group_id: str,
    folder_name: str,
    aa_num_df: pd.DataFrame,
    aa_feature_cols: list[str],
    id_to_row: dict[str, int],
    seq_to_row: dict[str, int],
) -> dict[str, float] | None:
    """
    Looks up a single peptide's AAindex feature vector by ID, folder name, or sequence.

    Args:
        pep_id (str): Peptide identifier.
        group_id (str): Peptide sequence or group identifier.
        folder_name (str): Simulation folder name.
        aa_num_df (pd.DataFrame): Numeric AAindex DataFrame.
        aa_feature_cols (list[str]): AAindex column names to extract.
        id_to_row (dict[str, int]): ID lookup dictionary.
        seq_to_row (dict[str, int]): Sequence lookup dictionary.

    Returns:
        dict[str, float] | None: Mapping of AAindex column -> value, or `None` if unmatched.
    """
    matched_idx = None

    for key in (pep_id, pep_id.upper(), folder_name, folder_name.upper()):
        if key and key in id_to_row:
            matched_idx = id_to_row[key]
            break

    if matched_idx is None:
        for cand in _sequence_candidates(group_id):
            if cand in seq_to_row:
                matched_idx = seq_to_row[cand]
                break

    if matched_idx is None:
        return None

    row_series = aa_num_df.loc[matched_idx, aa_feature_cols]
    return {
        col: float(row_series[col]) if pd.notna(row_series[col]) else np.nan
        for col in aa_feature_cols
    }


def _sequence_to_onehot_tensor(
    seq: str,
    chirality: str = "L",
    max_residues: int = 50,
) -> np.ndarray:
    """
    Builds a `(RESIDUE_CHANNELS, max_residues)` tensor from a 1-letter sequence and
    chirality flag when MD topology/trajectory files are not used.

    Args:
        seq (str): 1-letter amino acid sequence.
        chirality (str): "L" or "D" enantiomer designation.
        max_residues (int): Fixed sequence length dimension.

    Returns:
        np.ndarray: Float32 tensor of shape `(RESIDUE_CHANNELS, max_residues)`.
    """
    norm_chir = parse_chirality_arg(chirality)
    tensor = np.zeros((RESIDUE_CHANNELS, max_residues), dtype=np.float32)
    raw = str(seq).strip()
    is_d_seq = norm_chir == "D" or (len(raw) > 1 and raw[-1] == "d") or raw.startswith(("d-", "D-"))
    clean = "".join(ch for ch in raw.upper() if ch in AA1_TO_IDX)[:max_residues]
    for pos, aa in enumerate(clean):
        tensor[AA1_TO_IDX[aa], pos] = 1.0
        if is_d_seq and aa != "G":
            tensor[NUM_AA + 0, pos] = 1.0
    return tensor


def _resolve_existing_peptide_folder(
    root_dir: Path,
    pep_id: str,
    rep_id: str,
    default_folder_name: str,
    marker_rel_file: str | None = None,
) -> str:
    """
    Resolves the actual folder name under `root_dir`, checking `default_folder_name`
    first and falling back to renamed duplicates
    (`peptide_<id>_hemo*_row*_replicate_<rep>`).

    Args:
        root_dir (Path): Parent topology or trajectory directory.
        pep_id (str): Peptide ID string.
        rep_id (str): Replicate ID string.
        default_folder_name (str): Canonical folder name `peptide_<id>_replicate_<rep>`.
        marker_rel_file (str | None): Optional required file inside the original folder --> extra 

    Returns:
        str: Resolved directory name under `root_dir`.
    """
    candidate = root_dir / default_folder_name
    if candidate.is_dir() and (
        marker_rel_file is None or (candidate / marker_rel_file).is_file()
    ):
        return default_folder_name

    if pep_id:
        pattern = (
            f"peptide_{pep_id}_hemo*_row*_replicate_{rep_id}"
            if rep_id
            else f"peptide_{pep_id}_hemo*_row*"
        )
        for match in sorted(root_dir.glob(pattern)):
            if match.is_dir() and (
                marker_rel_file is None or (match / marker_rel_file).is_file()
            ):
                return match.name

    return default_folder_name


def resolve_chirality_roots(
    chirality: str,
    base_dir: Path,
    topo_root_override: Path | None = None,
    traj_root_override: Path | None = None,
) -> tuple[Path, Path]:
    """
    Resolves default topology and trajectory root directories for a given chirality.

    Args:
        chirality (str): "L" or "D".
        base_dir (Path): Project base directory on HPC/local filesystem.
        topo_root_override (Path | None): Optional explicit topology root path.
        traj_root_override (Path | None): Optional explicit trajectory root path.

    Returns:
        tuple[Path, Path]: `(topo_root, traj_root)` directory paths.
    """
    norm_chir = parse_chirality_arg(chirality)
    topo_root = (
        topo_root_override
        if topo_root_override is not None
        else base_dir / ("results_D" if norm_chir == "D" else "inputs")
    )
    traj_root = (
        traj_root_override
        if traj_root_override is not None
        else base_dir / ("d_sim_results" if norm_chir == "D" else "sim_results")
    )
    return topo_root, traj_root


def build_dataset_from_index(
    index_path: Path,
    chirality: str,
    feature_mode: str,
    base_dir: Path,
    topo_root_override: Path | None = None,
    traj_root_override: Path | None = None,
    aaindex_csv: Path | None = None,
    prefix_template: str = "sim_{folder_name}",
    label_threshold: float = DEFAULT_THRESHOLD,
    max_residues: int = 50,
    stride: int = DEFAULT_STRIDE,
    require_has_xtc: bool = False,
    require_labels: bool = True,
    flagged_log_path: Path | None = None,
    existing_keys: set[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Reads the peptide index table, filters by chirality ("L", "D", or "ALL"), extracts
    MD topology/trajectory features and/or AAindex features, deduplicates repeated
    peptides by lowest hemolysis %, and constructs residue tensors.

    Args:
        index_path (Path): Path to peptide index file.
        chirality (str): Chirality filter ("L", "D", or "ALL").
        feature_mode (str): Feature modality ("md", "aaindex", or "both").
        base_dir (Path): Base directory containing `inputs`, `results_D`, `sim_results`, `d_sim_results`.
        topo_root_override (Path | None): Optional override for topology directory.
        traj_root_override (Path | None): Optional override for trajectory directory.
        aaindex_csv (Path | None): Optional path to AAindex feature CSV.
        prefix_template (str): Trajectory filename template.
        label_threshold (float): Hemolysis % cutoff for binary class label (`pct >= threshold -> 1`).
        max_residues (int): Max residue length for Conv1d tensor.
        stride (int): Frame stride for MDAnalysis trajectory reading.
        require_has_xtc (bool): If True, skips rows where `has_xtc` is False.
        require_labels (bool): If True, skips rows without valid hemolysis labels/percentages.
        flagged_log_path (Path | None): File path to log atoms with missing elements.
        existing_keys (set[tuple[str, str]] | None): Set of `(chirality, folder_name)` already cached.

    Returns:
        tuple[pd.DataFrame, np.ndarray]:
            - DataFrame containing metadata, targets, and extracted tabular features.
            - Float32 tensor array of shape `(N, RESIDUE_CHANNELS, max_residues)`.
    """
    target_chirality = parse_chirality_arg(chirality)
    mode = parse_feature_mode_arg(feature_mode)
    idx_df = load_index_table(index_path)

    if "chirality" not in idx_df.columns:
        raise ValueError(f"Index file '{index_path}' must contain a 'chirality' column.")

    need_md = mode in {"md", "both"}
    need_aaindex = mode in {"aaindex", "both"}

    aa_num_df = None
    aa_feature_cols: list[str] = []
    id_to_row: dict[str, int] = {}
    seq_to_row: dict[str, int] = {}

    if need_aaindex:
        if aaindex_csv is None:
            raise ValueError("--aaindex-csv is required when --feature-mode is 'aaindex' or 'both'.")
        aa_num_df, aa_feature_cols, id_to_row, seq_to_row = load_aaindex_table(aaindex_csv)
        print(
            f"Loaded {len(aa_feature_cols)} numeric AAindex columns from {aaindex_csv}",
            flush=True,
        )

    idx_df["_norm_chirality"] = (
        idx_df["chirality"].fillna("").astype(str).str.strip().str.upper()
    )
    if target_chirality == "ALL":
        filtered_df = idx_df[idx_df["_norm_chirality"].isin({"L", "D"})].copy()
    else:
        filtered_df = idx_df[idx_df["_norm_chirality"] == target_chirality].copy()

    print(
        f"Filtering index for chirality='{target_chirality}': "
        f"kept {len(filtered_df)} of {len(idx_df)} rows (mode='{mode}')",
        flush=True,
    )

    if flagged_log_path is None:
        flagged_log_path = Path(f"flagged_atomic_number_{target_chirality}.txt")
    flagged_log_path = Path(flagged_log_path)
    flagged_log_path.parent.mkdir(parents=True, exist_ok=True)
    flagged_log_path.write_text("", encoding="utf-8")

    rows = []
    tensors = []
    skipped = 0
    total_rows = len(filtered_df)

    for row_idx, (_, rec) in enumerate(filtered_df.iterrows(), start=1):
        row_chirality = str(rec["_norm_chirality"]).strip().upper()
        pep_id = (
            str(rec["peptide_id"]).strip()
            if "peptide_id" in rec and pd.notna(rec["peptide_id"])
            else ""
        )
        rep_id = (
            str(rec["replicate"]).strip()
            if "replicate" in rec and pd.notna(rec["replicate"])
            else ""
        )

        if "folder_name" in rec and pd.notna(rec["folder_name"]) and str(rec["folder_name"]).strip():
            folder_name = str(rec["folder_name"]).strip()
        else:
            folder_name = f"peptide_{pep_id}_replicate_{rep_id}"

        if existing_keys and (row_chirality, folder_name) in existing_keys:
            continue

        if require_has_xtc and "has_xtc" in rec:
            has_xtc_val = str(rec["has_xtc"]).strip().lower() in {"true", "1", "yes", "y"}
            if not has_xtc_val:
                skipped += 1
                continue

        topo_root, traj_root = resolve_chirality_roots(
            chirality=row_chirality,
            base_dir=base_dir,
            topo_root_override=topo_root_override,
            traj_root_override=traj_root_override,
        )

        if not ("folder_name" in rec and pd.notna(rec["folder_name"]) and str(rec["folder_name"]).strip()):
            sim_probe_name = prefix_template.format(
                folder_name=folder_name, peptide_id=pep_id, replicate=rep_id
            ) + ".xtc"
            if need_md and traj_root.is_dir():
                folder_name = _resolve_existing_peptide_folder(
                    root_dir=traj_root,
                    pep_id=pep_id,
                    rep_id=rep_id,
                    default_folder_name=folder_name,
                    marker_rel_file=sim_probe_name,
                )
            elif topo_root.is_dir():
                folder_name = _resolve_existing_peptide_folder(
                    root_dir=topo_root,
                    pep_id=pep_id,
                    rep_id=rep_id,
                    default_folder_name=folder_name,
                    marker_rel_file="system.prmtop",
                )

        if "topology_path" in rec and pd.notna(rec["topology_path"]):
            topo_path = Path(str(rec["topology_path"]).strip())
        else:
            topo_path = topo_root / folder_name / "system.prmtop"

        if "trajectory_path" in rec and pd.notna(rec["trajectory_path"]):
            traj_path = Path(str(rec["trajectory_path"]).strip())
        else:
            sim_prefix = prefix_template.format(
                folder_name=folder_name, peptide_id=pep_id, replicate=rep_id
            )
            traj_path = traj_root / folder_name / f"{sim_prefix}.xtc"

        if need_md and not (topo_path.exists() and traj_path.exists()):
            skipped += 1
            continue

        pct_val = (
            parse_hemolysis_pct(rec["hemolysis_pct"])
            if "hemolysis_pct" in rec
            else np.nan
        )

        if "hemolytic_label" in rec and pd.notna(rec["hemolytic_label"]):
            label: float | int = int(rec["hemolytic_label"])
        elif not np.isnan(pct_val):
            label = int(pct_val >= label_threshold)
        else:
            if require_labels:
                skipped += 1
                continue
            label = np.nan

        group_id = (
            str(rec["sequence"]).strip()
            if "sequence" in rec and pd.notna(rec["sequence"])
            else (pep_id or folder_name)
        )

        aa_dict: dict[str, float] = {}
        if need_aaindex and aa_num_df is not None:
            matched_aa = lookup_aaindex_row(
                pep_id=pep_id,
                group_id=group_id,
                folder_name=folder_name,
                aa_num_df=aa_num_df,
                aa_feature_cols=aa_feature_cols,
                id_to_row=id_to_row,
                seq_to_row=seq_to_row,
            )
            if matched_aa is None:
                skipped += 1
                continue
            aa_dict = matched_aa

        flagged_messages = []
        empty_el_details = []

        if need_md:
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                md_feats, tensor, empty_el_details = extract_peptide_features(
                    topology_path=topo_path,
                    trajectory_path=traj_path,
                    chirality=row_chirality,
                    max_residues=max_residues,
                    stride=stride,
                )

            for w in caught_warnings:
                msg = str(w.message)
                if "ATOMIC_NUMBER" in msg or "element" in msg.lower():
                    flagged_messages.append(msg)
                else:
                    warnings.warn(w.message, category=w.category)

            if not flagged_messages:
                empty_el_details = []
        else:
            md_feats = {
                "chirality_is_d": 1.0 if row_chirality == "D" else 0.0,
            }
            tensor = _sequence_to_onehot_tensor(
                seq=group_id,
                chirality=row_chirality,
                max_residues=max_residues,
            )

        row = {
            "peptide_id": pep_id or folder_name,
            "folder_name": folder_name,
            "group_id": group_id,
            "chirality": row_chirality,
            "hemolytic_label": label,
            "hemolysis_pct_num": pct_val,
        }
        row.update(md_feats)
        row.update(aa_dict)
        rows.append(row)
        tensors.append(tensor)

        if flagged_messages:
            row_status = f"FLAGGED ({len(empty_el_details)} empty-el atoms)"
            with flagged_log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    f"Peptide: {pep_id or folder_name} | Chirality: {row_chirality} | "
                    f"Folder: {folder_name} | Topo: {topo_path}\n"
                )
                for f_msg in flagged_messages:
                    fh.write(f"Warning: {f_msg}\n")
                fh.write(
                    f"Empty-element atoms ({len(empty_el_details)}): {', '.join(empty_el_details)}\n\n"
                )
        else:
            row_status = "ok"

        if row_idx == 1 or row_idx % 10 == 0 or row_idx == total_rows or flagged_messages:
            print(
                f"[{row_idx}/{total_rows}] {pep_id or folder_name} ({row_chirality}, {folder_name}) -> {row_status} "
                f"[Extracted: {len(rows)}, skipped: {skipped}]",
                flush=True,
            )

    if skipped > 0:
        print(
            f"Skipped {skipped} index rows (missing files, has_xtc=False, missing AAindex match, or missing labels)",
            flush=True,
        )
    if not rows:
        if existing_keys:
            empty_tensors = np.zeros((0, RESIDUE_CHANNELS, max_residues), dtype=np.float32)
            return pd.DataFrame(rows), empty_tensors
        raise RuntimeError("No valid peptide entries found from index file.")

    out_df = pd.DataFrame(rows)
    out_tensors = np.stack(tensors, axis=0)

    if len(out_df) > 1 and "hemolysis_pct_num" in out_df.columns:
        pct_vals = pd.to_numeric(out_df["hemolysis_pct_num"], errors="coerce")
        order = np.argsort(pct_vals.fillna(np.inf).to_numpy(), kind="mergesort")
        out_df = out_df.iloc[order].reset_index(drop=True)
        out_tensors = out_tensors[order]

        dedup_cols = [c for c in ("chirality", "group_id") if c in out_df.columns]
        if dedup_cols:
            before_n = len(out_df)
            keep_mask = (~out_df.duplicated(subset=dedup_cols, keep="first")).to_numpy()
            out_df = out_df.loc[keep_mask].reset_index(drop=True)
            out_tensors = out_tensors[keep_mask]

            if len(out_df) < before_n:
                print(
                    f"Kept lowest hemolysis % for repeating peptides: {before_n} -> {len(out_df)} rows",
                    flush=True,
                )

    return out_df, out_tensors


class HybridPeptideDataset(Dataset):
    """
    PyTorch Dataset yielding standardized tabular features, per-residue sequence tensors,
    continuous hemolysis percentage targets, and binary hemolytic class labels.
    """

    def __init__(
        self,
        tab_scaled: np.ndarray,
        seq_tensors: np.ndarray,
        pct_targets: np.ndarray,
        cls_labels: np.ndarray,
    ):
        """
        Initializes the HybridPeptideDataset.

        Args:
            tab_scaled (np.ndarray): Standardized tabular matrix of shape `(N, F)`.
            seq_tensors (np.ndarray): Residue tensor array of shape `(N, C, L)`.
            pct_targets (np.ndarray): Continuous hemolysis % vector of shape `(N,)`.
            cls_labels (np.ndarray): Binary hemolytic labels (`0`/`1`) vector of shape `(N,)`.
        """
        self.tab = torch.tensor(tab_scaled, dtype=torch.float32)
        self.seq = torch.tensor(seq_tensors, dtype=torch.float32)
        self.y_pct = torch.tensor(pct_targets, dtype=torch.float32)
        self.y_cls = torch.tensor(cls_labels, dtype=torch.float32)

    def __len__(self) -> int:
        """
        Returns the total number of samples in the dataset.

        Returns:
            int: Sample count `N`.
        """
        return len(self.y_cls)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Retrieves a single multi-modal sample tuple at index `idx`.

        Args:
            idx (int): Sample index.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                `(tab_features, seq_tensor, hemolysis_pct, binary_label)`
        """
        return self.tab[idx], self.seq[idx], self.y_pct[idx], self.y_cls[idx]


class HemolyticHybridNet(nn.Module):
    """
    Chirality-aware multi-modal neural network combining:
      1) Linear MLP branch on tabular MD/topology and/or AAindex features (`h_tab in R^32`)
      2) 1D CNN branch over residue topology + chirality + RMSF sequence channels (`h_seq in R^64`)
      3) Shared 32-D bottleneck feeding dual regression (`pred_pct`) and classification (`cls_logit`) heads
    """

    def __init__(
        self,
        num_tabular_features: int,
        seq_channels: int = RESIDUE_CHANNELS,
        use_conv_branch: bool = True,
    ):
        """
        Initializes the HemolyticHybridNet architecture.

        Args:
            num_tabular_features (int): Input dimension `F` of the tabular branch.
            seq_channels (int): Number of residue channels (`24`) in the 1D CNN input.
            use_conv_branch (bool): Whether to include the 1D CNN sequence-dynamics branch.
        """
        super().__init__()
        self.use_conv_branch = use_conv_branch

        self.tabular_branch = nn.Sequential(
            nn.Linear(num_tabular_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

        if self.use_conv_branch:
            self.conv_branch = nn.Sequential(
                nn.Conv1d(in_channels=seq_channels, out_channels=32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1),
                nn.Flatten(),
            )
            head_in_dim = 32 + 64
        else:
            self.conv_branch = None
            head_in_dim = 32

        self.shared_head = nn.Sequential(
            nn.Linear(head_in_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.25),
        )
        self.reg_head = nn.Linear(32, 1)
        self.cls_head = nn.Linear(32, 1)

    def forward(
        self,
        x_tab: torch.Tensor,
        x_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Runs a forward pass returning continuous hemolysis % predictions and classification logits.

        Args:
            x_tab (torch.Tensor): Tabular feature batch of shape `(B, F)`.
            x_seq (torch.Tensor): Sequence tensor batch of shape `(B, C, L)`.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - pred_pct: Predicted continuous hemolysis percentage of shape `(B,)`.
                - cls_logit: Predicted hemolytic classification logit of shape `(B,)`.
        """
        h_tab = self.tabular_branch(x_tab)
        if self.use_conv_branch and self.conv_branch is not None:
            h_seq = self.conv_branch(x_seq)
            fused = torch.cat([h_tab, h_seq], dim=1)
        else:
            fused = h_tab

        rep = self.shared_head(fused)
        pred_pct = self.reg_head(rep).squeeze(1)
        cls_logit = self.cls_head(rep).squeeze(1)
        return pred_pct, cls_logit


def select_feature_columns_for_mode(df: pd.DataFrame, feature_mode: str) -> list[str]:
    """
    Selects numeric feature column names corresponding to the requested modality.

    Args:
        df (pd.DataFrame): Feature DataFrame.
        feature_mode (str): Feature modality ("md", "aaindex", or "both").

    Returns:
        list[str]: Ordered list of selected numeric feature column names.
    """
    mode = parse_feature_mode_arg(feature_mode)
    ignore_cols = {
        "peptide_id",
        "folder_name",
        "group_id",
        "chirality",
        "hemolysis_pct_num",
        "hemolytic_label",
    }
    numeric_cols = [
        c for c in df.columns if c not in ignore_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    aa_cols = [c for c in numeric_cols if c.startswith("aaindex_")]
    md_cols = [c for c in numeric_cols if not c.startswith("aaindex_")]

    if mode == "md":
        selected = md_cols
    elif mode == "aaindex":
        selected = aa_cols
    else:
        selected = md_cols + aa_cols

    if not selected:
        raise ValueError(f"No feature columns available for feature_mode='{mode}'.")
    return selected


def _split_group_or_stratified(
    indices: np.ndarray,
    y_cls: np.ndarray,
    groups: np.ndarray,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Splits sample indices into two subsets using `GroupShuffleSplit` (grouped by primary
    sequence `group_id`) when sufficient unique sequences exist, falling back to
    stratified random splitting otherwise.

    Args:
        indices (np.ndarray): Array of sample indices to split.
        y_cls (np.ndarray): Full binary class label array aligned with dataset rows.
        groups (np.ndarray): Full group identifier array aligned with dataset rows.
        test_size (float): Fraction of indices/peptides assigned to the holdout split.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple[np.ndarray, np.ndarray]: `(train_indices, holdout_indices)`.
    """
    sub_y = y_cls[indices]
    sub_groups = groups[indices]
    n_unique_groups = len(np.unique(sub_groups))

    if n_unique_groups >= 4 and len(indices) >= 5:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        rel_a, rel_b = next(splitter.split(indices, sub_y, sub_groups))
        return indices[rel_a], indices[rel_b]

    stratify_arg = (
        sub_y if len(np.unique(sub_y)) > 1 and min(np.bincount(sub_y)) >= 2 else None
    )
    rel_a, rel_b = train_test_split(
        np.arange(len(indices)), test_size=test_size, random_state=seed, stratify=stratify_arg
    )
    return indices[rel_a], indices[rel_b]


def _best_f1_threshold(targets: np.ndarray, probs: np.ndarray) -> float:
    """
    Finds the probability decision threshold in `[0.10, 0.90]` maximizing binary F1 score.

    Args:
        targets (np.ndarray): Ground-truth binary labels (`0`/`1`).
        probs (np.ndarray): Predicted positive class probabilities.

    Returns:
        float: Optimal probability threshold maximizing F1.
    """
    if len(np.unique(targets)) < 2 or len(probs) == 0:
        return 0.5
    best_th = 0.5
    best_score = -1.0
    for th in np.linspace(0.10, 0.90, 81):
        preds = (probs >= th).astype(int)
        score = f1_score(targets, preds, zero_division=0)
        if score > best_score:
            best_score = score
            best_th = float(th)
    return best_th


def compute_evaluation_metrics(
    y_pct_true: np.ndarray,
    y_pct_pred: np.ndarray,
    y_cls_true: np.ndarray,
    y_cls_probs: np.ndarray,
    decision_threshold: float,
) -> tuple[dict[str, float], np.ndarray]:
    """
    Computes continuous regression metrics (MAE, RMSE, R2) and binary classification
    metrics (accuracy, balanced accuracy, precision, recall, F1, ROC-AUC) plus a 2x2
    confusion matrix.

    Args:
        y_pct_true (np.ndarray): Ground-truth continuous hemolysis percentages (may contain NaN).
        y_pct_pred (np.ndarray): Predicted continuous hemolysis percentages.
        y_cls_true (np.ndarray): Ground-truth binary hemolytic labels (`0`/`1`).
        y_cls_probs (np.ndarray): Predicted hemolytic probabilities in `[0, 1]`.
        decision_threshold (float): Probability cutoff for positive binary classification.

    Returns:
        tuple[dict[str, float], np.ndarray]:
            - metrics: Dictionary of regression and classification metrics.
            - cm: 2x2 confusion matrix `[[TN, FP], [FN, TP]]`.
    """
    preds_bin = (y_cls_probs >= decision_threshold).astype(int)
    cm = confusion_matrix(y_cls_true, preds_bin, labels=[0, 1])

    valid_pct = np.isfinite(y_pct_true)
    if np.any(valid_pct):
        mae = float(mean_absolute_error(y_pct_true[valid_pct], y_pct_pred[valid_pct]))
        rmse = float(root_mean_squared_error(y_pct_true[valid_pct], y_pct_pred[valid_pct]))
        r2 = (
            float(r2_score(y_pct_true[valid_pct], y_pct_pred[valid_pct]))
            if np.sum(valid_pct) >= 2
            else float("nan")
        )
    else:
        mae, rmse, r2 = float("nan"), float("nan"), float("nan")

    metrics = {
        "mae_pct": mae,
        "rmse_pct": rmse,
        "r2_pct": r2,
        "accuracy": float(accuracy_score(y_cls_true, preds_bin)),
        "balanced_accuracy": float(balanced_accuracy_score(y_cls_true, preds_bin)),
        "precision": float(precision_score(y_cls_true, preds_bin, zero_division=0)),
        "recall": float(recall_score(y_cls_true, preds_bin, zero_division=0)),
        "f1": float(f1_score(y_cls_true, preds_bin, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(y_cls_true, y_cls_probs))
            if len(np.unique(y_cls_true)) > 1
            else float("nan")
        ),
    }
    return metrics, cm


def train_hybrid_model(
    df: pd.DataFrame,
    seq_tensors: np.ndarray,
    output_dir: Path,
    train_chirality: str,
    feature_mode: str,
    task_mode: str = "multitask",
    reg_loss_weight: float = 0.05,
    cls_loss_weight: float = 1.0,
    label_threshold: float = DEFAULT_THRESHOLD,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 50,
    val_size: float = 0.2,
    patience: int = 12,
    tune_threshold: bool = False,
) -> Path:
    """
    Trains `HemolyticHybridNet` for continuous hemolysis % regression, binary
    classification, or joint multi-task learning with early stopping, and saves the
    evaluation report and `.pt` checkpoint.

    Args:
        df (pd.DataFrame): Training DataFrame containing targets and extracted features.
        seq_tensors (np.ndarray): Residue tensor array of shape `(N, RESIDUE_CHANNELS, max_residues)`.
        output_dir (Path): Output directory for metrics report and `.pt` checkpoint.
        train_chirality (str): Chirality scope used in training ("L", "D" or "ALL")
        feature_mode (str): Feature modality ("md", "aaindex", or "both").
        task_mode (str): Objective mode ("multitask", "regression", or "classification").
        reg_loss_weight (float): Weight applied to SmoothL1 regression loss in multitask mode.
        cls_loss_weight (float): Weight applied to BCE classification loss in multitask mode.
        label_threshold (float): Hemolysis % cutoff for binary labels.
        epochs (int): Maximum training epochs.
        batch_size (int): Mini-batch size.
        lr (float): AdamW learning rate.
        weight_decay (float): AdamW L2 weight decay.
        seed (int): Random seed.
        val_size (float): Validation fraction of non-test samples.
        patience (int): Early stopping patience on validation loss.
        tune_threshold (bool): Whether to optimize binary classification cutoff on validation set.

    Returns:
        Path: File path to the saved `.pt` model checkpoint.
    """
    mode = parse_feature_mode_arg(feature_mode)
    t_mode = parse_task_mode_arg(task_mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_cols = select_feature_columns_for_mode(df, mode)
    use_conv_branch = mode in {"md", "both"}

    pct_series = pd.to_numeric(df["hemolysis_pct_num"], errors="coerce")
    cls_series = pd.to_numeric(df["hemolytic_label"], errors="coerce")

    if t_mode in {"multitask", "regression"}:
        valid_mask = pct_series.notna() & np.isfinite(pct_series)
    else:
        valid_mask = cls_series.notna() & np.isfinite(cls_series)

    df_clean = df.loc[valid_mask].reset_index(drop=True)
    seq_clean = seq_tensors[valid_mask.to_numpy()]
    if len(df_clean) < 4:
        raise RuntimeError(f"Insufficient valid labeled samples ({len(df_clean)}) for training.")

    y_pct_all = pd.to_numeric(df_clean["hemolysis_pct_num"], errors="coerce").to_numpy(dtype=np.float32)
    y_cls_all = (
        pd.to_numeric(df_clean["hemolytic_label"], errors="coerce")
        .fillna((pd.Series(y_pct_all) >= label_threshold).astype(int))
        .to_numpy(dtype=int)
    )

    X_raw = (
        df_clean[feature_cols]
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy()
    )
    groups = df_clean["group_id"].to_numpy()
    indices = np.arange(len(df_clean))

    train_val_idx, test_idx = _split_group_or_stratified(
        indices, y_cls_all, groups, test_size=TEST_SAMPLE_SIZE, seed=seed
    )
    if len(train_val_idx) >= 3 and 0.0 < val_size < 1.0:
        train_idx, val_idx = _split_group_or_stratified(
            train_val_idx, y_cls_all, groups, test_size=val_size, seed=seed + 1
        )
    else:
        train_idx, val_idx = train_val_idx, np.array([], dtype=int)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_raw[train_idx])
    X_val_scaled = (
        scaler.transform(X_raw[val_idx]) if len(val_idx) > 0 else np.empty((0, X_raw.shape[1]))
    )
    X_test_scaled = scaler.transform(X_raw[test_idx])

    # Drop zero-variance features (preserving chirality_is_d so cross-chirality inference keeps slot)
    std_vals = np.nanstd(X_train_scaled, axis=0)
    keep_mask = np.array(
        [
            (std_vals[i] > 1e-12) or (feature_cols[i] == "chirality_is_d")
            for i in range(len(feature_cols))
        ],
        dtype=bool,
    )
    if np.any(~keep_mask) and np.sum(keep_mask) > 0:
        kept_indices = np.where(keep_mask)[0]
        X_train_scaled = X_train_scaled[:, kept_indices]
        if len(val_idx) > 0:
            X_val_scaled = X_val_scaled[:, kept_indices]
        X_test_scaled = X_test_scaled[:, kept_indices]
        feature_cols = [feature_cols[i] for i in kept_indices]
        scaler.mean_ = scaler.mean_[kept_indices]
        scaler.scale_ = scaler.scale_[kept_indices]

    for i, col in enumerate(feature_cols):
        if col == "chirality_is_d" and scaler.scale_[i] < 1e-12:
            scaler.scale_[i] = 1.0

    train_ds = HybridPeptideDataset(
        X_train_scaled, seq_clean[train_idx], y_pct_all[train_idx], y_cls_all[train_idx]
    )
    val_ds = (
        HybridPeptideDataset(
            X_val_scaled, seq_clean[val_idx], y_pct_all[val_idx], y_cls_all[val_idx]
        )
        if len(val_idx) > 0
        else None
    )
    test_ds = HybridPeptideDataset(
        X_test_scaled, seq_clean[test_idx], y_pct_all[test_idx], y_cls_all[test_idx]
    )

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = (
        DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)
        if val_ds is not None and len(val_ds) > 0
        else None
    )
    test_loader = DataLoader(test_ds, batch_size=min(batch_size, len(test_ds)), shuffle=False)

    model = HemolyticHybridNet(
        num_tabular_features=len(feature_cols),
        seq_channels=RESIDUE_CHANNELS,
        use_conv_branch=use_conv_branch,
    ).to(device)

    n_pos = int((y_cls_all[train_idx] == 1).sum())
    n_neg = int((y_cls_all[train_idx] == 0).sum())
    if n_pos > 0 and n_neg > 0:
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
        cls_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        cls_criterion = nn.BCEWithLogitsLoss()

    reg_criterion = nn.SmoothL1Loss(beta=5.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _batch_loss(
        pred_pct: torch.Tensor,
        cls_logit: torch.Tensor,
        yb_pct: torch.Tensor,
        yb_cls: torch.Tensor,
    ) -> torch.Tensor:
        if t_mode == "regression":
            return reg_criterion(pred_pct, yb_pct)
        if t_mode == "classification":
            return cls_criterion(cls_logit, yb_cls)
        loss_cls = cls_criterion(cls_logit, yb_cls)
        finite_mask = torch.isfinite(yb_pct)
        if torch.any(finite_mask):
            loss_reg = reg_criterion(pred_pct[finite_mask], yb_pct[finite_mask])
        else:
            loss_reg = torch.tensor(0.0, device=device)
        return (cls_loss_weight * loss_cls) + (reg_loss_weight * loss_reg)

    best_val_loss = float("inf")
    best_epoch = 1
    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    epochs_no_improve = 0
    epochs_ran = 0

    for epoch in range(1, epochs + 1):
        epochs_ran = epoch
        model.train()
        running_loss = 0.0
        for x_tab, x_seq, yb_pct, yb_cls in train_loader:
            x_tab = x_tab.to(device)
            x_seq = x_seq.to(device)
            yb_pct = yb_pct.to(device)
            yb_cls = yb_cls.to(device)

            optimizer.zero_grad()
            pred_pct, cls_logit = model(x_tab, x_seq)
            loss = _batch_loss(pred_pct, cls_logit, yb_pct, yb_cls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(yb_cls)

        avg_train_loss = running_loss / max(1, len(train_ds))

        if val_loader is not None:
            model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for x_tab, x_seq, yb_pct, yb_cls in val_loader:
                    pred_pct, cls_logit = model(x_tab.to(device), x_seq.to(device))
                    v_loss = _batch_loss(
                        pred_pct, cls_logit, yb_pct.to(device), yb_cls.to(device)
                    )
                    val_loss_sum += v_loss.item() * len(yb_cls)
            avg_val_loss = val_loss_sum / max(1, len(val_ds))

            if avg_val_loss < best_val_loss - 1e-6:
                best_val_loss = avg_val_loss
                best_epoch = epoch
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epoch == 1 or epoch % 10 == 0 or epoch == epochs or epochs_no_improve >= patience:
                print(
                    f"Epoch {epoch:03d}/{epochs:03d} | Train Loss: {avg_train_loss:.4f} | "
                    f"Val Loss: {avg_val_loss:.4f} (best: {best_val_loss:.4f} at Epoch {best_epoch})",
                    flush=True,
                )

            if patience > 0 and epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience})", flush=True)
                break
        else:
            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(
                    f"Epoch {epoch:03d}/{epochs:03d} | Train Loss: {avg_train_loss:.4f}",
                    flush=True,
                )

    model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    model.eval()

    decision_threshold = 0.5
    if tune_threshold and val_loader is not None and t_mode != "regression":
        val_probs, val_targets = [], []
        with torch.no_grad():
            for x_tab, x_seq, _, yb_cls in val_loader:
                _, cls_logit = model(x_tab.to(device), x_seq.to(device))
                val_probs.append(torch.sigmoid(cls_logit).cpu().numpy())
                val_targets.append(yb_cls.numpy())
        decision_threshold = _best_f1_threshold(
            np.concatenate(val_targets).astype(int), np.concatenate(val_probs)
        )

    pct_preds_list, pct_targets_list = [], []
    probs_list, cls_targets_list = [], []
    with torch.no_grad():
        for x_tab, x_seq, yb_pct, yb_cls in test_loader:
            pred_pct, cls_logit = model(x_tab.to(device), x_seq.to(device))
            pred_pct_np = np.clip(pred_pct.cpu().numpy(), 0.0, 100.0)
            if t_mode == "regression":
                probs_np = (pred_pct_np >= label_threshold).astype(np.float32)
            else:
                probs_np = torch.sigmoid(cls_logit).cpu().numpy()

            pct_preds_list.append(pred_pct_np)
            pct_targets_list.append(yb_pct.numpy())
            probs_list.append(probs_np)
            cls_targets_list.append(yb_cls.numpy())

    pct_preds_all = np.concatenate(pct_preds_list)
    pct_targets_all = np.concatenate(pct_targets_list)
    probs_all = np.concatenate(probs_list)
    cls_targets_all = np.concatenate(cls_targets_list).astype(int)

    metrics, cm = compute_evaluation_metrics(
        y_pct_true=pct_targets_all,
        y_pct_pred=pct_preds_all,
        y_cls_true=cls_targets_all,
        y_cls_probs=probs_all,
        decision_threshold=decision_threshold,
    )
    tn, fp, fn, tp = cm.ravel()

    print(
        f"\nHold-out Test Evaluation (train_chirality={train_chirality}, mode={mode}, task={t_mode}):",
        flush=True,
    )
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}", flush=True)
    print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}", flush=True)

    report_path = output_dir / f"evaluation_metrics_{train_chirality}_{mode}_{t_mode}.txt"
    report_lines = [
        f"Train Chirality: {train_chirality}",
        f"Feature Mode: {mode}",
        f"Task Mode: {t_mode}",
        f"Seed: {seed}",
        f"Max Epochs Configured: {epochs}",
        f"Best Epoch: {best_epoch}",
        f"Best Val Loss: {best_val_loss:.6f}" if val_loader is not None else "Best Val Loss: N/A",
        f"Decision Threshold: {decision_threshold:.4f}",
        f"Label Threshold (%): {label_threshold:.2f}",
        f"Train Samples: {len(train_idx)} (pos={n_pos}, neg={n_neg})",
        f"Validation Samples: {len(val_idx)}",
        f"Test Samples: {len(cls_targets_all)}",
        f"Tabular Features Used: {len(feature_cols)}",
        "",
        "Metrics:",
    ]
    for k, v in metrics.items():
        report_lines.append(f"  {k}: {v:.4f}")
    report_lines.extend([
        "",
        "Confusion Matrix (rows=actual [0, 1], cols=predicted [0, 1]):",
        f"  {'':12s} Pred 0  Pred 1",
        f"  {'Actual 0':12s} {cm[0, 0]:6d}  {cm[0, 1]:6d}",
        f"  {'Actual 1':12s} {cm[1, 0]:6d}  {cm[1, 1]:6d}",
        f"  TN={tn}, FP={fp}, FN={fn}, TP={tp}",
    ])
    report_path.write_text("\n".join(report_lines) + "\n")
    print(f"Saved evaluation report to {report_path}", flush=True)

    ckpt_path = output_dir / f"hemolytic_hybrid_{train_chirality}_{mode}_{t_mode}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "chirality": train_chirality,
            "feature_mode": mode,
            "task_mode": t_mode,
            "label_threshold": label_threshold,
            "feature_columns": feature_cols,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "metrics": metrics,
            "confusion_matrix": cm,
            "max_epochs": epochs,
            "epochs_ran": epochs_ran,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "patience": patience,
            "val_size": val_size,
            "tune_threshold": tune_threshold,
            "decision_threshold": decision_threshold,
        },
        ckpt_path,
    )
    print(f"Saved model checkpoint to {ckpt_path}", flush=True)
    return ckpt_path


def evaluate_or_predict_dataset(
    df: pd.DataFrame,
    seq_tensors: np.ndarray,
    checkpoint_path: Path,
    output_csv: Path,
    report_txt: Path | None = None,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> pd.DataFrame:
    """
    Scores extracted MD/AAindex features and residue tensors (e.g., for D-enantiomer
    val trajectories) using a trained `.pt` checkpoint.

    Args:
        df (pd.DataFrame): Feature DataFrame built from MD topology/trajectory and/or AAindex.
        seq_tensors (np.ndarray): Residue tensor array of shape `(N, RESIDUE_CHANNELS, max_residues)`.
        checkpoint_path (Path): Path to trained `.pt` checkpoint.
        output_csv (Path): Path to per-peptide prediction CSV.
        report_txt (Path | None): Optional path to write evaluation metrics if labels exist.
        batch_size (int): Batch size.
        device (torch.device | None): Target PyTorch device

    Returns:
        pd.DataFrame: DataFrame with metadata, ground truth (if available), `pred_hemolysis_pct`,
            `hemolysis_prob`, and `pred_hemolytic`.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_mode = ckpt["feature_mode"]
    t_mode = ckpt.get("task_mode", "multitask")
    label_threshold = float(ckpt.get("label_threshold", DEFAULT_THRESHOLD))
    feature_cols: list[str] = ckpt["feature_columns"]
    scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
    scaler_scale = np.asarray(ckpt["scaler_scale"], dtype=np.float64)
    decision_threshold = float(ckpt.get("decision_threshold", 0.5))

    raw_matrix = np.zeros((len(df), len(feature_cols)), dtype=np.float64)
    for j, col in enumerate(feature_cols):
        if col in df.columns:
            raw_matrix[:, j] = (
                pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            )

    safe_scale = np.where(np.abs(scaler_scale) > 1e-12, scaler_scale, 1.0)
    x_scaled = np.nan_to_num(
        (raw_matrix - scaler_mean) / safe_scale, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    use_conv_branch = ckpt_mode in {"md", "both"}
    model = HemolyticHybridNet(
        num_tabular_features=len(feature_cols),
        seq_channels=RESIDUE_CHANNELS,
        use_conv_branch=use_conv_branch,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pct_preds_all = []
    probs_all = []
    with torch.no_grad():
        for start in range(0, len(df), batch_size):
            end = start + batch_size
            xb_tab = torch.tensor(x_scaled[start:end], dtype=torch.float32, device=device)
            xb_seq = torch.tensor(seq_tensors[start:end], dtype=torch.float32, device=device)
            pred_pct, cls_logit = model(xb_tab, xb_seq)
            pred_pct_np = np.clip(pred_pct.cpu().numpy(), 0.0, 100.0)
            if t_mode == "regression":
                probs_np = (pred_pct_np >= label_threshold).astype(np.float32)
            else:
                probs_np = torch.sigmoid(cls_logit).cpu().numpy()
            pct_preds_all.append(pred_pct_np)
            probs_all.append(probs_np)

    pred_pct_vec = np.concatenate(pct_preds_all) if pct_preds_all else np.array([], dtype=np.float32)
    probs_vec = np.concatenate(probs_all) if probs_all else np.array([], dtype=np.float32)
    preds_bin_vec = (probs_vec >= decision_threshold).astype(int)

    out_df = pd.DataFrame({
        "peptide_id": df["peptide_id"],
        "folder_name": df["folder_name"],
        "sequence": df["group_id"],
        "chirality": df["chirality"],
        "true_hemolysis_pct": df.get("hemolysis_pct_num", np.nan),
        "true_hemolytic_label": df.get("hemolytic_label", np.nan),
        "pred_hemolysis_pct": pred_pct_vec,
        "hemolysis_prob": probs_vec,
        "pred_hemolytic": preds_bin_vec,
    })
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved {len(out_df)} predictions to {output_csv}", flush=True)

    true_cls_series = pd.to_numeric(out_df["true_hemolytic_label"], errors="coerce")
    valid_eval = true_cls_series.notna().to_numpy()
    if np.any(valid_eval):
        y_cls_true = true_cls_series.loc[valid_eval].to_numpy(dtype=int)
        y_pct_true = pd.to_numeric(out_df["true_hemolysis_pct"], errors="coerce").to_numpy()[valid_eval]
        metrics, cm = compute_evaluation_metrics(
            y_pct_true=y_pct_true,
            y_pct_pred=pred_pct_vec[valid_eval],
            y_cls_true=y_cls_true,
            y_cls_probs=probs_vec[valid_eval],
            decision_threshold=decision_threshold,
        )
        tn, fp, fn, tp = cm.ravel()
        print("\nCross-Dataset / Target Chirality Evaluation:", flush=True)
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}", flush=True)
        print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}", flush=True)

        if report_txt is not None:
            lines = [
                f"Checkpoint: {checkpoint_path}",
                f"Evaluated Samples: {int(np.sum(valid_eval))}",
                f"Decision Threshold: {decision_threshold:.4f}",
                "",
                "Metrics:",
            ]
            for k, v in metrics.items():
                lines.append(f"  {k}: {v:.4f}")
            lines.extend([
                "",
                f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
            ])
            report_txt.write_text("\n".join(lines) + "\n")
            print(f"Saved evaluation report to {report_txt}", flush=True)

    return out_df


def score_generated_sequences(
    sequences: list[str],
    checkpoint_path: Path,
    chirality: str = "D",
    aaindex_csv: Path | None = None,
    max_residues: int = 50,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> pd.DataFrame:
    """
    Scores raw 1-letter peptide sequences (without pre-computed MD trajectories) using
    a trained `.pt` checkpoint, setting stereochemical tags (`chirality_is_d` and
    per-residue channel 20) and matching AAindex features when possible.

    Args:
        sequences (list[str]): Candidate 1-letter peptide sequences.
        checkpoint_path (Path): Path to saved `.pt` model checkpoint.
        chirality (str): Chirality ("L" or "D") assigned to the input sequences.
        aaindex_csv (Path | None): Optional AAindex CSV for sequence feature matching.
        max_residues (int): Sequence tensor length dimension.
        batch_size (int): Batch size.
        device (torch.device | None): Target PyTorch device.

    Returns:
        pd.DataFrame: DataFrame with `sequence`, `chirality`, `pred_hemolysis_pct`,
            `hemolysis_prob`, and `pred_hemolytic`.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    norm_chir = parse_chirality_arg(chirality)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_mode = ckpt["feature_mode"]
    t_mode = ckpt.get("task_mode", "multitask")
    label_threshold = float(ckpt.get("label_threshold", DEFAULT_THRESHOLD))
    feature_cols: list[str] = ckpt["feature_columns"]
    scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
    scaler_scale = np.asarray(ckpt["scaler_scale"], dtype=np.float64)
    decision_threshold = float(ckpt.get("decision_threshold", 0.5))

    aa_num_df = None
    aa_feature_cols: list[str] = []
    id_to_row: dict[str, int] = {}
    seq_to_row: dict[str, int] = {}
    if aaindex_csv is not None and ckpt_mode in {"aaindex", "both"}:
        aa_num_df, aa_feature_cols, id_to_row, seq_to_row = load_aaindex_table(aaindex_csv)

    raw_matrix = np.zeros((len(sequences), len(feature_cols)), dtype=np.float64)
    seq_array = np.zeros((len(sequences), RESIDUE_CHANNELS, max_residues), dtype=np.float32)
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}

    for idx, seq in enumerate(sequences):
        seq_array[idx] = _sequence_to_onehot_tensor(
            seq, chirality=norm_chir, max_residues=max_residues
        )
        if "chirality_is_d" in col_to_idx:
            raw_matrix[idx, col_to_idx["chirality_is_d"]] = 1.0 if norm_chir == "D" else 0.0
        if aa_num_df is not None:
            matched = lookup_aaindex_row(
                pep_id="",
                group_id=seq,
                folder_name="",
                aa_num_df=aa_num_df,
                aa_feature_cols=aa_feature_cols,
                id_to_row=id_to_row,
                seq_to_row=seq_to_row,
            )
            if matched is not None:
                for k, v in matched.items():
                    if k in col_to_idx and np.isfinite(v):
                        raw_matrix[idx, col_to_idx[k]] = float(v)

    safe_scale = np.where(np.abs(scaler_scale) > 1e-12, scaler_scale, 1.0)
    x_scaled = np.nan_to_num(
        (raw_matrix - scaler_mean) / safe_scale, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    use_conv_branch = ckpt_mode in {"md", "both"}
    model = HemolyticHybridNet(
        num_tabular_features=len(feature_cols),
        seq_channels=RESIDUE_CHANNELS,
        use_conv_branch=use_conv_branch,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pct_all, probs_all = [], []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            end = start + batch_size
            xb_tab = torch.tensor(x_scaled[start:end], dtype=torch.float32, device=device)
            xb_seq = torch.tensor(seq_array[start:end], dtype=torch.float32, device=device)
            pred_pct, cls_logit = model(xb_tab, xb_seq)
            pred_pct_np = np.clip(pred_pct.cpu().numpy(), 0.0, 100.0)
            if t_mode == "regression":
                probs_np = (pred_pct_np >= label_threshold).astype(np.float32)
            else:
                probs_np = torch.sigmoid(cls_logit).cpu().numpy()
            pct_all.append(pred_pct_np)
            probs_all.append(probs_np)

    pct_vec = np.concatenate(pct_all) if pct_all else np.array([], dtype=np.float32)
    probs_vec = np.concatenate(probs_all) if probs_all else np.array([], dtype=np.float32)
    preds_vec = (probs_vec >= decision_threshold).astype(int)

    return pd.DataFrame({
        "sequence": sequences,
        "chirality": norm_chir,
        "pred_hemolysis_pct": pct_vec,
        "hemolysis_prob": probs_vec,
        "pred_hemolytic": preds_vec,
    })


def load_or_extract_for_chirality(
    chirality: str,
    index_path: Path,
    feature_mode: str,
    base_dir: Path,
    cache_root: Path,
    run_output_dir: Path,
    topo_root_override: Path | None = None,
    traj_root_override: Path | None = None,
    aaindex_csv: Path | None = None,
    prefix_template: str = "sim_{folder_name}",
    label_threshold: float = DEFAULT_THRESHOLD,
    max_residues: int = 50,
    stride: int = DEFAULT_STRIDE,
    require_has_xtc: bool = False,
    require_labels: bool = True,
    reuse_features: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Loads cached feature CSV + residue tensor `.npy` for a chirality scope, or extracts
    and caches any newly simulated rows from the index file.

    Args:
        chirality (str): "L", "D", or "ALL".
        index_path (Path): Path to peptide index file.
        feature_mode (str): "md", "aaindex", or "both".
        base_dir (Path): Base simulation directory.
        cache_root (Path): Root directory for cached feature extractions.
        run_output_dir (Path): Output directory for this run's logs.
        topo_root_override (Path | None): Optional topology directory override.
        traj_root_override (Path | None): Optional trajectory directory override.
        aaindex_csv (Path | None): Optional AAindex CSV path.
        prefix_template (str): Trajectory filename pattern.
        label_threshold (float): Hemolysis % cutoff for binary label.
        max_residues (int): Max residue length for Conv1d tensor.
        stride (int): Trajectory reading frame stride.
        require_has_xtc (bool): Whether to require `has_xtc == True`.
        require_labels (bool): Whether to require valid hemolysis labels/percentages.
        reuse_features (bool): Whether to reuse/increment existing cached extractions.

    Returns:
        tuple[pd.DataFrame, np.ndarray]: `(features_df, seq_tensors)`.
    """
    cache_dir = cache_root / f"{chirality}_stride{stride}_maxres{max_residues}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    features_csv = cache_dir / f"mdanalysis_features_{chirality}.csv"
    tensors_npy = cache_dir / f"residue_tensors_{chirality}.npy"

    if reuse_features and features_csv.exists() and tensors_npy.exists():
        cached_df = pd.read_csv(features_csv)
        cached_tensors = np.load(tensors_npy)

        if "chirality" in cached_df.columns and "folder_name" in cached_df.columns:
            existing_keys = set(
                zip(
                    cached_df["chirality"].astype(str).str.strip().str.upper(),
                    cached_df["folder_name"].astype(str).str.strip(),
                )
            )
        else:
            existing_keys = set()

        new_df, new_tensors = build_dataset_from_index(
            index_path=index_path,
            chirality=chirality,
            feature_mode=feature_mode,
            base_dir=base_dir,
            topo_root_override=topo_root_override,
            traj_root_override=traj_root_override,
            aaindex_csv=aaindex_csv,
            prefix_template=prefix_template,
            label_threshold=label_threshold,
            max_residues=max_residues,
            stride=stride,
            require_has_xtc=require_has_xtc,
            require_labels=require_labels,
            flagged_log_path=run_output_dir / f"flagged_atomic_number_{chirality}.txt",
            existing_keys=existing_keys,
        )

        if len(new_df) > 0:
            df = pd.concat([cached_df, new_df], ignore_index=True)
            seq_tensors = np.concatenate([cached_tensors, new_tensors], axis=0)
            df.to_csv(features_csv, index=False)
            np.save(tensors_npy, seq_tensors)
            print(
                f"Appended {len(new_df)} new rows to cache in {cache_dir} "
                f"(total: {len(df)} rows, tensors shape {seq_tensors.shape})",
                flush=True,
            )
        else:
            df = cached_df.copy()
            seq_tensors = cached_tensors
            print(
                f"Reused cached extraction from {cache_dir} (0 new rows): "
                f"{len(df)} rows, tensors shape {seq_tensors.shape}",
                flush=True,
            )

        if "hemolysis_pct_num" in df.columns:
            pct_series = pd.to_numeric(df["hemolysis_pct_num"], errors="coerce")
            valid_pct = pct_series.notna()
            if valid_pct.any():
                df.loc[valid_pct, "hemolytic_label"] = (
                    pct_series.loc[valid_pct] >= label_threshold
                ).astype(int)

        has_aa_cols = any(c.startswith("aaindex_") for c in df.columns)
        if feature_mode in {"aaindex", "both"} and aaindex_csv is not None and not has_aa_cols:
            aa_num_df, aa_feature_cols, id_to_row, seq_to_row = load_aaindex_table(aaindex_csv)
            matched_rows = []
            keep_mask = []
            for _, r in df.iterrows():
                matched = lookup_aaindex_row(
                    pep_id=str(r.get("peptide_id", "")),
                    group_id=str(r.get("group_id", "")),
                    folder_name=str(r.get("folder_name", "")),
                    aa_num_df=aa_num_df,
                    aa_feature_cols=aa_feature_cols,
                    id_to_row=id_to_row,
                    seq_to_row=seq_to_row,
                )
                if matched is None:
                    keep_mask.append(False)
                else:
                    keep_mask.append(True)
                    matched_rows.append(matched)

            keep_arr = np.asarray(keep_mask, dtype=bool)
            df = df.loc[keep_arr].reset_index(drop=True)
            seq_tensors = seq_tensors[keep_arr]
            aa_df = pd.DataFrame(matched_rows, index=df.index)
            df = pd.concat([df, aa_df], axis=1)

        return df, seq_tensors

    df, seq_tensors = build_dataset_from_index(
        index_path=index_path,
        chirality=chirality,
        feature_mode=feature_mode,
        base_dir=base_dir,
        topo_root_override=topo_root_override,
        traj_root_override=traj_root_override,
        aaindex_csv=aaindex_csv,
        prefix_template=prefix_template,
        label_threshold=label_threshold,
        max_residues=max_residues,
        stride=stride,
        require_has_xtc=require_has_xtc,
        require_labels=require_labels,
        flagged_log_path=run_output_dir / f"flagged_atomic_number_{chirality}.txt",
    )
    df.to_csv(features_csv, index=False)
    np.save(tensors_npy, seq_tensors)
    print(
        f"Saved {len(df)} {chirality} ({feature_mode}) feature rows to {features_csv} "
        f"and tensors to {tensors_npy}",
        flush=True,
    )
    return df, seq_tensors


def main() -> None:
    """
    Entry point for chirality-aware peptide hemolysis % regression & classification.

    Returns:
        None
    """
    parser = argparse.ArgumentParser(
        description="Chirality-Aware MDAnalysis + AAindex + Conv1d/Linear Hemolysis Regressor & Classifier"
    )
    parser.add_argument("--index", type=Path, required=True, help="Path to peptide index.txt table")
    parser.add_argument(
        "--chirality",
        type=parse_chirality_arg,
        default="ALL",
        help="Training chirality ('L', 'D', or 'ALL'; default: 'ALL')",
    )
    parser.add_argument(
        "--eval-chirality",
        type=parse_chirality_arg,
        default=None,
        help="Optional target chirality ('L' or 'D') to score after training",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional path to existing `.pt` checkpoint to skip training and evaluate --eval-chirality",
    )
    parser.add_argument(
        "--feature-mode",
        type=parse_feature_mode_arg,
        required=True,
        help="Feature set: 'md', 'aaindex', or 'both'",
    )
    parser.add_argument(
        "--task-mode",
        type=parse_task_mode_arg,
        default="multitask",
        help="Learning objective: 'multitask', 'regression', or 'classification'",
    )
    parser.add_argument("--reg-loss-weight", type=float, default=0.05, help="SmoothL1 % loss weight")
    parser.add_argument("--cls-loss-weight", type=float, default=1.0, help="BCE classification loss weight")
    parser.add_argument("--aaindex-csv", type=Path, default=None, help="Path to AAindex CSV")
    parser.add_argument("--base-dir", type=Path, default=Path(BASE_DIR_PATH), help="Base simulation directory")
    parser.add_argument("--topo-root", type=Path, default=None, help="Optional explicit topology root directory")
    parser.add_argument("--traj-root", type=Path, default=None, help="Optional explicit trajectory root directory")
    parser.add_argument("--prefix-template", type=str, default="sim_{folder_name}", help="Trajectory filename template")
    parser.add_argument("--label-threshold", type=float, default=DEFAULT_THRESHOLD, help="Hemolysis % binary cutoff")
    parser.add_argument("--require-has-xtc", action="store_true", help="Skip rows where has_xtc is False")
    parser.add_argument("--output-dir", type=Path, default=Path("hemolytic_multitask_out"), help="Output directory")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Shared feature cache directory")
    parser.add_argument("--reuse-features", action="store_true", help="Reuse cached features if present")
    parser.add_argument("--max-residues", type=int, default=50, help="Max peptide residues for 1D CNN tensor")
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE, help="Trajectory frame stride")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation split fraction")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience")
    parser.add_argument("--tune-threshold", action="store_true", help="Tune binary cutoff on validation split")
    parser.add_argument("--seed", type=int, default=50, help="Random seed")
    args = parser.parse_args()

    if args.feature_mode in {"aaindex", "both"} and args.aaindex_csv is None:
        parser.error("--aaindex-csv is required when --feature-mode is 'aaindex' or 'both'")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_root = args.cache_dir if args.cache_dir is not None else (args.output_dir / "extractions")
    cache_root.mkdir(parents=True, exist_ok=True)

    run_output_dir = (
        args.output_dir / f"{args.chirality}_mode-{args.feature_mode}_task-{args.task_mode}_{args.seed}"
    )
    run_output_dir.mkdir(parents=True, exist_ok=True)

    if args.checkpoint is not None:
        ckpt_path = args.checkpoint
        if args.eval_chirality is None:
            parser.error("--eval-chirality must be specified when providing --checkpoint")
    else:
        df_train, seq_train = load_or_extract_for_chirality(
            chirality=args.chirality,
            index_path=args.index,
            feature_mode=args.feature_mode,
            base_dir=args.base_dir,
            cache_root=cache_root,
            run_output_dir=run_output_dir,
            topo_root_override=args.topo_root,
            traj_root_override=args.traj_root,
            aaindex_csv=args.aaindex_csv,
            prefix_template=args.prefix_template,
            label_threshold=args.label_threshold,
            max_residues=args.max_residues,
            stride=args.stride,
            require_has_xtc=args.require_has_xtc,
            require_labels=True,
            reuse_features=args.reuse_features,
        )

        used_peptides_txt = (
            run_output_dir / f"used_peptides_{args.chirality}_{args.feature_mode}.txt"
        )
        used_lines = ["peptide_id\tsequence\tchirality\tfolder_name\themolysis_pct\themolytic_label"]
        for _, r in df_train.iterrows():
            pid_val = str(r.get("peptide_id", "")).strip()
            seq_val = str(r.get("group_id", "")).strip()
            chir_val = str(r.get("chirality", args.chirality)).strip()
            folder_val = str(r.get("folder_name", "")).strip()
            pct_raw = r.get("hemolysis_pct_num", np.nan)
            pct_str = "NA" if pd.isna(pct_raw) else f"{float(pct_raw):g}%"
            label_val = str(r.get("hemolytic_label", "")).strip()
            used_lines.append(
                f"{pid_val}\t{seq_val}\t{chir_val}\t{folder_val}\t{pct_str}\t{label_val}"
            )
        used_peptides_txt.write_text("\n".join(used_lines) + "\n")
        print(f"Saved {len(df_train)} used training peptide entries to {used_peptides_txt}", flush=True)

        ckpt_path = train_hybrid_model(
            df=df_train,
            seq_tensors=seq_train,
            output_dir=run_output_dir,
            train_chirality=args.chirality,
            feature_mode=args.feature_mode,
            task_mode=args.task_mode,
            reg_loss_weight=args.reg_loss_weight,
            cls_loss_weight=args.cls_loss_weight,
            label_threshold=args.label_threshold,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            val_size=args.val_size,
            patience=args.patience,
            tune_threshold=args.tune_threshold,
            seed=args.seed,
        )

    if args.eval_chirality is not None:
        df_eval, seq_eval = load_or_extract_for_chirality(
            chirality=args.eval_chirality,
            index_path=args.index,
            feature_mode=args.feature_mode,
            base_dir=args.base_dir,
            cache_root=cache_root,
            run_output_dir=run_output_dir,
            topo_root_override=args.topo_root,
            traj_root_override=args.traj_root,
            aaindex_csv=args.aaindex_csv,
            prefix_template=args.prefix_template,
            label_threshold=args.label_threshold,
            max_residues=args.max_residues,
            stride=args.stride,
            require_has_xtc=args.require_has_xtc,
            require_labels=False,
            reuse_features=args.reuse_features,
        )
        eval_csv = run_output_dir / f"predictions_on_{args.eval_chirality}_{args.feature_mode}.csv"
        eval_report = (
            run_output_dir / f"cross_eval_metrics_on_{args.eval_chirality}_{args.feature_mode}.txt"
        )
        evaluate_or_predict_dataset(
            df=df_eval,
            seq_tensors=seq_eval,
            checkpoint_path=ckpt_path,
            output_csv=eval_csv,
            report_txt=eval_report,
        )


if __name__ == "__main__":
    main()
