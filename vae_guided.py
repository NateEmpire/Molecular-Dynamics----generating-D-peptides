#!/usr/bin/env python3
"""
Classifier-Guided D-Enantiomer Peptide Generator (`vae_guided.py`).

Role in Pipeline (Sections 3.5 & 4.2):
    Repurposes a trained `HemolyticHybridNet` checkpoint (`hybrid_classifier.py`) directly
    as a stereochemically constrained generative objective to discover novel, low-hemolysis
    D-enantiomer antimicrobial peptide candidates:
    1. Builds a comprehensive exclusion set (`collect_already_simulated_sequences`) from
       `simulated_peptide_index.txt`, cached MDAnalysis CSVs, and existing `tleap_system.pdb`
       structures across `results_D`, `d_sim_results`, `inputs`, and `sim_results` so no
       previously simulated sequence is ever re-proposed.
    2. Initializes search from low-hemolysis templates (`hemolysis_pct <= 10.0%`), prioritizing
       existing D-enantiomers.
    3. Executes continuous gradient relaxation (`gradient_relax_d_sequences`) over the
       20 amino-acid channels via temperature-annealed Gumbel-Softmax (`tau: 1.2 -> 0.35`)
       with D-chirality locked ON (`chirality_is_d = 1.0`, channel 20 = `1.0 - P(GLY)`).
    4. Runs a 25-generation classifier-guided evolutionary beam search (`evolutionary_d_search`)
       using stochastic substitutions, insertions, and deletions, exporting the top-K novel
       candidates to `novel_D_candidates_index.txt` (with IDs starting at `20000`) for
       3D structure realization in `getting_D_files.py` and MD verification in `simulation.py`.
"""

import argparse
from pathlib import Path
import random
import re
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hybrid_classifier import (  # noqa: E402
    AA1_TO_IDX,
    AA3_TO_IDX,
    BASE_DIR_PATH,
    DEFAULT_THRESHOLD,
    HemolyticHybridNet,
    NUM_AA,
    RESIDUE_CHANNELS,
    parse_hemolysis_pct,
    score_generated_sequences,
    set_seed,
)

AA_ALPHABET = list(AA1_TO_IDX.keys())
IDX_TO_AA1 = {v: k for k, v in AA1_TO_IDX.items()}
VALID_AA_SET = set(AA_ALPHABET)


def normalize_sequence_key(raw_seq: str, max_len: int = 50) -> str:
    """
    Canonicalizes a peptide sequence into an uppercase 20-AA string for deduplication.

    Strips trailing `'d'` or leading `'D-'`/`'d_'` stereochemical prefixes and truncates
    to `max_len`.

    Args:
        raw_seq (str): Raw peptide sequence string.
        max_len (int): Maximum sequence length to retain.

    Returns:
        str: Canonical uppercase 1-letter amino acid sequence.
    """
    s = str(raw_seq).strip()
    if not s or s.lower() == "nan":
        return ""
    if len(s) > 1 and s[-1].lower() == "d" and s[:-1].isalpha():
        s = s[:-1]
    s = re.sub(r"^[dD][-_]?", "", s)
    cleaned = "".join(ch for ch in s.upper() if ch in VALID_AA_SET)
    return cleaned[:max_len]


def extract_sequence_from_pdb(pdb_path: Path, max_len: int = 50) -> str:
    """
    Extracts the canonical 1-letter amino acid sequence from an Amber `tleap_system.pdb` file.

    Handles both standard 3-letter residue names (`ALA`) and explicit D-prefixed PDB
    residue names (`DALA`), skipping terminal `ACE`/`NME` caps and solvent/ions.

    Args:
        pdb_path (Path): Path to `tleap_system.pdb`.
        max_len (int): Maximum number of residues to extract.

    Returns:
        str: Canonical 1-letter amino acid sequence, or empty string on read failure.
    """
    seen_res: list[tuple[str, int, str]] = []
    seen_keys: set[tuple[str, int]] = set()
    try:
        with pdb_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.startswith("ATOM  "):
                    continue
                resname = line[17:20].strip().upper()
                chain = line[21:22]
                resseq_str = line[22:26].strip()
                if not resseq_str:
                    continue
                key = (chain, int(resseq_str))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                seen_res.append((chain, int(resseq_str), resname))
    except OSError:
        return ""

    aa_chars = []
    for _, _, raw_res in seen_res:
        res = raw_res[1:] if (len(raw_res) == 4 and raw_res.startswith("D")) else raw_res
        if res in AA3_TO_IDX:
            aa_chars.append(IDX_TO_AA1[AA3_TO_IDX[res]])
    return "".join(aa_chars)[:max_len]


def collect_already_simulated_sequences(
    source_path: Path,
    base_dir: Path,
    cache_dir: Path | None = None,
    extra_csvs: list[Path] | None = None,
    max_len: int = 50,
) -> set[str]:
    """
    Aggregates all canonical peptide sequences across input indices, cached MDAnalysis
    feature tables, extra reference CSVs, and `tleap_system.pdb` files in simulation
    directories to enforce novelty of generated D-candidates. --> guessing already known ones is a good sign though hehe 

    Args:
        source_path (Path): Primary index or CSV file path.
        base_dir (Path): Root simulation directory containing `results_D`, `d_sim_results`,
            `inputs`, and `sim_results`.
        cache_dir (Path | None): Optional directory containing cached `mdanalysis_features_*.csv`.
        extra_csvs (list[Path] | None): Optional additional CSV/index files to exclude.
        max_len (int): Maximum sequence length for canonical keys.

    Returns:
        set[str]: Set of canonical uppercase amino acid sequences to exclude.
    """
    simulated: set[str] = set()

    def _ingest_table(path: Path) -> None:
        if not path.is_file():
            return
        try:
            if path.suffix.lower() == ".csv":
                df = pd.read_csv(path, low_memory=False)
            else:
                df = pd.read_csv(path, sep=r"\s+", comment="#", engine="python")
            df.columns = [str(c).strip() for c in df.columns]
            col_map = {c.lower(): c for c in df.columns}
            seq_col = next(
                (col_map[k] for k in ("peptide sequence", "sequence", "seq", "group_id") if k in col_map),
                None,
            )
            if seq_col is None:
                return
            for val in df[seq_col].dropna():
                norm = normalize_sequence_key(str(val), max_len=max_len)
                if len(norm) >= 3:
                    simulated.add(norm)
        except Exception:
            pass

    _ingest_table(source_path)

    if cache_dir is not None and cache_dir.is_dir():
        for csv_file in cache_dir.rglob("mdanalysis_features_*.csv"):
            _ingest_table(csv_file)

    if extra_csvs:
        for csv_path in extra_csvs:
            _ingest_table(csv_path)

    for sub in ("results_D", "d_sim_results", "inputs", "sim_results"):
        root = base_dir / sub
        if not root.is_dir():
            continue
        for pdb_file in root.glob("*/tleap_system.pdb"):
            seq = extract_sequence_from_pdb(pdb_file, max_len=max_len)
            if len(seq) >= 3:
                simulated.add(seq)

    return simulated


def load_seed_peptides(
    source_path: Path,
    max_len: int = 50,
    min_gen_len: int = 6,
    max_gen_len: int = 25,
    max_low_hemo_pct: float = 10.0,
) -> list[str]:
    """
    Extracts low-hemolysis seed sequences (`hemolysis_pct <= max_low_hemo_pct`) within
    `[min_gen_len, max_gen_len]`, prioritizing existing D-enantiomer entries.

    Args:
        source_path (Path): Input CSV or TSV index file.
        max_len (int): Maximum sequence truncation length.
        min_gen_len (int): Minimum allowed seed peptide length.
        max_gen_len (int): Maximum allowed seed peptide length.
        max_low_hemo_pct (float): Upper hemolysis % cutoff for low-toxicity templates.

    Returns:
        list[str]: Ordered list of unique seed peptide sequences.
    """
    if source_path.suffix.lower() == ".csv":
        df = pd.read_csv(source_path, low_memory=False)
    else:
        df = pd.read_csv(source_path, sep=r"\s+", comment="#", engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    col_map = {c.lower(): c for c in df.columns}

    seq_col = next(
        (col_map[k] for k in ("peptide sequence", "sequence", "seq", "group_id") if k in col_map),
        None,
    )
    if not seq_col:
        raise ValueError(f"Could not find sequence column in {source_path}")

    hemo_col = next(
        (col_map[k] for k in ("hemolysis percentage", "hemolysis", "hemolysis_pct") if k in col_map),
        None,
    )
    chir_col = next(
        (col_map[k] for k in ("chirality", "enantiomer") if k in col_map),
        None,
    )

    d_seeds, l_seeds, fallback = [], [], []
    seen = set()

    for _, row in df.iterrows():
        seq = normalize_sequence_key(row[seq_col], max_len=max_len)
        if not (min_gen_len <= len(seq) <= max_gen_len) or seq in seen:
            continue
        seen.add(seq)
        fallback.append(seq)

        raw_c = str(row[chir_col]).strip().upper() if chir_col and pd.notna(row[chir_col]) else "L"
        is_d = raw_c == "D"

        if hemo_col is not None:
            pct = parse_hemolysis_pct(row[hemo_col])
            if np.isfinite(pct) and pct <= max_low_hemo_pct:
                if is_d:
                    d_seeds.append(seq)
                else:
                    l_seeds.append(seq)

    seeds = d_seeds + l_seeds
    return seeds if seeds else fallback[:40]


def mutate_sequence(
    seq: str,
    rng: random.Random,
    min_len: int,
    max_len: int,
    num_edits: int = 1,
) -> str:
    """
    Applies stochastic point substitutions (75%), insertions (12.5%), or deletions (12.5%)
    to a candidate sequence while respecting `[min_len, max_len]` bounds.

    Args:
        seq (str): Parent 1-letter amino acid sequence.
        rng (random.Random): Seeded random number generator.
        min_len (int): Minimum permitted peptide length.
        max_len (int): Maximum permitted peptide length.
        num_edits (int): Number of sequential mutation operations to apply.

    Returns:
        str: Mutated child 1-letter amino acid sequence.
    """
    chars = list(seq)
    for _ in range(num_edits):
        if not chars:
            chars = [rng.choice(AA_ALPHABET)]
            continue
        op = rng.choices(["sub", "ins", "del"], weights=[0.75, 0.125, 0.125], k=1)[0]
        if op == "sub":
            idx = rng.randrange(len(chars))
            choices = [aa for aa in AA_ALPHABET if aa != chars[idx]]
            chars[idx] = rng.choice(choices)
        elif op == "ins" and len(chars) < max_len:
            idx = rng.randint(0, len(chars))
            chars.insert(idx, rng.choice(AA_ALPHABET))
        elif op == "del" and len(chars) > min_len:
            idx = rng.randrange(len(chars))
            chars.pop(idx)
    return "".join(chars)


def gradient_relax_d_sequences(
    checkpoint_path: Path,
    seed_sequences: list[str],
    num_restarts: int = 32,
    steps: int = 80,
    lr: float = 0.15,
    max_residues: int = 50,
    min_gen_len: int = 6,
    max_gen_len: int = 25,
    device: torch.device | None = None,
) -> list[str]:
    """
    Performs differentiable gradient-based sequence relaxation directly through a frozen
    `HemolyticHybridNet` checkpoint using temperature-annealed Gumbel-Softmax.

    Optimizes continuous amino-acid preference logits across the 20 residue channels
    while locking D-chirality ON (`chirality_is_d = 1.0` and per-residue channel 20 =
    `1.0 - P(GLY)`) to minimize `cls_logit + 0.05 * pred_pct - 0.05 * H(P)`.

    Args:
        checkpoint_path (Path): Path to trained `HemolyticHybridNet` `.pt` checkpoint.
        seed_sequences (list[str]): Low-hemolysis template sequences used to initialize logits.
        num_restarts (int): Number of parallel sequence trajectories optimized.
        steps (int): Number of Adam gradient optimization steps.
        lr (float): Adam learning rate on continuous amino-acid logits.
        max_residues (int): Fixed sequence length dimension for Conv1d tensor.
        min_gen_len (int): Minimum generated sequence length.
        max_gen_len (int): Maximum generated sequence length.
        device (torch.device | None): Target PyTorch device.

    Returns:
        list[str]: Discretized `argmax` D-enantiomer candidate sequences.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_mode = ckpt["feature_mode"]
    if ckpt_mode not in {"md", "both"}:
        return []

    feature_cols: list[str] = ckpt["feature_columns"]
    scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
    scaler_scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
    safe_scale = np.where(np.abs(scaler_scale) > 1e-12, scaler_scale, 1.0)

    model = HemolyticHybridNet(
        num_tabular_features=len(feature_cols),
        seq_channels=RESIDUE_CHANNELS,
        use_conv_branch=True,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Lock tabular D-chirality indicator ON
    raw_tab = np.zeros((num_restarts, len(feature_cols)), dtype=np.float32)
    if "chirality_is_d" in feature_cols:
        raw_tab[:, feature_cols.index("chirality_is_d")] = 1.0
    x_tab = torch.tensor(
        np.nan_to_num((raw_tab - scaler_mean) / safe_scale, nan=0.0),
        dtype=torch.float32,
        device=device,
    )

    lengths = [
        int(np.clip(len(seed_sequences[i % len(seed_sequences)]), min_gen_len, max_gen_len))
        for i in range(num_restarts)
    ]

    aa_logits = torch.randn((num_restarts, NUM_AA, max_residues), device=device) * 0.25
    for i in range(num_restarts):
        seed_seq = seed_sequences[i % len(seed_sequences)][: lengths[i]]
        for pos, ch in enumerate(seed_seq):
            if ch in AA1_TO_IDX:
                aa_logits[i, AA1_TO_IDX[ch], pos] += 2.5
    aa_logits.requires_grad_(True)

    optimizer = torch.optim.Adam([aa_logits], lr=lr)
    gly_idx = AA1_TO_IDX["G"]

    for step in range(steps):
        optimizer.zero_grad()
        tau = max(0.35, 1.2 * (1.0 - step / max(1, steps)))
        aa_probs = F.gumbel_softmax(aa_logits, tau=tau, hard=False, dim=1)

        seq_tensor = torch.zeros((num_restarts, RESIDUE_CHANNELS, max_residues), device=device)
        for i, L in enumerate(lengths):
            seq_tensor[i, :NUM_AA, :L] = aa_probs[i, :, :L]
            # Channel 20: D-chirality indicator (1.0 for every non-Gly residue)
            seq_tensor[i, NUM_AA + 0, :L] = 1.0 - aa_probs[i, gly_idx, :L]

        pred_pct, cls_logit = model(x_tab, seq_tensor)
        entropy = -(aa_probs * torch.log(aa_probs.clamp_min(1e-8))).sum(dim=1).mean()
        loss = cls_logit.mean() + 0.05 * pred_pct.mean() - 0.05 * entropy
        loss.backward()
        optimizer.step()

    generated: list[str] = []
    with torch.no_grad():
        best_aa = aa_logits.argmax(dim=1).cpu().numpy()
        for i, L in enumerate(lengths):
            seq = "".join(IDX_TO_AA1[int(best_aa[i, pos])] for pos in range(L))
            generated.append(seq)
    return generated


def evolutionary_d_search(
    checkpoint_path: Path,
    seed_sequences: list[str],
    excluded_sequences: set[str],
    aaindex_csv: Path | None = None,
    generations: int = 25,
    population_size: int = 128,
    elite_size: int = 32,
    min_gen_len: int = 6,
    max_gen_len: int = 25,
    max_residues: int = 50,
    seed: int = 109,
    device: torch.device | None = None,
) -> pd.DataFrame:
    """
    Runs a classifier-guided evolutionary beam search over D-enantiomer peptide space.

    Combines Gumbel-Softmax gradient proposals with iterative mutation and elite
    selection scored by `HemolyticHybridNet` in `chirality="D"` mode.

    Args:
        checkpoint_path (Path): Path to trained `HemolyticHybridNet` `.pt` checkpoint.
        seed_sequences (list[str]): Initial low-hemolysis seed backbones.
        excluded_sequences (set[str]): Canonical sequences already simulated (excluded from output).
        aaindex_csv (Path | None): Optional AAindex feature CSV for candidate scoring.
        generations (int): Number of evolutionary generations.
        population_size (int): Total candidate pool size per generation.
        elite_size (int): Number of top-ranked candidates retained each generation.
        min_gen_len (int): Minimum generated peptide length.
        max_gen_len (int): Maximum generated peptide length.
        max_residues (int): Fixed sequence length dimension for Conv1d tensor.
        seed (int): Random seed.
        device (torch.device | None): Target PyTorch device.

    Returns:
        pd.DataFrame: Novel unsimulated D-enantiomer candidates sorted by ascending
            `hemolysis_prob` and `pred_hemolysis_pct`.
    """
    rng = random.Random(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    grad_proposals = gradient_relax_d_sequences(
        checkpoint_path=checkpoint_path,
        seed_sequences=seed_sequences,
        num_restarts=min(32, max(8, population_size // 4)),
        max_residues=max_residues,
        min_gen_len=min_gen_len,
        max_gen_len=max_gen_len,
        device=device,
    )

    pool: list[str] = []
    seen_pool: set[str] = set()

    for s in grad_proposals + seed_sequences:
        norm = normalize_sequence_key(s, max_len=max_gen_len)
        if min_gen_len <= len(norm) <= max_gen_len and norm not in seen_pool:
            seen_pool.add(norm)
            pool.append(norm)

    while len(pool) < population_size:
        parent = rng.choice(seed_sequences)
        child = mutate_sequence(parent, rng, min_gen_len, max_gen_len, num_edits=rng.choice([1, 2]))
        if child not in seen_pool:
            seen_pool.add(child)
            pool.append(child)

    archive_records: dict[str, dict] = {}

    for gen in range(1, generations + 1):
        scored_df = score_generated_sequences(
            sequences=pool,
            checkpoint_path=checkpoint_path,
            chirality="D",
            aaindex_csv=aaindex_csv,
            max_residues=max_residues,
            device=device,
        )
        scored_df["fitness_score"] = (
            scored_df["hemolysis_prob"] + 0.01 * scored_df["pred_hemolysis_pct"]
        )
        scored_df = scored_df.sort_values(by="fitness_score", ascending=True).reset_index(drop=True)

        for _, r in scored_df.iterrows():
            seq = str(r["sequence"])
            if seq not in excluded_sequences and seq not in archive_records:
                archive_records[seq] = {
                    "discovered_gen": gen,
                    "sequence": seq,
                    "chirality": "D",
                    "pred_hemolysis_pct": float(r["pred_hemolysis_pct"]),
                    "hemolysis_prob": float(r["hemolysis_prob"]),
                    "pred_hemolytic": int(r["pred_hemolytic"]),
                    "fitness_score": float(r["fitness_score"]),
                }

        elites = scored_df["sequence"].head(elite_size).tolist()
        next_pool = list(elites)
        next_seen = set(next_pool)

        while len(next_pool) < population_size:
            parent = rng.choice(elites)
            n_edits = 1 if rng.random() < 0.7 else 2
            child = mutate_sequence(parent, rng, min_gen_len, max_gen_len, num_edits=n_edits)
            if child not in next_seen:
                next_seen.add(child)
                next_pool.append(child)

        pool = next_pool
        if gen == 1 or gen % 5 == 0 or gen == generations:
            best_row = scored_df.iloc[0]
            print(
                f"[Gen {gen:02d}/{generations:02d}] Novel unsimulated D-candidates: {len(archive_records)} | "
                f"Best pool seq={best_row['sequence']} (prob={best_row['hemolysis_prob']:.4f}, "
                f"pred_pct={best_row['pred_hemolysis_pct']:.2f}%)",
                flush=True,
            )

    if not archive_records:
        return pd.DataFrame(
            columns=[
                "discovered_gen",
                "sequence",
                "chirality",
                "pred_hemolysis_pct",
                "hemolysis_prob",
                "pred_hemolytic",
                "fitness_score",
            ]
        )

    out_df = pd.DataFrame(list(archive_records.values()))
    out_df = out_df.sort_values(
        by=["hemolysis_prob", "pred_hemolysis_pct"], ascending=[True, True]
    ).reset_index(drop=True)
    return out_df


def main() -> None:
    """
    Entry point that executes classifier-guided D-enantiomer discovery and exports
    `guided_novel_D_candidates.csv`, `top_guided_D_candidates.csv`, and
    `novel_D_candidates_index.txt` (compatible with `getting_D_files.py --index`).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(
        description="Classifier-Guided D-Enantiomer Peptide Generator (Conv1d + Linear Hybrid Scorer)"
    )
    parser.add_argument("--input", type=Path, required=True, help="simulated_peptide_index.txt or peptide CSV")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained hemolytic_hybrid_*.pt checkpoint")
    parser.add_argument("--aaindex-csv", type=Path, default=None, help="Path to Peptide_Amino_features.csv")
    parser.add_argument("--base-dir", type=Path, default=Path(BASE_DIR_PATH), help="Base simulation directory")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Cached MDAnalysis extraction directory")
    parser.add_argument(
        "--extra-simulated-files",
        nargs="*",
        type=Path,
        default=None,
        help="Additional CSV/index files of already-simulated peptides to exclude",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("guided_d_out"), help="Output directory")
    parser.add_argument("--seed", type=int, default=151, help="Random seed")
    parser.add_argument("--max-residues", type=int, default=50, help="Max sequence length for Conv1d tensor")
    parser.add_argument("--min-gen-len", type=int, default=6, help="Min generated peptide length")
    parser.add_argument("--max-gen-len", type=int, default=25, help="Max generated peptide length")
    parser.add_argument("--max-low-hemo-pct", type=float, default=DEFAULT_THRESHOLD, help="Hemolysis % cutoff for seeds")
    parser.add_argument("--generations", type=int, default=25, help="Number of evolutionary search generations")
    parser.add_argument("--population-size", type=int, default=128, help="Candidate population size per generation")
    parser.add_argument("--elite-size", type=int, default=32, help="Top candidates kept each generation")
    parser.add_argument("--top-k", type=int, default=50, help="Top novel D-candidates exported for simulation")
    parser.add_argument("--start-peptide-id", type=int, default=20000, help="Starting numeric peptide_id")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = args.output_dir / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exclude all already-simulated peptides across index, caches, and simulation folders
    excluded_sequences = collect_already_simulated_sequences(
        source_path=args.input,
        base_dir=args.base_dir,
        cache_dir=args.cache_dir,
        extra_csvs=args.extra_simulated_files,
        max_len=args.max_residues,
    )
    print(f"Excluding {len(excluded_sequences)} already-simulated sequences.", flush=True)

    # 2. Load low-hemolysis seed backbones
    seed_sequences = load_seed_peptides(
        source_path=args.input,
        max_len=args.max_residues,
        min_gen_len=args.min_gen_len,
        max_gen_len=args.max_gen_len,
        max_low_hemo_pct=args.max_low_hemo_pct,
    )
    print(f"Loaded {len(seed_sequences)} seed templates.", flush=True)

    # 3. Run classifier-guided search with D-chirality locked ON
    candidates_df = evolutionary_d_search(
        checkpoint_path=args.checkpoint,
        seed_sequences=seed_sequences,
        excluded_sequences=excluded_sequences,
        aaindex_csv=args.aaindex_csv,
        generations=args.generations,
        population_size=args.population_size,
        elite_size=args.elite_size,
        min_gen_len=args.min_gen_len,
        max_gen_len=args.max_gen_len,
        max_residues=args.max_residues,
        seed=args.seed,
        device=device,
    )

    if len(candidates_df) > 0:
        candidates_df.insert(
            0,
            "peptide_id",
            [str(args.start_peptide_id + i) for i in range(len(candidates_df))],
        )

    candidates_df.to_csv(run_dir / "guided_novel_D_candidates.csv", index=False)
    top_df = candidates_df.head(args.top_k).copy()
    top_df.to_csv(run_dir / "top_guided_D_candidates.csv", index=False)

    # Export index directly taken by `getting_D_files.py --index`
    if len(top_df) > 0:
        tleap_index_df = pd.DataFrame({
            "peptide_id": top_df["peptide_id"],
            "sequence": top_df["sequence"],
            "chirality": "D",
            "replicate": 50,
            "pred_hemolysis_pct": top_df["pred_hemolysis_pct"],
            "hemolysis_prob": top_df["hemolysis_prob"],
        })
        tleap_index_df.to_csv(run_dir / "novel_D_candidates_index.txt", sep="\t", index=False)

    print(
        f"Saved {len(candidates_df)} unique unsimulated D-candidates to {run_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
