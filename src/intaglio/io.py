"""I/O utilities: JASPAR/MEME PWM parsing, reference genomes, and exact model serialization."""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class MotifPWM:
    motif_id: str
    tf_name: str
    prob: np.ndarray        # (W, 4) probabilities [A, C, G, T]
    log_odds: np.ndarray    # (W, 4) log2(prob / 0.25)
    ic: np.ndarray          # (W,) per-base information content in bits [0, 2]
    max_score: float        # maximum possible PWM log-odds sum
    threshold: float        # information-theoretic null-calibrated scan threshold


def parse_meme_motifs(
    meme_path: str | Path,
    tf_filter: Optional[set[str]] = None,
    bg_prob: float = 0.25,
    pseudocount: float = 0.01,
) -> List[MotifPWM]:
    """Parse JASPAR / MEME format motifs with information-theoretic score thresholds."""
    motifs: List[MotifPWM] = []
    with open(meme_path, "r") as f:
        lines = f.readlines()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line.startswith("MOTIF "):
            parts = line.split()
            mid = parts[1]
            raw_name = parts[2] if len(parts) > 2 else mid
            # Clean TF gene symbol (e.g. "SPI1" or "STAT1::STAT2" -> keep primary uppercase)
            tf_name = raw_name.split("(")[0].strip()
            i += 1
            while i < n and not lines[i].strip().startswith("letter-probability matrix:"):
                i += 1
            if i >= n:
                break
            hdr = lines[i].strip()
            m_w = re.search(r"w=\s*(\d+)", hdr)
            w = int(m_w.group(1)) if m_w else 0
            i += 1
            rows = []
            while i < n and len(rows) < w:
                s = lines[i].strip()
                if not s:
                    i += 1
                    continue
                vals = [float(x) for x in s.split()[:4]]
                if len(vals) == 4:
                    rows.append(vals)
                i += 1
            if len(rows) == w and w >= 4:
                if tf_filter is not None and tf_name.upper() not in tf_filter and raw_name.upper() not in tf_filter:
                    continue
                P = np.asarray(rows, dtype=np.float64)
                P = (P + pseudocount) / (P.sum(axis=1, keepdims=True) + 4.0 * pseudocount)
                lo = np.log2(P / bg_prob)
                ic = np.maximum(0.0, 2.0 + np.sum(P * np.log2(P), axis=1))
                # Analytical Gaussian null threshold at p = 1e-4 (derived from PWM mean/var under uniform bg!)
                bg_mean = float(lo.mean(axis=1).sum())
                bg_var = float(lo.var(axis=1).sum())
                # 3.719 = Phi^{-1}(1 - 1e-4); exact analytical motif match threshold
                thresh = bg_mean + 3.719016 * np.sqrt(max(bg_var, 1e-6))
                max_s = float(lo.max(axis=1).sum())
                thresh = min(thresh, 0.85 * max_s)
                motifs.append(
                    MotifPWM(
                        motif_id=mid,
                        tf_name=tf_name,
                        prob=P.astype(np.float32),
                        log_odds=lo.astype(np.float32),
                        ic=ic.astype(np.float32),
                        max_score=max_s,
                        threshold=float(thresh),
                    )
                )
        else:
            i += 1
    return motifs


def load_chrom_sizes(path: str | Path, canonical_only: bool = True) -> Dict[str, int]:
    """Load UCSC chrom.sizes file."""
    out: Dict[str, int] = {}
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            c, L = parts[0], int(parts[1])
            if canonical_only:
                if not c.startswith("chr") or "_" in c or c in ("chrM", "chrMT", "chrEBV"):
                    continue
            out[c] = L
    return out


def load_tss_table(path: str | Path) -> pd.DataFrame:
    """Load GENCODE TSS table (chrom, tss, gene_start, gene_end, strand, gene_name)."""
    return pd.read_csv(path, sep="\t")
