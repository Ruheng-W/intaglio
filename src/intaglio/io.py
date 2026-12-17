"""I/O utilities: JASPAR/MEME PWM parsing with exact DP genome-GC thresholds and universal chrom.sizes."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class MotifPWM:
    motif_id: str
    tf_name: str
    prob: np.ndarray        # (W, 4) probabilities [A, C, G, T]
    log_odds: np.ndarray    # (W, 4) log2(prob / bg)
    ic: np.ndarray          # (W,) per-base information content in bits [0, 2]
    max_score: float        # maximum possible PWM log-odds sum
    threshold: float        # DP-quantized scan threshold (p <= 1e-4 where reachable)


def compute_exact_pwm_threshold(
    log_odds: np.ndarray,
    bg_probs: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    pvalue: float = 1e-4,
    granularity: float = 0.01,
) -> float:
    """Compute DP-quantized (0.01-bit conservative ceiling) PWM threshold with P_{H0}(score >= t) <= pvalue (or consensus for ultra-short motifs).

    Under arbitrary genome base composition `bg_probs = (pA, pC, pG, pT)`, eliminates both
    Gaussian-approximation p-value errors on short motifs and AT-vs-GC site-density distortion.
    """
    lo = np.asarray(log_odds, dtype=np.float64)
    bg = np.asarray(bg_probs, dtype=np.float64)
    bg = bg / max(float(bg.sum()), 1e-12)
    W = lo.shape[0]
    if W == 0:
        return 0.0

    # Quantize log-odds onto integer grid of spacing `granularity` bits (exact discrete convolution)
    # Conservative ceiling quantization ensures quantized_score >= true_score, so P(true >= thr) <= pvalue
    # whenever the motif consensus itself has null probability <= pvalue (else falls back to consensus).
    q_mat = np.ceil(lo / granularity).astype(np.int64)
    min_per_pos = q_mat.min(axis=1)
    q_shifted = q_mat - min_per_pos[:, None]
    min_sum = int(min_per_pos.sum())
    max_span = int(q_shifted.max(axis=1).sum())

    dp = np.zeros(max_span + 1, dtype=np.float64)
    dp[0] = 1.0
    cur_max = 0
    for j in range(W):
        qs = q_shifted[j]
        step_max = int(qs.max())
        nxt = np.zeros(cur_max + step_max + 1, dtype=np.float64)
        src = dp[: cur_max + 1]
        for b in range(4):
            pb = float(bg[b])
            if pb > 0.0:
                off = int(qs[b])
                nxt[off : off + cur_max + 1] += pb * src
        dp[: cur_max + step_max + 1] = nxt
        cur_max += step_max

    # Exact upper survival function P(score >= s) from right to left
    sf = np.cumsum(dp[::-1])[::-1]
    # Smallest integer bin k whose tail probability <= pvalue
    ok = np.flatnonzero(sf <= pvalue)
    if ok.size > 0:
        k_thr = int(ok[0])
    else:
        # Ultra-short motif where even max score has p > pvalue: require consensus match
        k_thr = max_span
    thresh = (min_sum + k_thr) * granularity
    max_s = float(lo.max(axis=1).sum())
    return float(min(thresh, max_s - 1e-5))


def recalibrate_motifs_for_gc(
    motifs: Sequence[MotifPWM],
    gc_fraction: float,
    pvalue: float = 1e-4,
) -> List[MotifPWM]:
    """Recompute PWM log-odds and exact DP scan thresholds under empirical genome GC fraction."""
    gc = float(np.clip(gc_fraction, 0.05, 0.95))
    bg = (0.5 * (1.0 - gc), 0.5 * gc, 0.5 * gc, 0.5 * (1.0 - gc))
    bg_arr = np.asarray(bg, dtype=np.float64)[None, :]
    out: List[MotifPWM] = []
    for m in motifs:
        P = np.asarray(m.prob, dtype=np.float64)
        lo = np.log2(np.maximum(P, 1e-9) / bg_arr)
        max_s = float(lo.max(axis=1).sum())
        thr = compute_exact_pwm_threshold(lo, bg_probs=bg, pvalue=pvalue)
        out.append(
            MotifPWM(
                motif_id=m.motif_id,
                tf_name=m.tf_name,
                prob=m.prob,
                log_odds=lo.astype(np.float32),
                ic=m.ic,
                max_score=max_s,
                threshold=thr,
            )
        )
    return out


def parse_meme_motifs(
    meme_path: str | Path,
    tf_filter: Optional[set[str]] = None,
    bg_prob: float | Tuple[float, float, float, float] = 0.25,
    pseudocount: float = 0.01,
    pvalue: float = 1e-4,
) -> List[MotifPWM]:
    """Parse JASPAR / MEME format motifs with exact DP score thresholds."""
    if isinstance(bg_prob, (tuple, list, np.ndarray)):
        bg_tuple = tuple(float(x) for x in bg_prob)
    else:
        bg_tuple = (float(bg_prob),) * 4
    bg_arr = np.asarray(bg_tuple, dtype=np.float64)
    bg_arr /= max(float(bg_arr.sum()), 1e-12)
    bg_tuple = (float(bg_arr[0]), float(bg_arr[1]), float(bg_arr[2]), float(bg_arr[3]))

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
                lo = np.log2(P / bg_arr[None, :])
                ic = np.maximum(0.0, 2.0 + np.sum(P * np.log2(P), axis=1))
                max_s = float(lo.max(axis=1).sum())
                thresh = compute_exact_pwm_threshold(lo, bg_probs=bg_tuple, pvalue=pvalue)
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


_NON_CANONICAL_RE = re.compile(
    r"(?:^chrM$|^chrMT$|^MT$|^M$|^chrEBV$|^EBV$|^NC_012920|^NC_005089|^NC_024511|^NC_001328|_random$|_alt$|_fix$|^chrUn|^Un_|^GL\d|^KI\d|^JH\d|^KZ\d|^NW_)",
    re.IGNORECASE,
)


def load_chrom_sizes(path: str | Path, canonical_only: bool = True) -> Dict[str, int]:
    """Load chrom.sizes supporting UCSC (chr1), Ensembl (1), NCBI (NC_*), fly (2L), worm (I), and plant (Chr1) names."""
    all_out: Dict[str, int] = {}
    canon_out: Dict[str, int] = {}
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                parts = s.split()
            if len(parts) < 2:
                continue
            c, L = parts[0], int(parts[1])
            all_out[c] = L
            if not _NON_CANONICAL_RE.search(c):
                canon_out[c] = L
    if not canonical_only:
        return all_out
    return canon_out if canon_out else all_out


def load_tss_table(path: str | Path) -> pd.DataFrame:
    """Load GENCODE/Ensembl TSS table (chrom, tss, gene_start, gene_end, strand, gene_name)."""
    return pd.read_csv(path, sep="\t")
