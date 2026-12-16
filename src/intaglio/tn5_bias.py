"""Exact self-calibrating leave-one-chromosome-out Tn5 cleavage bias & per-cell fragment-GC tilt."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ._native import get_native_lib
from .fragments import ChromatinDataset


_BASE_LUT = np.full(256, -1, dtype=np.int8)
for _c, _v in [(b"A", 0), (b"a", 0), (b"C", 1), (b"c", 1), (b"G", 2), (b"g", 2), (b"T", 3), (b"t", 3)]:
    _BASE_LUT[_c[0]] = _v


@dataclass
class Tn5BiasModel:
    """Leave-one-chromosome-out block-conditioned palindromic Tn5 cleavage bias model."""
    k_core: int
    block_bp: int
    chroms: List[str]
    # Per-chromosome raw counts (enables exact O(1) leave-one-chromosome-out subtraction!)
    obs_kmer_chr: Dict[str, np.ndarray]     # chrom -> (4^k,)
    bg_kmer_chr: Dict[str, np.ndarray]      # chrom -> (4^k,)
    obs_dinuc_chr: Dict[str, np.ndarray]    # chrom -> (20, 16)
    bg_dinuc_chr: Dict[str, np.ndarray]     # chrom -> (20, 16)
    obs_kmer_tot: np.ndarray                # (4^k,)
    bg_kmer_tot: np.ndarray                 # (4^k,)
    obs_dinuc_tot: np.ndarray               # (20, 16)
    bg_dinuc_tot: np.ndarray                # (20, 16)
    eb_prior_pseudo: float                  # Empirical-Bayes Stein shrinkage pseudocount (selected by CV)
    dinuc_weight: float                     # Empirical blend weight for 21-bp flanking dinuc model [0, 1]
    shift_L: int                            # Auto-detected cut shift (0 for 10x, +4 for unshifted BAM)
    shift_R: int                            # Auto-detected cut shift (0 for 10x, -5 for unshifted BAM)
    _loco_cache: Dict[str, Tuple[np.ndarray, np.ndarray]]

    def get_loco_log_tables(self, holdout_chrom: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return (log_kmer_table [4^k], log_dinuc_table [20, 16]) excluding holdout_chrom."""
        key = holdout_chrom or "__ALL__"
        if key in self._loco_cache:
            return self._loco_cache[key]

        if holdout_chrom is not None and holdout_chrom in self.obs_kmer_chr and len(self.obs_kmer_chr) > 1:
            ok = np.maximum(0.0, self.obs_kmer_tot - self.obs_kmer_chr[holdout_chrom])
            bk = np.maximum(0.0, self.bg_kmer_tot - self.bg_kmer_chr[holdout_chrom])
            od = np.maximum(0.0, self.obs_dinuc_tot - self.obs_dinuc_chr[holdout_chrom])
            bd = np.maximum(0.0, self.bg_dinuc_tot - self.bg_dinuc_chr[holdout_chrom])
        else:
            ok, bk = self.obs_kmer_tot, self.bg_kmer_tot
            od, bd = self.obs_dinuc_tot, self.bg_dinuc_tot

        # Normalize global rates and apply Empirical-Bayes Gamma-Poisson shrinkage toward 1.0
        rate_k = (ok.sum() + 1e-12) / (bk.sum() + 1e-12)
        exp_k = bk * rate_k
        alpha_k = self.eb_prior_pseudo
        # Posterior mean of relative cleavage propensity b_k = (ok + alpha) / (exp_k + alpha)
        log_kmer = np.log((ok + alpha_k) / (exp_k + alpha_k))
        # Center to zero mean under background
        w_bg = bk / (bk.sum() + 1e-12)
        log_kmer -= float(np.sum(w_bg * log_kmer))

        # 21-bp flanking dinucleotide residual (exclude central k_core positions to avoid double counting!)
        half_k = self.k_core // 2
        # Positions in 20 dinucs: p=0 is (-10,-9), ..., p=9 is (-1,0), p=10 is (0,+1), ..., p=19 is (+9,+10)
        rate_d = (od.sum(axis=1, keepdims=True) + 1e-12) / (bd.sum(axis=1, keepdims=True) + 1e-12)
        exp_d = bd * rate_d
        alpha_d = 10.0
        log_dinuc = np.log((od + alpha_d) / (exp_d + alpha_d))
        # Zero out central dinucs already modeled exactly by central k-mer
        c_lo = 10 - half_k
        c_hi = 10 + half_k
        log_dinuc[c_lo:c_hi, :] = 0.0
        # Subtract per-position weighted mean
        wd = bd / (bd.sum(axis=1, keepdims=True) + 1e-12)
        log_dinuc -= np.sum(wd * log_dinuc, axis=1, keepdims=True)
        log_dinuc *= self.dinuc_weight

        res = (log_kmer.astype(np.float32), log_dinuc.astype(np.float32))
        self._loco_cache[key] = res
        return res

    def score_sequence_windows(
        self,
        seq_bytes: bytes,
        centers: np.ndarray,
        half_window: int,
        holdout_chrom: Optional[str] = None,
    ) -> np.ndarray:
        """Compute exact leave-one-chr-out Tn5 cleavage propensity b(x) over [c - R, c + R] for all sites."""
        log_kmer, log_dinuc = self.get_loco_log_tables(holdout_chrom)
        seq_arr = _BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)]
        seq_len = seq_arr.size
        n_sites = len(centers)
        win_len = 2 * half_window + 1
        out = np.ones((n_sites, win_len), dtype=np.float32)

        half_k = self.k_core // 2
        pad = 10
        ext_len = win_len + 2 * pad
        # Vectorized gather of sequence slices [n_sites, win_len + 20]
        offsets = np.arange(-half_window - pad, half_window + pad + 1, dtype=np.int64)
        pos = centers[:, None].astype(np.int64) + offsets[None, :]
        in_bounds = (pos >= 0) & (pos < seq_len)
        pos_clip = np.clip(pos, 0, max(seq_len - 1, 0))
        bases = np.where(in_bounds, seq_arr[pos_clip], -1)  # (n_sites, ext_len)

        # Central k-mer code at every window offset d in [0, win_len)
        # Window position d corresponds to column (d + pad) in `bases`
        kcode = np.zeros((n_sites, win_len), dtype=np.int32)
        valid_k = np.ones((n_sites, win_len), dtype=bool)
        for j in range(self.k_core):
            col0 = pad - half_k + j
            b = bases[:, col0:col0 + win_len]
            valid_k &= (b >= 0)
            kcode = (kcode << 2) | np.maximum(b, 0)
        log_b = np.where(valid_k, log_kmer[kcode], 0.0).astype(np.float32)

        # Add flanking 21-bp dinucleotide contributions
        if self.dinuc_weight > 0.0:
            for p in range(20):
                if np.all(log_dinuc[p] == 0.0):
                    continue
                b0 = bases[:, p:p + win_len]
                b1 = bases[:, p + 1:p + 1 + win_len]
                vd = (b0 >= 0) & (b1 >= 0)
                dn = (np.maximum(b0, 0) << 2) | np.maximum(b1, 0)
                log_b += np.where(vd, log_dinuc[p][dn], 0.0)

        # Clip extreme numerical log-propensity only at +/- 6 (~400x) and exponentiate
        np.exp(np.clip(log_b, -6.0, 6.0), out=out)
        return out


def _detect_tn5_cut_shifts(
    dataset: ChromatinDataset,
    fa,
) -> Tuple[int, int]:
    """Auto-detect exact Tn5 cut-site convention: (0, 0) for pre-shifted 10x fragments vs (+4, -5) for raw BAM.

    Measures the empirical 9-bp central Tn5 homodimer palindrome KL divergence [-4..+4] above local flanking
    base composition [-8,-7,+7,+8]. Zero user flag, zero guesswork!
    """
    best_shift = (0, 0)
    best_kl = -1.0
    for cid, cname in enumerate(dataset.chroms):
        sfile = Path(dataset.shard_dir) / f"chr_{cid}.bin"
        if not sfile.exists() or sfile.stat().st_size == 0 or cname not in fa:
            continue
        frags = np.fromfile(sfile, dtype=np.int32).reshape(-1, 3)
        if frags.shape[0] < 200:
            continue
        clen = int(dataset.chrom_lengths[cname])
        seq_b = _BASE_LUT[np.frombuffer(str(fa[cname][:clen]).encode("ascii"), dtype=np.uint8)]
        # Sample up to 100k fragments deterministically for <0.1s auto-detection
        step = max(1, frags.shape[0] // 100000)
        f_sub = frags[::step]
        for sL, sR in ((0, 0), (0, -1), (4, -5)):
            cuts = np.concatenate([f_sub[:, 0] + sL, f_sub[:, 1] + sR])
            cuts = cuts[(cuts >= 12) & (cuts < clen - 12)]
            if cuts.size < 200:
                continue
            pos = cuts[:, None] + np.arange(-8, 9)[None, :]
            B = seq_b[pos]
            fl = B[:, [0, 1, 15, 16]]
            fl_v = fl[fl >= 0]
            if fl_v.size < 100:
                continue
            bg = np.bincount(fl_v, minlength=4).astype(np.float64) + 1.0
            bg /= bg.sum()
            # Central 9-bp Tn5 homodimer footprint [-4..+4] corresponds to columns 4..12
            kl_center = 0.0
            for j in range(4, 13):
                col = B[:, j]
                col = col[col >= 0]
                if col.size > 0:
                    p = (np.bincount(col, minlength=4).astype(np.float64) + 1.0) / (col.size + 4.0)
                    kl_center += float(np.sum(p * np.log2(p / bg)))
            if kl_center > best_kl:
                best_kl = kl_center
                best_shift = (sL, sR)
        break
    return best_shift


def fit_tn5_bias_model(
    dataset: ChromatinDataset,
    fasta_path: Optional[str | Path] = None,
    k_candidates: Tuple[int, ...] = (6, 8),
) -> Tn5BiasModel:
    """Fit leave-one-chromosome-out block-conditioned palindromic Tn5 bias model with CV-selected k & shrinkage."""
    lib = get_native_lib()
    fa_path = fasta_path or dataset.fasta_path
    if lib is None or dataset.shard_dir is None or fa_path is None:
        raise ValueError("fit_tn5_bias_model requires fragment shards, FASTA path, and native core.")

    import pyfaidx
    fa = pyfaidx.Fasta(str(fa_path))
    block_bp = int(dataset.physics.nuc_repeat_bp)
    shift_L, shift_R = _detect_tn5_cut_shifts(dataset, fa)

    # First evaluate k_candidates on cross-chromosome held-out Poisson deviance to pick k* & alpha* cleanly!
    # For speed, accumulate k=6 and k=8 in parallel across chromosomes (k=8 subsumes k=6 marginal!).
    k_max = max(k_candidates)
    n_kmax = 1 << (2 * k_max)
    obs_k_chr: Dict[str, np.ndarray] = {}
    bg_k_chr: Dict[str, np.ndarray] = {}
    obs_d_chr: Dict[str, np.ndarray] = {}
    bg_d_chr: Dict[str, np.ndarray] = {}

    for cid, cname in enumerate(dataset.chroms):
        sfile = Path(dataset.shard_dir) / f"chr_{cid}.bin"
        if not sfile.exists() or sfile.stat().st_size == 0 or cname not in fa:
            continue
        raw = np.fromfile(sfile, dtype=np.int32)
        if raw.size == 0:
            continue
        frags = raw.reshape(-1, 3)
        clen = int(dataset.chrom_lengths[cname])
        seq_bytes = str(fa[cname][:clen]).encode("ascii")
        seq_arr = np.frombuffer(seq_bytes, dtype=np.uint8)

        ok = np.zeros(n_kmax, dtype=np.float64)
        bk = np.zeros(n_kmax, dtype=np.float64)
        od = np.zeros(320, dtype=np.float64)
        bd = np.zeros(320, dtype=np.float64)

        lib.intaglio_count_tn5_bias_chrom(
            frags.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int64(frags.shape[0]),
            seq_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int64(seq_arr.size),
            ctypes.c_int32(block_bp),
            ctypes.c_int32(k_max),
            ctypes.c_int32(shift_L),
            ctypes.c_int32(shift_R),
            ok.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            od.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        obs_k_chr[cname] = ok
        bg_k_chr[cname] = bk
        obs_d_chr[cname] = od.reshape(20, 16)
        bg_d_chr[cname] = bd.reshape(20, 16)

    if not obs_k_chr:
        raise RuntimeError("No chromosomes produced valid Tn5 bias counts.")

    chroms_fit = list(obs_k_chr.keys())
    ok_tot = sum(obs_k_chr.values())
    bk_tot = sum(bg_k_chr.values())
    od_tot = sum(obs_d_chr.values())
    bd_tot = sum(bg_d_chr.values())

    # Marginalize 8-mer -> 6-mer cleanly (strip 1 outer base on each side!) for zero-cost CV comparison
    def marginalize_8_to_6(arr8: np.ndarray) -> np.ndarray:
        # 8-mer bits: [b0 (2b)][central 6-mer (12b)][b7 (2b)]
        return arr8.reshape(4, 4096, 4).sum(axis=(0, 2))

    # Cross-chromosome held-out conditional log-likelihood selection of (k*, alpha*)
    best_ll = -1e30
    best_k = k_max
    best_alpha = 5.0
    cv_chroms = chroms_fit[: min(4, len(chroms_fit))] if len(chroms_fit) > 1 else chroms_fit

    idx_max = np.arange(1 << (2 * k_max), dtype=np.int32)
    core6_of_8 = (idx_max >> 2) & 0xFFF if k_max == 8 else idx_max
    for k_cand in k_candidates:
        if k_cand == k_max:
            ok_c_map = obs_k_chr
            bk_c_map = bg_k_chr
            ok_t = ok_tot
            bk_t = bk_tot
        elif k_cand == 6 and k_max == 8:
            ok_c_map = {c: marginalize_8_to_6(obs_k_chr[c]) for c in chroms_fit}
            bk_c_map = {c: marginalize_8_to_6(bg_k_chr[c]) for c in chroms_fit}
            ok_t = marginalize_8_to_6(ok_tot)
            bk_t = marginalize_8_to_6(bk_tot)
        else:
            continue

        for alpha in (1.0, 3.0, 10.0, 30.0, 100.0):
            ll = 0.0
            for c in cv_chroms:
                if len(chroms_fit) > 1:
                    ok_tr = np.maximum(0.0, ok_t - ok_c_map[c])
                    bk_tr = np.maximum(0.0, bk_t - bk_c_map[c])
                else:
                    ok_tr, bk_tr = ok_t, bk_t
                rate = (ok_tr.sum() + 1e-12) / (bk_tr.sum() + 1e-12)
                b_hat = (ok_tr + alpha) / (bk_tr * rate + alpha)
                # Score EVERY k_cand on IDENTICAL k_max-mer categories for valid cross-k likelihood comparison
                b_eval = b_hat[core6_of_8] if (k_cand == 6 and k_max == 8) else b_hat
                ok_te = obs_k_chr[c]
                bk_te = bg_k_chr[c]
                denom = float(np.sum(bk_te * b_eval)) + 1e-12
                p_te = (bk_te * b_eval) / denom
                m = ok_te > 0
                ll += float(np.sum(ok_te[m] * np.log(np.maximum(p_te[m], 1e-15))))
            if ll > best_ll:
                best_ll = ll
                best_k = k_cand
                best_alpha = alpha

    if best_k == 6 and k_max == 8:
        obs_k_chr = {c: marginalize_8_to_6(obs_k_chr[c]) for c in chroms_fit}
        bg_k_chr = {c: marginalize_8_to_6(bg_k_chr[c]) for c in chroms_fit}
        ok_tot = marginalize_8_to_6(ok_tot)
        bk_tot = marginalize_8_to_6(bk_tot)

    # Held-out chromosome cross-validation for flanking dinucleotide blend weight
    best_dw, best_dll = 0.0, -1e30
    for dw_cand in (0.0, 0.25, 0.5, 0.75, 1.0):
        dll = 0.0
        for c in cv_chroms:
            if len(chroms_fit) > 1:
                od_tr = np.maximum(0.0, od_tot - obs_d_chr[c])
                bd_tr = np.maximum(0.0, bd_tot - bg_d_chr[c])
            else:
                od_tr, bd_tr = od_tot, bd_tot
            rate_d = (od_tr.sum(axis=1, keepdims=True) + 1e-12) / (bd_tr.sum(axis=1, keepdims=True) + 1e-12)
            ld_tr = np.log((od_tr + 10.0) / (bd_tr * rate_d + 10.0))
            hk = best_k // 2
            ld_tr[max(0, 10 - hk) : min(20, 10 + hk), :] = 0.0
            pred_d = bg_d_chr[c] * np.exp(dw_cand * ld_tr)
            pred_d /= np.maximum(pred_d.sum(axis=1, keepdims=True), 1e-12)
            m = obs_d_chr[c] > 0
            dll += float(np.sum(obs_d_chr[c][m] * np.log(np.maximum(pred_d[m], 1e-15))))
        if dll > best_dll:
            best_dll = dll
            best_dw = dw_cand
    dinuc_weight = float(best_dw)

    return Tn5BiasModel(
        k_core=best_k,
        block_bp=block_bp,
        chroms=chroms_fit,
        obs_kmer_chr=obs_k_chr,
        bg_kmer_chr=bg_k_chr,
        obs_dinuc_chr=obs_d_chr,
        bg_dinuc_chr=bg_d_chr,
        obs_kmer_tot=ok_tot,
        bg_kmer_tot=bk_tot,
        obs_dinuc_tot=od_tot,
        bg_dinuc_tot=bd_tot,
        eb_prior_pseudo=best_alpha,
        dinuc_weight=dinuc_weight,
        shift_L=shift_L,
        shift_R=shift_R,
        _loco_cache={},
    )


GC_BINS = 16


def _stieltjes_deg2_basis(
    gc: np.ndarray,
    weights: np.ndarray,
    clip_bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, Tuple[float, ...]]:
    """Construct exact weight-orthonormal Stieltjes degree-3 polynomials [Q1(g), Q2(g), Q3(g)] with Cov_w(Q) = I_3.

    Exact Gram-Schmidt orthogonalization wrt empirical background GC mass guarantees condition number == 1.000
    (zero collinearity blowup!), while [q01, q99] clamping prevents 0%-GC NNN bins from overflowing exp(eta.Q).
    """
    g = np.asarray(gc, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w_sum = float(w.sum())
    if g.size == 0 or w_sum <= 0.0:
        return np.zeros((g.size, 3), dtype=np.float64), (0.0, 1.0, 0.5, 1.0, 0.25, 0.0, 1.0, 0.125, 0.0, 0.0, 1.0)
    wn = w / w_sum
    if clip_bounds is None:
        pos = g[w > 0]
        if pos.size >= 10:
            g_lo, g_hi = float(np.percentile(pos, 1.0)), float(np.percentile(pos, 99.0))
        else:
            g_lo, g_hi = float(g.min()), float(g.max())
    else:
        g_lo, g_hi = clip_bounds
    gc_c = np.clip(g, g_lo, g_hi)

    mu1 = float(wn @ gc_c)
    r1 = gc_c - mu1
    s1 = float(np.sqrt(max(float(wn @ (r1 * r1)), 1e-12)))
    q1 = r1 / s1 if s1 > 1e-5 else np.zeros_like(r1)

    g2 = gc_c * gc_c
    c20 = float(wn @ g2)
    c21 = float(wn @ (g2 * q1))
    r2 = g2 - c20 - c21 * q1
    s2 = float(np.sqrt(max(float(wn @ (r2 * r2)), 1e-12)))
    q2 = r2 / s2 if s2 > 1e-5 else np.zeros_like(r2)

    g3 = g2 * gc_c
    c30 = float(wn @ g3)
    c31 = float(wn @ (g3 * q1))
    c32 = float(wn @ (g3 * q2))
    r3 = g3 - c30 - c31 * q1 - c32 * q2
    s3 = float(np.sqrt(max(float(wn @ (r3 * r3)), 1e-12)))
    q3 = r3 / s3 if s3 > 1e-5 else np.zeros_like(r3)

    return np.column_stack([q1, q2, q3]), (g_lo, g_hi, mu1, s1, c20, c21, s2, c30, c31, c32, s3)


def _eval_stieltjes_deg2(gc: np.ndarray, params: Tuple[float, ...]) -> np.ndarray:
    """Evaluate frozen Stieltjes degree-3 orthonormal polynomials on any GC array (bit-exact zero drift!)."""
    g_lo, g_hi, mu1, s1, c20, c21, s2, c30, c31, c32, s3 = params
    gc_c = np.clip(np.asarray(gc, dtype=np.float64), g_lo, g_hi)
    q1 = (gc_c - mu1) / s1 if s1 > 1e-5 else np.zeros_like(gc_c)
    g2 = gc_c * gc_c
    q2 = (g2 - c20 - c21 * q1) / s2 if s2 > 1e-5 else np.zeros_like(gc_c)
    q3 = (g2 * gc_c - c30 - c31 * q1 - c32 * q2) / s3 if s3 > 1e-5 else np.zeros_like(gc_c)
    return np.column_stack([q1, q2, q3])


def _build_gc_partition(
    leaf_gc: np.ndarray,
    leaf_mass: np.ndarray,
    n_bins: int = GC_BINS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, ...]]:
    """Build strictly-non-negative partition-of-unity GC bins with EXACT Stieltjes degree-3 moments."""
    gc = np.asarray(leaf_gc, dtype=np.float64)
    w = np.maximum(np.asarray(leaf_mass, dtype=np.float64), 0.0)
    Q, params = _stieltjes_deg2_basis(gc, w)

    if gc.size == 0 or float(np.std(gc)) < 1e-4 or params[3] <= 1e-5:
        bin_id = np.zeros(gc.size, dtype=np.int32)
        hist_w = np.ones(1, dtype=np.float64)
        return bin_id, hist_w, np.zeros((1, 3), dtype=np.float64), params

    g_lo, g_hi = params[0], params[1]
    gc_c = np.clip(gc, g_lo, g_hi)
    qs = np.unique(np.quantile(gc_c, np.linspace(0.0, 1.0, n_bins + 1)))
    if qs.size <= 2:
        bin_id = np.zeros(gc.size, dtype=np.int32)
        B = 1
    else:
        bin_id = np.clip(np.digitize(gc_c, qs[1:-1]), 0, qs.size - 2).astype(np.int32)
        B = int(qs.size - 1)

    mass_b = np.bincount(bin_id, weights=w, minlength=B).astype(np.float64)
    cnt_b = np.bincount(bin_id, minlength=B).astype(np.float64)
    tot = float(mass_b.sum())
    hist_w = mass_b / tot if tot > 0 else (cnt_b / max(float(cnt_b.sum()), 1.0))

    hist_Q = np.zeros((B, 3), dtype=np.float64)
    for k in range(3):
        num = np.bincount(bin_id, weights=w * Q[:, k], minlength=B)
        num_u = np.bincount(bin_id, weights=Q[:, k], minlength=B)
        hist_Q[:, k] = np.where(mass_b > 0, num / np.maximum(mass_b, 1e-12), num_u / np.maximum(cnt_b, 1.0))

    return bin_id, hist_w, hist_Q, params


def _solve_exp_family_gc_mle(
    cell_mean_Q: np.ndarray,
    n_bg: np.ndarray,
    hist_w: np.ndarray,
    hist_Q: np.ndarray,
    apply_js_shrinkage: bool = True,
    n_newton: int = 10,
) -> np.ndarray:
    """Exact strictly-convex 3D Newton-Raphson MLE for Stieltjes orthonormal GC tilt eta in R^3."""
    n_cells = cell_mean_Q.shape[0]
    B = hist_w.size
    D = hist_Q.shape[1]
    if n_cells == 0 or B <= 1 or float(hist_w.sum()) <= 0.0:
        return np.zeros((n_cells, D), dtype=np.float64)

    hw = hist_w / float(hist_w.sum())
    mu0 = hw @ hist_Q
    Q0c = hist_Q - mu0[None, :]
    Cov0 = (Q0c.T * hw) @ Q0c
    if float(np.trace(Cov0)) < 1e-5:
        return np.zeros((n_cells, D), dtype=np.float64)
    Cov0_inv = np.linalg.inv(Cov0 + 1e-6 * np.eye(D))

    if apply_js_shrinkage:
        delta0 = cell_mean_Q - mu0[None, :]
        wald_quad = n_bg * np.sum((delta0 @ Cov0_inv) * delta0, axis=1)
        shrink = (n_bg / (n_bg + float(D))) * np.maximum(0.0, 1.0 - float(D) / np.maximum(wald_quad, 1e-12))
    else:
        shrink = np.where(n_bg > 0.0, 1.0, 0.0)

    eta = np.zeros((n_cells, D), dtype=np.float64)
    active = np.flatnonzero(shrink > 1e-6)
    if active.size == 0:
        return eta

    chunk = 8192
    log_hw = np.log(np.maximum(hw, 1e-15))
    eye_d = np.eye(D)
    for s0 in range(0, active.size, chunk):
        idx_c = active[s0 : s0 + chunk]
        target = cell_mean_Q[idx_c]
        reg_s = (0.5 / np.maximum(n_bg[idx_c], 20.0)) if apply_js_shrinkage else np.full(idx_c.size, 1e-8)
        reg = reg_s[:, None, None] * eye_d[None, :, :]
        et = np.zeros((idx_c.size, D), dtype=np.float64)
        for _ in range(n_newton):
            logits = log_hw[None, :] + et @ hist_Q.T
            logits -= logits.max(axis=1, keepdims=True)
            w = np.exp(logits)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-15)
            mu = w @ hist_Q
            grad = target - mu - reg_s[:, None] * et
            EP2 = np.einsum("cb,bi,bj->cij", w, hist_Q, hist_Q)
            H = EP2 - mu[:, :, None] * mu[:, None, :] + reg + 1e-6 * eye_d[None, :, :]
            step = np.linalg.solve(H, grad[:, :, None]).squeeze(-1)
            step_norm = np.linalg.norm(step, axis=1, keepdims=True)
            step = np.where(step_norm > 1.5, step * (1.5 / np.maximum(step_norm, 1e-12)), step)
            et = np.clip(et + step, -3.0, 3.0)
            if float(np.max(np.abs(step))) < 1e-6:
                break
        eta[idx_c] = et * shrink[idx_c, None]

    return eta


def eval_gc_bin_tilts(eta: np.ndarray, hist_Q: np.ndarray) -> np.ndarray:
    """Evaluate strictly-positive exp(eta . Q_b) on partition-of-unity GC bins."""
    log_h = np.asarray(eta, dtype=np.float64) @ np.asarray(hist_Q, dtype=np.float64).T
    log_h -= log_h.max(axis=1, keepdims=True)
    return np.exp(log_h).astype(np.float32)


def fit_cell_gc_tilts(
    dataset: ChromatinDataset,
    use_huber_background: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, ...]]:
    """Fit exact per-cell Empirical-Bayes Stieltjes orthonormal degree-3 GC tilts eta_i in R^3."""
    n_cells = dataset.X_leaf.shape[0]
    gc = dataset.leaf_gc.astype(np.float64)
    col_tot = np.asarray(dataset.X_leaf.sum(axis=0)).ravel().astype(np.float64)

    if use_huber_background and col_tot.size > 0:
        pos = col_tot[col_tot > 0]
        med = float(np.median(pos)) if pos.size > 0 else 1.0
        bg_leaf_w = np.minimum(col_tot, med) / np.maximum(col_tot, 1.0)
    else:
        bg_leaf_w = np.ones_like(col_tot)

    bg_mass = col_tot * bg_leaf_w
    bin_id, hist_w, hist_Q, st_params = _build_gc_partition(gc, bg_mass, n_bins=GC_BINS)

    if hist_w.size <= 1 or float(bg_mass.sum()) <= 0.0:
        eta = np.zeros((n_cells, 3), dtype=np.float64)
    else:
        Q = _eval_stieltjes_deg2(gc, st_params)
        X_bg = dataset.X_leaf.multiply(bg_leaf_w.astype(np.float32))
        n_bg = np.asarray(X_bg.sum(axis=1)).ravel().astype(np.float64)
        cell_Q = np.asarray(X_bg @ Q, dtype=np.float64)
        cell_mean = cell_Q / np.maximum(n_bg[:, None], 1.0)
        eta = _solve_exp_family_gc_mle(cell_mean, n_bg, hist_w, hist_Q, apply_js_shrinkage=True)

    h_bins = eval_gc_bin_tilts(eta, hist_Q)
    return eta.astype(np.float32), h_bins.astype(np.float32), bin_id, hist_Q, st_params
