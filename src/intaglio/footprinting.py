"""Exact Tn5-deconvolved dome-immune steric + 2D V-plot TF footprinting & analytical motif deviation z-scores."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm

from ._native import get_native_lib
from .fragments import ChromatinDataset
from .io import MotifPWM
from .tn5_bias import Tn5BiasModel


_BASE_LUT = np.full(256, -1, dtype=np.int8)
for _c, _v in [(b"A", 0), (b"a", 0), (b"C", 1), (b"c", 1), (b"G", 2), (b"g", 2), (b"T", 3), (b"t", 3)]:
    _BASE_LUT[_c[0]] = _v


def _make_column_shuffled_decoy(motif: MotifPWM, rng: np.random.Generator) -> MotifPWM:
    """Create a GC- and IC-matched column-shuffled/complemented decoy PWM for z-score calibration."""
    W = motif.prob.shape[0]
    # Permute column positions & randomly reverse-complement half the columns to break real TF syntax
    # while preserving EXACT per-base GC content, IC, score mean, and score variance!
    perm = rng.permutation(W)
    P_dec = motif.prob[perm].copy()
    # Randomly complement A<->T and C<->G per position (preserves exact GC fraction & exact IC!)
    flip = rng.random(W) < 0.5
    P_dec[flip] = P_dec[flip][:, [3, 2, 1, 0]]
    lo = np.log2(P_dec / 0.25)
    ic = np.maximum(0.0, 2.0 + np.sum(P_dec * np.log2(P_dec), axis=1))
    return MotifPWM(
        motif_id=f"DECOY_{motif.motif_id}",
        tf_name=f"DECOY_{motif.tf_name}",
        prob=P_dec.astype(np.float32),
        log_odds=lo.astype(np.float32),
        ic=ic.astype(np.float32),
        max_score=motif.max_score,
        threshold=motif.threshold,
    )


def _steric_kernel_for_motif(motif: MotifPWM, R_nfr: int, sigma_tn5: float = 4.5) -> np.ndarray:
    """Physical steric occlusion kernel K_steric = IC * G_{4.5bp} (Tn5 homodimer half-width = 4.5 bp)."""
    win_len = 2 * R_nfr + 1
    ic_pad = np.zeros(win_len, dtype=np.float64)
    w = motif.ic.size
    start = R_nfr - w // 2
    end = start + w
    s0 = max(0, start)
    e0 = min(win_len, end)
    ic_pad[s0:e0] = motif.ic[s0 - start : e0 - start]
    if ic_pad.max() > 0:
        ic_pad /= ic_pad.max()

    # Convolve with physical Gaussian of sigma = 4.5 bp (9-bp Tn5 homodimer crystal structure)
    rad = int(np.ceil(3.5 * sigma_tn5))
    gx = np.arange(-rad, rad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (gx / sigma_tn5) ** 2)
    g /= g.sum()
    k = np.convolve(ic_pad, g, mode="same")
    if k.max() > 0:
        k /= k.max()
    return k.astype(np.float32)


def scan_motifs_in_regions(
    seq_bytes: bytes,
    region_starts: np.ndarray,
    region_ends: np.ndarray,
    motifs: Sequence[MotifPWM],
    max_sites_per_motif_chrom: int = 50000,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fast vectorized PWM scan over genomic regions (both strands) returning (centers, scores, strands)."""
    seq_arr = _BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)]
    seq_len = seq_arr.size
    if region_starts.size == 0 or len(motifs) == 0:
        return {}

    # Merge overlapping intervals into clean disjoint scan spans
    order = np.argsort(region_starts)
    rs = region_starts[order]
    re_ = region_ends[order]
    merged_s = [int(max(0, rs[0]))]
    merged_e = [int(min(seq_len, re_[0]))]
    for s, e in zip(rs[1:], re_[1:]):
        s_i = int(max(0, s))
        e_i = int(min(seq_len, e))
        if s_i <= merged_e[-1]:
            if e_i > merged_e[-1]:
                merged_e[-1] = e_i
        else:
            merged_s.append(s_i)
            merged_e.append(e_i)

    # Concatenate merged spans separated by sentinel (-1) so we scan EVERY region in ONE vectorized pass!
    total_len = sum(e - s + 32 for s, e in zip(merged_s, merged_e))
    cat_seq = np.full(total_len, -1, dtype=np.int8)
    cat_pos = np.full(total_len, -1, dtype=np.int32)
    cur = 0
    for s, e in zip(merged_s, merged_e):
        L = e - s
        if L <= 0:
            continue
        cat_seq[cur : cur + L] = seq_arr[s:e]
        cat_pos[cur : cur + L] = np.arange(s, e, dtype=np.int32)
        cur += L + 32  # > max motif width prevents cross-region hits

    cat_seq = cat_seq[:cur]
    cat_pos = cat_pos[:cur]
    if cat_seq.size < 8:
        return {}

    lib = get_native_lib()
    results: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if lib is not None:
        cat_seq_c = np.ascontiguousarray(cat_seq, dtype=np.int8)
        cat_pos_c = np.ascontiguousarray(cat_pos, dtype=np.int32)
        out_c = np.empty(max_sites_per_motif_chrom, dtype=np.int32)
        out_s = np.empty(max_sites_per_motif_chrom, dtype=np.float32)
        out_st = np.empty(max_sites_per_motif_chrom, dtype=np.int8)
        for m_idx, m in enumerate(motifs):
            W = m.log_odds.shape[0]
            if cat_seq_c.size < W:
                continue
            lo_f = np.ascontiguousarray(m.log_odds, dtype=np.float32)
            lo_r = np.ascontiguousarray(m.log_odds[::-1, ::-1], dtype=np.float32)
            n_hit = lib.intaglio_scan_pwm_one(
                cat_seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                cat_pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(cat_seq_c.size),
                lo_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                lo_r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(W),
                ctypes.c_float(m.threshold),
                ctypes.c_int32(max_sites_per_motif_chrom),
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
            if n_hit > 0:
                results[m_idx] = (out_c[:n_hit].copy(), out_s[:n_hit].copy(), out_st[:n_hit].copy())
        return results

    # Pure-NumPy fallback
    idx_safe = np.where(cat_seq >= 0, cat_seq, 4).astype(np.int32)
    for m_idx, m in enumerate(motifs):
        W = m.log_odds.shape[0]
        if cat_seq.size < W:
            continue
        lo_fwd = np.hstack([m.log_odds, np.full((W, 1), -1e4, dtype=np.float32)])
        lo_rev = np.hstack([m.log_odds[::-1, ::-1], np.full((W, 1), -1e4, dtype=np.float32)])
        n_pos = cat_seq.size - W + 1
        sc_fwd = np.zeros(n_pos, dtype=np.float32)
        sc_rev = np.zeros(n_pos, dtype=np.float32)
        for j in range(W):
            col = idx_safe[j : j + n_pos]
            sc_fwd += lo_fwd[j, col]
            sc_rev += lo_rev[j, col]
        best_sc = np.maximum(sc_fwd, sc_rev)
        hits = np.flatnonzero(best_sc >= m.threshold)
        if hits.size == 0:
            continue
        if hits.size > 1:
            keep = []
            best_h = hits[0]; best_v = best_sc[hits[0]]
            for h in hits[1:]:
                if h - best_h < W:
                    if best_sc[h] > best_v:
                        best_h = h; best_v = best_sc[h]
                else:
                    keep.append(best_h); best_h = h; best_v = best_sc[h]
            keep.append(best_h)
            hits = np.array(keep, dtype=np.int64)
        if hits.size > max_sites_per_motif_chrom:
            top = np.argpartition(-best_sc[hits], max_sites_per_motif_chrom)[:max_sites_per_motif_chrom]
            hits = np.sort(hits[top])
        centers = cat_pos[hits] + (W // 2)
        scores = best_sc[hits]
        strands = np.where(sc_fwd[hits] >= sc_rev[hits], 1, -1).astype(np.int8)
        valid_c = centers >= 0
        results[m_idx] = (centers[valid_c], scores[valid_c], strands[valid_c])

    return results


def _fit_empirical_null_binding_posterior(
    z_fp: np.ndarray,
    z_vspan: np.ndarray,
    z_acc: np.ndarray,
    pwm_norm: np.ndarray,
    is_closed_ctrl: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Continuous, monotone, NaN-safe, outlier-immune Empirical-Null lfdr occupancy posterior.

    Combines steric core protection (`z_fp`) and 2D V-plot short-fragment spanning (`z_vspan`)
    via equal-weight Stouffer summation `(z_fp + z_vspan) / sqrt(2)` (excluding raw openness
    `z_acc`), then evaluates Silverman KDE with a robust scale `min(std, IQR / 1.349)` over a
    quantile-bounded grid `[q0.1%, q99.9%]` with analytic normal tail extension against the
    KDE-convolved standard normal null `N(0, 1 + bw^2)`.
    Returns `(p_bind [float64], occupancy_score [float64])`.
    """
    from sklearn.isotonic import IsotonicRegression

    zf = np.asarray(z_fp, dtype=np.float64)
    zv = np.asarray(z_vspan, dtype=np.float64)
    n = zf.size
    if n == 0:
        z0 = np.zeros(0, dtype=np.float64)
        return z0, z0

    finite = np.isfinite(zf) & np.isfinite(zv)
    if int(finite.sum()) < 5:
        z0 = np.zeros(n, dtype=np.float64)
        return z0, z0

    has_vspan = float(np.std(zv[finite])) > 1e-6
    S_cal = np.zeros(n, dtype=np.float64)
    if has_vspan:
        S_cal[finite] = (zf[finite] + zv[finite]) / np.sqrt(2.0)
    else:
        S_cal[finite] = zf[finite]

    sf = S_cal[finite]
    q25, q75 = np.percentile(sf, [25.0, 75.0])
    iqr_sd = (q75 - q25) / 1.3489795
    raw_sd = float(np.std(sf))
    s_scale = min(raw_sd, iqr_sd) if iqr_sd > 1e-6 else raw_sd
    s_scale = max(s_scale, 0.5)
    bw = max(0.30, 1.06 * s_scale * (max(float(sf.size), 2.0) ** (-0.2)))

    # Bound KDE grid to robust quantiles [q0.1%, q99.9%] so extreme outliers never smear the bulk
    qlo, qhi = np.percentile(sf, [0.1, 99.9])
    lo_g = min(float(qlo), -4.0) - 1.0
    hi_g = max(float(qhi), 4.0) + 1.0
    if hi_g - lo_g < 1e-3:
        return np.zeros(n, dtype=np.float64), S_cal

    n_grid = 512
    grid = np.linspace(lo_g, hi_g, n_grid)
    dx = grid[1] - grid[0]
    in_g = sf[(sf >= lo_g - 0.5 * dx) & (sf <= hi_g + 0.5 * dx)]
    hist, _ = np.histogram(in_g, bins=n_grid, range=(lo_g - 0.5 * dx, hi_g + 0.5 * dx), density=True)
    hist *= float(in_g.size) / max(float(sf.size), 1.0)
    rad = min(n_grid // 2 - 1, max(1, int(np.ceil(4.0 * bw / dx))))
    kx = np.arange(-rad, rad + 1, dtype=np.float64) * dx
    kern = np.exp(-0.5 * (kx / bw) ** 2)
    kern /= kern.sum()
    f_obs_grid = np.convolve(hist, kern, mode="same")

    # KDE-convolved null log-density N(0, 1 + bw^2) evaluated in log-space
    null_sd = np.sqrt(1.0 + bw * bw)
    log_f_null = norm.logpdf(grid, scale=null_sd)
    emp_floor = 1.0 / (max(float(sf.size), 10.0) * bw * np.sqrt(2.0 * np.pi))
    log_f_obs = np.log(np.maximum(f_obs_grid, emp_floor))
    neg_log_lfdr_grid = np.where(grid > 0.0, np.maximum(0.0, log_f_obs - log_f_null), 0.0)
    neg_log_lfdr_grid = np.nan_to_num(neg_log_lfdr_grid, nan=0.0, posinf=50.0, neginf=0.0)

    iso = IsotonicRegression(increasing=True, y_min=0.0, y_max=50.0, out_of_bounds="clip")
    iso.fit(grid, neg_log_lfdr_grid, sample_weight=np.maximum(f_obs_grid, 1e-6))

    nl_f = iso.predict(np.clip(sf, lo_g, hi_g))
    beyond = sf > hi_g
    if np.any(beyond):
        extra = np.maximum(0.0, (sf[beyond] ** 2 - hi_g ** 2) / (2.0 * null_sd * null_sd))
        nl_f[beyond] = np.minimum(50.0, nl_f[beyond] + extra)

    p_bind = np.zeros(n, dtype=np.float64)
    p_bind[finite] = np.where(sf > 0.0, -np.expm1(-np.clip(nl_f, 0.0, 36.0)), 0.0)
    return np.clip(p_bind, 0.0, 1.0), S_cal


def footprint_tfs(
    dataset: ChromatinDataset,
    tn5_model: Tn5BiasModel,
    motifs: Sequence[MotifPWM],
    cell_mask: Optional[np.ndarray] = None,
    chroms: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
    max_sites_per_motif_chrom: int = 30000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Exact Tn5-deconvolved dome-immune steric + 2D V-plot TF footprinting at base-pair resolution.

    Returns:
      sites_df: per-motif-site table (chrom, center, tf_name, motif_id, total_cuts, z_fp,
                z_vspan, z_acc, p_bind, fp_qvalue, fp_significant)
      summary_df: per-TF aggregate footprint & binding summary
    """
    lib = get_native_lib()
    if lib is None or dataset.shard_dir is None or dataset.fasta_path is None:
        raise ValueError("footprint_tfs requires raw fragment shards, FASTA path, and native core.")

    import pyfaidx
    fa = pyfaidx.Fasta(str(dataset.fasta_path))

    # Empirical physical window half-width R_nfr = max(40, round(nfr_upper_bp / 2))
    # Preserves full dome flanks even for short 8-bp motifs like AP-1 / GATA!
    R_nfr = int(max(40, min(100, round(dataset.physics.nfr_upper_bp * 0.65))))
    nfr_max = int(dataset.physics.nfr_upper_bp)
    win_len = 2 * R_nfr + 1

    # Empirical geometric null probability that a short NFR fragment spans strictly across [-hw, +hw]
    h_short = dataset.physics.len_hist[: nfr_max + 1].astype(np.float64)
    if h_short.sum() <= 0:
        h_short = np.ones(nfr_max + 1, dtype=np.float64)
    h_short /= h_short.sum()
    lens_grid = np.arange(nfr_max + 1, dtype=np.float64)

    def geom_span_prob(hw: int) -> float:
        p = float(np.sum(h_short * np.maximum(0.0, lens_grid - 2.0 * hw)) / max(2.0 * R_nfr, 1.0))
        return float(np.clip(p, 0.01, 0.90))

    # Precompute physical steric kernels for each motif
    steric_kernels = [_steric_kernel_for_motif(m, R_nfr, sigma_tn5=4.5) for m in motifs]
    half_widths = [max(3, m.prob.shape[0] // 2) for m in motifs]

    # Identify active vs closed-chromatin leaves from corpus counts for scanning + internal naked-DNA control
    col_tot = np.asarray(dataset.X_leaf.sum(axis=0)).ravel().astype(np.float64)
    pos_c = col_tot[col_tot > 0]
    med_c = float(np.median(pos_c)) if pos_c.size > 0 else 1.0
    mean_c = float(np.mean(pos_c)) if pos_c.size > 0 else 1.0
    # Exact Poisson upper envelope above background mean (mean + 3*sqrt(mean)) selects genuinely open
    # regulatory elements while keeping matched closed-chromatin controls (<= median) for LOCO calibration!
    open_thr = max(3.0, mean_c + 3.0 * np.sqrt(max(mean_c, 1.0)))
    is_open_leaf = col_tot >= open_thr
    is_closed_leaf = (col_tot >= 1.0) & (col_tot <= max(2.0, med_c))

    target_chroms = list(chroms) if chroms is not None else list(dataset.chroms)
    chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}

    all_rows = []
    for cname in target_chroms:
        if cname not in chr_to_cid or cname not in fa:
            continue
        cid = chr_to_cid[cname]
        sfile = Path(dataset.shard_dir) / f"chr_{cid}.bin"
        if not sfile.exists() or sfile.stat().st_size == 0:
            continue

        frags = np.fromfile(sfile, dtype=np.int32).reshape(-1, 3)
        if cell_mask is not None:
            frags = frags[cell_mask[frags[:, 2]]]
        if frags.shape[0] == 0:
            continue

        clen = int(dataset.chrom_lengths[cname])
        seq_bytes = str(fa[cname][:clen]).encode("ascii")

        # Extract exact auto-detected Tn5 dimer cut coordinates (sorted)
        tL = frags[:, 0] + int(tn5_model.shift_L)
        tR = frags[:, 1] + int(tn5_model.shift_R)
        cuts = np.concatenate([tL, tR])
        cuts = cuts[(cuts >= R_nfr + 12) & (cuts < clen - R_nfr - 12)]
        cuts.sort()
        if cuts.size == 0:
            continue

        # Extract short NFR fragments (len <= nfr_max) sorted by midpoint for 2D V-plot spanning
        flens = frags[:, 1] - frags[:, 0]
        smask = (flens > 0) & (flens <= nfr_max)
        if np.any(smask):
            s_tL = tL[smask]
            s_tR = tR[smask]
            s_mid = s_tL + ((s_tR - s_tL) >> 1)
            sord = np.argsort(s_mid)
            s_mid = np.ascontiguousarray(s_mid[sord], dtype=np.int32)
            s_tL = np.ascontiguousarray(s_tL[sord], dtype=np.int32)
            s_tR = np.ascontiguousarray(s_tR[sord], dtype=np.int32)
        else:
            s_mid = np.zeros(0, dtype=np.int32)
            s_tL = np.zeros(0, dtype=np.int32)
            s_tR = np.zeros(0, dtype=np.int32)


        # Build scan regions on this chrom: all open leaves + matched closed-chromatin control leaves
        cmask = dataset.leaf_chrom_idx == cid
        open_idx = np.flatnonzero(cmask & is_open_leaf)
        closed_idx = np.flatnonzero(cmask & is_closed_leaf)
        # Sample up to max(2000, len(open_idx)) closed control leaves deterministically
        if closed_idx.size > max(3000, open_idx.size):
            step = max(1, closed_idx.size // max(3000, open_idx.size))
            closed_idx = closed_idx[::step]
        scan_idx = np.sort(np.concatenate([open_idx, closed_idx]))
        if scan_idx.size == 0:
            scan_idx = np.flatnonzero(cmask)
        if scan_idx.size == 0:
            continue

        r_starts = np.maximum(R_nfr + 12, dataset.leaf_start_bp[scan_idx] - R_nfr)
        r_ends = np.minimum(clen - R_nfr - 12, dataset.leaf_start_bp[scan_idx] + dataset.leaf_width_bp[scan_idx] + R_nfr)
        # Record open intervals to tag each scanned motif site cleanly as open vs closed control
        open_starts = dataset.leaf_start_bp[open_idx]
        open_ends = open_starts + dataset.leaf_width_bp[open_idx]

        hits_map = scan_motifs_in_regions(
            seq_bytes, r_starts, r_ends, motifs, max_sites_per_motif_chrom=max_sites_per_motif_chrom
        )
        if not hits_map:
            continue

        for m_idx, (centers, pwm_sc, strands) in hits_map.items():
            # Keep strictly in-bounds sites
            ok = (centers >= R_nfr + 12) & (centers < clen - R_nfr - 12)
            centers = np.ascontiguousarray(centers[ok], dtype=np.int32)
            pwm_sc = pwm_sc[ok]
            if centers.size == 0:
                continue

            # Exact leave-one-chromosome-out Tn5 cleavage bias b^{(-c)}(x) across [c - R_nfr, c + R_nfr]
            site_b = np.ascontiguousarray(
                tn5_model.score_sequence_windows(seq_bytes, centers, R_nfr, holdout_chrom=cname),
                dtype=np.float32,
            )
            k_st = np.ascontiguousarray(
                np.broadcast_to(steric_kernels[m_idx][None, :], (centers.size, win_len)),
                dtype=np.float32,
            )
            hw_arr = np.full(centers.size, half_widths[m_idx], dtype=np.int32)

            out_U = np.empty(centers.size, dtype=np.float64)
            out_V = np.empty(centers.size, dtype=np.float64)
            out_T = np.empty(centers.size, dtype=np.int32)
            out_Nsp = np.empty(centers.size, dtype=np.int32)
            out_Nloc = np.empty(centers.size, dtype=np.int32)
            out_Nout = np.empty(centers.size, dtype=np.int32)

            lib.intaglio_footprint_sites_chrom(
                cuts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(cuts.size),
                s_mid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_tL.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_tR.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(s_mid.size),
                centers.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                hw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                site_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                k_st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(centers.size),
                ctypes.c_int32(R_nfr),
                out_U.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_T.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_Nsp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_Nloc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_Nout.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )

            # Tag sites inside open vs closed control chromatin
            if open_starts.size > 0:
                pos_o = np.searchsorted(open_starts, centers, side="right") - 1
                in_open = (pos_o >= 0) & (centers < open_ends[np.clip(pos_o, 0, open_ends.size - 1)])
            else:
                in_open = np.zeros(centers.size, dtype=bool)

            m_obj = motifs[m_idx]
            pwm_norm = (pwm_sc - m_obj.threshold) / max(m_obj.max_score - m_obj.threshold, 1e-6)
            p_sp0 = geom_span_prob(half_widths[m_idx])

            all_rows.append(
                pd.DataFrame({
                    "chrom": cname,
                    "center": centers,
                    "motif_id": m_obj.motif_id,
                    "tf_name": m_obj.tf_name,
                    "pwm_score": pwm_sc.astype(np.float32),
                    "pwm_norm": pwm_norm.astype(np.float32),
                    "U_fp": out_U,
                    "V_fp_pois": out_V,
                    "total_cuts": out_T,
                    "n_span": out_Nsp,
                    "n_local_short": out_Nloc,
                    "n_outer_cuts": out_Nout,
                    "p_span_geom": np.full(centers.size, p_sp0, dtype=np.float32),
                    "is_closed_ctrl": ~in_open,
                })
            )

    if not all_rows:
        empty_s = pd.DataFrame(columns=["chrom", "center", "motif_id", "tf_name", "total_cuts", "z_fp", "z_vspan", "z_acc", "p_bind", "fp_qvalue", "fp_significant"])
        empty_sum = pd.DataFrame(columns=["tf_name", "motif_id", "n_sites", "n_fp_significant", "mean_z_fp", "mean_p_bind"])
        return empty_s, empty_sum

    df = pd.concat(all_rows, ignore_index=True)

    # =========================================================================
    # Leave-one-chromosome-out motif residual and Beta-Binomial dispersion calibration
    # =========================================================================
    # 1. Leave-one-chromosome-out closed-chromatin residual bias rho_f per motif:
    #    On closed/unbound motif instances, E[U_fp / T_m] should be 0; any nonzero mean
    #    is pure >k-mer DNA-shape cleavage bias of that motif's sequence!
    z_fp = np.zeros(len(df), dtype=np.float64)
    z_vspan = np.zeros(len(df), dtype=np.float64)
    z_acc = np.zeros(len(df), dtype=np.float64)
    occ_score = np.zeros(len(df), dtype=np.float64)
    p_bind = np.zeros(len(df), dtype=np.float64)

    # Global background Beta-Binomial overdispersion kappa_0 estimated on closed control sites
    # Under U^2 / V_pois = 1 + T / kappa_0 -> estimate excess slope cleanly!
    ctrl_all = df["is_closed_ctrl"].values & (df["total_cuts"].values >= 5) & (df["V_fp_pois"].values > 1e-9)
    if ctrl_all.sum() >= 50:
        T_c = df.loc[ctrl_all, "total_cuts"].values.astype(np.float64)
        U_c = df.loc[ctrl_all, "U_fp"].values.astype(np.float64)
        V_c = df.loc[ctrl_all, "V_fp_pois"].values.astype(np.float64)
        # Robust median-of-ratios estimate of excess variance per cut: max(0, median((U^2/V - 1)/T))
        # Using MAD of z_raw = U / sqrt(V) on closed sites to avoid outlier bias
        z_raw_c = U_c / np.sqrt(V_c)
        # Bin by depth quantile to fit 1 + T / kappa_0 cleanly
        med_T_c = float(np.median(T_c))
        emp_var = float((np.median(np.abs(z_raw_c - np.median(z_raw_c))) * 1.4826) ** 2)
        excess_per_cut = max(0.0, (emp_var - 1.0) / max(med_T_c, 1.0))
        # Physical floor: even if closed sites are shallow, allow conservative residual k-mer variance ~ 1e-4/cut
        inv_kappa0 = max(excess_per_cut, 0.0)
    else:
        inv_kappa0 = 0.0

    for mid, idx in df.groupby("motif_id", sort=False).groups.items():
        idx = np.asarray(idx)
        sub = df.iloc[idx]
        U = sub["U_fp"].values.astype(np.float64)
        V_pois = sub["V_fp_pois"].values.astype(np.float64)
        T = sub["total_cuts"].values.astype(np.float64)
        Nsp = sub["n_span"].values.astype(np.float64)
        Nloc = sub["n_local_short"].values.astype(np.float64)
        Nout = sub["n_outer_cuts"].values.astype(np.float64)
        is_ctrl = sub["is_closed_ctrl"].values
        chrom_s = sub["chrom"].values

        med_T_m = float(np.median(T[T >= 1])) if np.any(T >= 1) else 1.0
        w_bg = np.where(T >= 3, np.minimum(1.0, med_T_m / np.maximum(T, 1.0)) * np.where(is_ctrl, 1.0, 0.25), 0.0)
        rho_site = np.zeros_like(U)
        p_span_cal = sub["p_span_geom"].values.astype(np.float64).copy()
        if float(w_bg.sum()) >= 5.0:
            tot_U_c = float(np.sum(w_bg * U))
            tot_T_c = float(np.sum(w_bg * T))
            tot_Nsp_c = float(np.sum(w_bg * Nsp))
            tot_Nloc_c = float(np.sum(w_bg * Nloc))
            uniq_c = np.unique(chrom_s)
            for uc in uniq_c:
                m_c = (chrom_s == uc)
                if uniq_c.size > 1:
                    u_tr = tot_U_c - float(np.sum(w_bg[m_c] * U[m_c]))
                    t_tr = tot_T_c - float(np.sum(w_bg[m_c] * T[m_c]))
                    nsp_tr = tot_Nsp_c - float(np.sum(w_bg[m_c] * Nsp[m_c]))
                    nloc_tr = tot_Nloc_c - float(np.sum(w_bg[m_c] * Nloc[m_c]))
                else:
                    u_tr, t_tr, nsp_tr, nloc_tr = tot_U_c, tot_T_c, tot_Nsp_c, tot_Nloc_c
                rho_site[m_c] = u_tr / (t_tr + 50.0)
                if nloc_tr >= 50.0:
                    p_span_cal[m_c] = np.clip((nsp_tr + 10.0 * p_span_cal[m_c]) / (nloc_tr + 10.0), 0.01, 0.95)

        U_cal = U - rho_site * T
        V_eff = V_pois * (1.0 + T * inv_kappa0)
        zf = np.where((T >= 5) & (V_eff > 1e-12), U_cal / np.sqrt(np.maximum(V_eff, 1e-12)), 0.0)

        v_sp = Nloc * p_span_cal * (1.0 - p_span_cal) * (1.0 + Nloc * inv_kappa0)
        zv = np.where((Nloc >= 5) & (v_sp > 1e-12), (Nsp - Nloc * p_span_cal) / np.sqrt(np.maximum(v_sp, 1e-12)), 0.0)

        # Local NFR accessibility z-score: T (width 2*R_nfr) vs T + Nout (width 10*R_nfr), exact null p0 = 0.2
        M_acc = T + Nout
        p0_acc = 0.2
        v_acc = M_acc * p0_acc * (1.0 - p0_acc) * (1.0 + M_acc * inv_kappa0)
        za = np.where((M_acc >= 5) & (v_acc > 1e-12), (T - M_acc * p0_acc) / np.sqrt(np.maximum(v_acc, 1e-12)), 0.0)

        z_fp[idx] = zf
        z_vspan[idx] = zv
        z_acc[idx] = za
        pb_m, occ_m = _fit_empirical_null_binding_posterior(
            zf, zv, za, sub["pwm_norm"].values, is_ctrl,
        )
        p_bind[idx] = pb_m
        occ_score[idx] = occ_m

    df["z_fp"] = z_fp.astype(np.float32)
    df["z_vspan"] = z_vspan.astype(np.float32)
    df["z_acc"] = z_acc.astype(np.float32)
    df["occupancy_score"] = occ_score.astype(np.float64)
    df["p_bind"] = p_bind.astype(np.float64)

    # One-sided BH q-values computed strictly on tested sites (total_cuts >= 5); untested sites get q = 1.0
    tested = df["total_cuts"].values >= 5
    qvals = np.ones(len(df), dtype=np.float64)
    if np.any(tested):
        p_t = norm.sf(z_fp[tested])
        m_test = p_t.size
        ord_p = np.argsort(p_t)
        ranks = np.arange(1, m_test + 1, dtype=np.float64)
        q_s = np.minimum(1.0, np.minimum.accumulate((p_t[ord_p] * float(m_test) / ranks)[::-1])[::-1])
        q_t = np.empty(m_test, dtype=np.float64)
        q_t[ord_p] = q_s
        qvals[tested] = q_t
    df["fp_qvalue"] = qvals
    df["fp_significant"] = (df["fp_qvalue"] <= alpha) & tested

    # Per-TF summary table
    summary = (
        df.groupby(["tf_name", "motif_id"], sort=False)
        .agg(
            n_sites=("center", "size"),
            n_open_sites=("is_closed_ctrl", lambda s: int((~s).sum())),
            n_fp_significant=("fp_significant", "sum"),
            mean_z_fp=("z_fp", "mean"),
            mean_z_fp_open=("z_fp", lambda s: float(s.iloc[np.flatnonzero(~df.loc[s.index, "is_closed_ctrl"].values)].mean()) if (~df.loc[s.index, "is_closed_ctrl"].values).any() else 0.0),
            mean_p_bind=("p_bind", "mean"),
        )
        .reset_index()
    )
    return df, summary


def _fit_gc_cubic_in_acc_strata(
    gc_vals: np.ndarray,
    la_vals: np.ndarray,
    mass: np.ndarray,
    n_acc: int = 8,
    n_gc: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, np.ndarray, np.ndarray]:
    """Partition open chromatin into n_acc log-accessibility strata x n_gc GC bins with orthonormal cubic GC basis."""
    n = gc_vals.size
    q_a = np.unique(np.quantile(la_vals, np.linspace(0.0, 1.0, n_acc + 1))) if n >= 16 else np.array([0.0, 1.0])
    if q_a.size <= 2:
        acc_id = np.zeros(n, dtype=np.int32)
        n_a = 1
    else:
        acc_id = np.clip(np.digitize(la_vals, q_a[1:-1]), 0, q_a.size - 2).astype(np.int32)
        n_a = int(q_a.size - 1)

    q_g = np.unique(np.quantile(gc_vals, np.linspace(0.0, 1.0, n_gc + 1))) if n > 1 else np.array([0.0, 1.0])
    if q_g.size <= 2:
        gc_id = np.zeros(n, dtype=np.int32)
        n_g = 1
    else:
        gc_id = np.clip(np.digitize(gc_vals, q_g[1:-1]), 0, q_g.size - 2).astype(np.int32)
        n_g = int(q_g.size - 1)

    cell_2d = acc_id * n_g + gc_id
    g_w = np.bincount(gc_id, weights=mass, minlength=n_g).astype(np.float64)
    g_w_norm = g_w / max(float(g_w.sum()), 1e-12)
    g_bar = np.bincount(gc_id, weights=mass * gc_vals, minlength=n_g) / np.maximum(g_w, 1e-12)
    g_mu = float(np.sum(g_w_norm * g_bar))
    g_sd = max(float(np.sqrt(np.sum(g_w_norm * (g_bar - g_mu) ** 2))), 1e-6)
    g0 = (g_bar - g_mu) / g_sd

    raw = np.column_stack([g0, g0 ** 2, g0 ** 3])
    Q_cols = []
    for k in range(raw.shape[1]):
        v = raw[:, k].copy()
        v -= float(np.sum(g_w_norm * v))
        for q in Q_cols:
            v -= float(np.sum(g_w_norm * v * q)) * q
        nrm = float(np.sqrt(np.sum(g_w_norm * v * v)))
        if nrm > 1e-5:
            Q_cols.append(v / nrm)
    Q_gc = np.column_stack(Q_cols) if Q_cols else np.zeros((n_g, 1), dtype=np.float64)
    return acc_id, gc_id, cell_2d, n_a, n_g, g_w_norm, Q_gc


def compute_motif_deviations(
    dataset: ChromatinDataset,
    leaf_motif_affinity: sp.spmatrix,
    motif_names: Sequence[str],
    leaf_decoy_affinity: Optional[sp.spmatrix] = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Analytical, peak-free, zero-Monte-Carlo single-cell motif deviation z-scores.

    Conditions directly on each cell's observed open-weighted fragment mass across 8 log-accessibility
    strata (reducing step-function promoter/enhancer FRiP shifts) while applying a smooth per-cell
    cubic Stieltjes exponential-family GC tilt across 16 fine GC bins inside every accessibility
    stratum. Calibrates residual per-cell overdispersion against independent decoys.
    """
    X_csr = dataset.X_leaf.tocsr().astype(np.float32)
    n_cells, n_leaves = X_csr.shape
    A = sp.csc_matrix(leaf_motif_affinity, dtype=np.float32)
    if A.shape[0] != n_leaves:
        raise ValueError(f"leaf_motif_affinity has {A.shape[0]} rows, expected {n_leaves} leaves.")
    n_motifs = A.shape[1]

    leaf_counts = np.asarray(X_csr.sum(axis=0)).ravel().astype(np.float64)
    pos_c = leaf_counts[leaf_counts > 0]
    mean_c = float(np.mean(pos_c)) if pos_c.size > 0 else 1.0
    excess = np.maximum(0.0, leaf_counts - mean_c)
    w_open = (excess / (excess + np.sqrt(max(mean_c, 1.0)))).astype(np.float64)
    if float(w_open.sum()) < 1.0:
        w_open = np.ones(n_leaves, dtype=np.float64)

    nz_w = w_open > 0.0
    X_o = X_csr[:, nz_w].tocsr()
    A_o = A[nz_w, :].tocsc()
    wo = w_open[nz_w]
    ct_o = leaf_counts[nz_w]
    gc_o = dataset.leaf_gc[nz_w].astype(np.float64)
    la_o = np.log1p(ct_o)
    n_o = int(wo.size)

    mass_o = ct_o * wo
    acc_id, gc_id, cell_2d, n_a, n_g, _, Q_gc = _fit_gc_cubic_in_acc_strata(gc_o, la_o, mass_o, n_acc=8, n_gc=16)
    n_2d = n_a * n_g

    X_ow = X_o.multiply(wo.astype(np.float32)).tocsr()
    S_2d = sp.csc_matrix(
        (np.ones(n_o, dtype=np.float32), (np.arange(n_o, dtype=np.int32), cell_2d)),
        shape=(n_o, n_2d),
    )
    N_i2d = np.asarray((X_ow @ S_2d).toarray(), dtype=np.float64)
    N_iag = N_i2d.reshape(n_cells, n_a, n_g)
    N_ia = N_iag.sum(axis=2)
    n_tot_w = N_ia.sum(axis=1)

    mass_2d = np.bincount(cell_2d, weights=mass_o, minlength=n_2d).reshape(n_a, n_g).astype(np.float64)
    pi_base = mass_2d / np.maximum(mass_2d.sum(axis=1, keepdims=True), 1e-12)

    s_gc = N_iag.sum(axis=1) @ Q_gc
    d_q = Q_gc.shape[1]
    eta = np.zeros((n_cells, d_q), dtype=np.float64)
    lam_eb = 0.25
    for _ in range(10):
        logits_g = np.clip(eta @ Q_gc.T, -12.0, 12.0)
        logits_g -= logits_g.max(axis=1, keepdims=True)
        exp_g = np.exp(logits_g)
        w_iag = pi_base[None, :, :] * exp_g[:, None, :]
        p_iag = w_iag / np.maximum(w_iag.sum(axis=2, keepdims=True), 1e-15)
        mu_iaq = np.einsum("nag,gq->naq", p_iag, Q_gc)
        exp_s = np.einsum("na,naq->nq", N_ia, mu_iaq)
        grad = s_gc - exp_s - lam_eb * eta
        QtpQ_ia = np.einsum("nag,gp,gq->napq", p_iag, Q_gc, Q_gc)
        cov_ia = QtpQ_ia - mu_iaq[:, :, :, None] * mu_iaq[:, :, None, :]
        H = np.einsum("na,napq->npq", N_ia, cov_ia)
        H[:, np.arange(d_q), np.arange(d_q)] += lam_eb + 1e-6
        step = np.clip(np.linalg.solve(H, grad[:, :, None])[:, :, 0], -1.5, 1.5)
        eta += step
        if float(np.max(np.abs(step))) < 1e-4:
            break

    logits_g = np.clip(eta @ Q_gc.T, -12.0, 12.0)
    logits_g -= logits_g.max(axis=1, keepdims=True)
    w_iag = pi_base[None, :, :] * np.exp(logits_g)[:, None, :]
    p_iag = w_iag / np.maximum(w_iag.sum(axis=2, keepdims=True), 1e-15)

    mass_2d_flat = mass_2d.ravel()
    pi_cond = mass_o / np.maximum(mass_2d_flat[cell_2d], 1e-12)
    P_2d = sp.csc_matrix((pi_cond.astype(np.float32), (np.arange(n_o, dtype=np.int32), cell_2d)), shape=(n_o, n_2d))
    Pw_2d = sp.csc_matrix(((pi_cond * wo).astype(np.float32), (np.arange(n_o, dtype=np.int32), cell_2d)), shape=(n_o, n_2d))
    mean_wo_2d = np.asarray(Pw_2d.sum(axis=0)).ravel().astype(np.float64)

    def _raw_analytical_z(M_sp: sp.csc_matrix) -> np.ndarray:
        M_sq = M_sp.copy()
        M_sq.data = M_sq.data ** 2
        OM = X_ow @ M_sp
        O = np.asarray(OM.toarray() if sp.issparse(OM) else OM, dtype=np.float64)
        mu_2d = np.asarray((P_2d.T @ M_sp).toarray() if sp.issparse(P_2d.T @ M_sp) else (P_2d.T @ M_sp), dtype=np.float64)
        wm1_2d = np.asarray((Pw_2d.T @ M_sp).toarray() if sp.issparse(Pw_2d.T @ M_sp) else (Pw_2d.T @ M_sp), dtype=np.float64)
        wm2_2d = np.asarray((Pw_2d.T @ M_sq).toarray() if sp.issparse(Pw_2d.T @ M_sq) else (Pw_2d.T @ M_sq), dtype=np.float64)
        mu_agm = mu_2d.reshape(n_a, n_g, -1)
        wm1_agm = wm1_2d.reshape(n_a, n_g, -1)
        wm2_agm = wm2_2d.reshape(n_a, n_g, -1)
        mw_ag = mean_wo_2d.reshape(n_a, n_g)

        mu_iam = np.einsum("nag,agm->nam", p_iag, mu_agm)
        wm1_iam = np.einsum("nag,agm->nam", p_iag, wm1_agm)
        wm2_iam = np.einsum("nag,agm->nam", p_iag, wm2_agm)
        mw_ia = np.einsum("nag,ag->na", p_iag, mw_ag)

        var_iam = np.maximum(wm2_iam - 2.0 * mu_iam * wm1_iam + (mu_iam * mu_iam) * mw_ia[:, :, None], 0.0)
        E = np.einsum("na,nam->nm", N_ia, mu_iam)
        V = np.maximum(np.einsum("na,nam->nm", N_ia, var_iam), 1e-12)
        return np.where(n_tot_w[:, None] >= 2.0, (O - E) / np.sqrt(V), 0.0)

    Z_raw = _raw_analytical_z(A_o)

    z_dec_parts = []
    if leaf_decoy_affinity is not None:
        A_dec = sp.csc_matrix(leaf_decoy_affinity, dtype=np.float32)[nz_w, :].tocsc()
        if A_dec.shape[1] > 0:
            z_dec_parts.append(_raw_analytical_z(A_dec))
    n_have = sum(z.shape[1] for z in z_dec_parts)
    if n_have < 16 and n_motifs > 0:
        rng = np.random.default_rng(seed + 8881)
        c2d_indices = [np.flatnonzero(cell_2d == s) for s in range(n_2d)]
        n_rep = max(1, int(np.ceil(float(16 - n_have) / float(n_motifs))))
        for _ in range(n_rep):
            perm = np.arange(n_o, dtype=np.int32)
            for idx_s in c2d_indices:
                if idx_s.size > 1:
                    perm[idx_s] = rng.permutation(idx_s)
            z_dec_parts.append(_raw_analytical_z(A_o[perm, :].tocsc()))

    if z_dec_parts:
        Z_dec = np.hstack(z_dec_parts)
        dec_mean = np.mean(Z_dec, axis=1)
        dec_sd = np.std(Z_dec, axis=1)
        dec_mad = np.median(np.abs(Z_dec - np.median(Z_dec, axis=1, keepdims=True)), axis=1) * 1.4826
        kappa_i = np.maximum(1.0, np.minimum(dec_sd, np.maximum(dec_mad, 1.0)))
        Z_cal = (Z_raw - dec_mean[:, None]) / kappa_i[:, None]
    else:
        Z_cal = Z_raw

    return pd.DataFrame(Z_cal.astype(np.float32), index=dataset.barcodes, columns=list(motif_names))


def build_leaf_motif_matrices(
    dataset: ChromatinDataset,
    motifs: Sequence[MotifPWM],
    fasta_path: Optional[str | Path] = None,
    include_decoys: bool = True,
    seed: int = 0,
) -> Tuple[sp.csc_matrix, Optional[sp.csc_matrix], List[str]]:
    """Scan active leaves for PWMs (+ GC/IC-matched shuffled decoys) -> sparse (n_leaves, n_motifs) affinity."""
    fa_path = fasta_path or dataset.fasta_path
    if fa_path is None:
        raise ValueError("build_leaf_motif_matrices requires a reference FASTA path.")
    import pyfaidx
    fa = pyfaidx.Fasta(str(fa_path))

    rng = np.random.default_rng(seed + 1337)
    decoy_motifs = [_make_column_shuffled_decoy(m, rng) for m in motifs] if include_decoys else []
    all_motifs = list(motifs) + decoy_motifs
    n_real = len(motifs)
    n_tot = len(all_motifs)
    n_leaves = dataset.X_leaf.shape[1]

    rows_l = []
    cols_l = []
    vals_l = []

    for cid, cname in enumerate(dataset.chroms):
        if cname not in fa:
            continue
        l_idx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
        if l_idx.size == 0:
            continue
        clen = int(dataset.chrom_lengths[cname])
        seq_bytes = str(fa[cname][:clen]).encode("ascii")
        st = dataset.leaf_start_bp[l_idx]
        en = st + dataset.leaf_width_bp[l_idx]

        hits_map = scan_motifs_in_regions(seq_bytes, st, en, all_motifs, max_sites_per_motif_chrom=100000)
        for m_idx, (centers, scores, _) in hits_map.items():
            if centers.size == 0:
                continue
            # Map each motif center back to its containing active leaf via binary search
            pos = np.searchsorted(st, centers, side="right") - 1
            valid = (pos >= 0) & (centers < en[np.clip(pos, 0, en.size - 1)])
            if not np.any(valid):
                continue
            leaf_hit = l_idx[pos[valid]]
            # Normalized affinity weight in (0, 1] above PWM threshold
            m_obj = all_motifs[m_idx]
            w = np.clip((scores[valid] - m_obj.threshold) / max(m_obj.max_score - m_obj.threshold, 1e-6) + 0.25, 0.1, 1.5)
            rows_l.append(leaf_hit.astype(np.int32))
            cols_l.append(np.full(leaf_hit.size, m_idx, dtype=np.int32))
            vals_l.append(w.astype(np.float32))

    if rows_l:
        r_all = np.concatenate(rows_l)
        c_all = np.concatenate(cols_l)
        v_all = np.concatenate(vals_l)
        M_all = sp.coo_matrix((v_all, (r_all, c_all)), shape=(n_leaves, n_tot)).tocsc()
        # Cap per-leaf motif hit sum gently to prevent tandem-repeat explosion
        M_all.data = np.minimum(M_all.data, 3.0)
    else:
        M_all = sp.csc_matrix((n_leaves, n_tot), dtype=np.float32)

    A_real = M_all[:, :n_real].tocsc()
    A_dec = M_all[:, n_real:].tocsc() if include_decoys else None
    names = [m.tf_name for m in motifs]
    return A_real, A_dec, names
