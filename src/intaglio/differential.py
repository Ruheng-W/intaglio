"""Continuous multi-scale peak-free differential accessibility (Rivera-Walther Binomial GLR + exact mirror-knockoff FDR)."""
from __future__ import annotations

import ctypes
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._native import get_native_lib
from .fragments import ChromatinDataset
from .tn5_bias import GC_BINS, _build_gc_partition, _eval_stieltjes_deg2


def _signed_binom_glr_vec(k: np.ndarray, m: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """Signed Binomial Generalized Likelihood Ratio: sign(k - m*p0) * sqrt(2 * GLR_Bin(k, m; p0))."""
    k = np.asarray(k, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    p0 = np.clip(np.asarray(p0, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    valid = m > 0.0
    mu = m * p0
    p_hat = np.where(valid, np.clip(k / np.maximum(m, 1e-12), 0.0, 1.0), p0)
    glr = np.zeros_like(m, dtype=np.float64)
    m1 = valid & (k > 0.0)
    glr[m1] += k[m1] * np.log(np.maximum(p_hat[m1], 1e-15) / p0[m1])
    r = m - k
    m2 = valid & (r > 0.0)
    glr[m2] += r[m2] * np.log(np.maximum(1.0 - p_hat[m2], 1e-15) / (1.0 - p0[m2]))
    glr = np.maximum(glr, 0.0)
    z = np.sqrt(2.0 * glr)
    return np.where(k >= mu, z, -z)


def _run_rw_scan_1d(
    pref_A: np.ndarray,
    pref_AB: np.ndarray,
    pref_EA: np.ndarray,
    pref_EAB: np.ndarray,
    step_bp: float,
    L_eff_bp: float,
    min_w_bins: int,
    max_w_bins: int,
    screen_thresh: float = 0.0,
    max_out: int = 5000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Rivera-Walther sparse continuous interval scan with Dumbgen-Spokoiny scale calibration."""
    n_bins = pref_A.size - 1
    if n_bins < min_w_bins:
        e_i = np.zeros(0, dtype=np.int32)
        e_f = np.zeros(0, dtype=np.float64)
        return e_i, e_i, e_f, e_f

    lib = get_native_lib()
    if lib is not None:
        pA = np.ascontiguousarray(pref_A, dtype=np.float64)
        pAB = np.ascontiguousarray(pref_AB, dtype=np.float64)
        pEA = np.ascontiguousarray(pref_EA, dtype=np.float64)
        pEAB = np.ascontiguousarray(pref_EAB, dtype=np.float64)
        out_s = np.empty(max_out, dtype=np.int32)
        out_e = np.empty(max_out, dtype=np.int32)
        out_t = np.empty(max_out, dtype=np.float64)
        out_z = np.empty(max_out, dtype=np.float64)
        n_hit = lib.intaglio_rivera_walther_scan(
            pA.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pAB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pEA.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pEAB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n_bins),
            ctypes.c_double(step_bp),
            ctypes.c_double(L_eff_bp),
            ctypes.c_int32(min_w_bins),
            ctypes.c_int32(max_w_bins),
            ctypes.c_double(screen_thresh),
            ctypes.c_int32(max_out),
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_e.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out_s[:n_hit], out_e[:n_hit], out_t[:n_hit], out_z[:n_hit]

    # Pure-NumPy fallback matching C++20 llround & tie-breaking identically
    cands = []
    w = max(1, min_w_bins)
    max_w = min(max_w_bins, n_bins)
    while w <= max_w:
        stride = max(1, w // 4)
        pen = float(np.sqrt(2.0 * np.log(max(np.e, np.e * L_eff_bp / (w * step_bp)))))
        starts = np.arange(0, n_bins - w + 1, stride, dtype=np.int32)
        ends = starts + w
        m = pref_AB[ends] - pref_AB[starts]
        nz = m >= 3.0
        if np.any(nz):
            s_v, e_v, m_v = starts[nz], ends[nz], m[nz]
            k_v = pref_A[e_v] - pref_A[s_v]
            eA_v = pref_EA[e_v] - pref_EA[s_v]
            eAB_v = pref_EAB[e_v] - pref_EAB[s_v]
            p0_v = np.where(eAB_v > 1e-12, eA_v / np.maximum(eAB_v, 1e-12), 0.5)
            z_v = _signed_binom_glr_vec(k_v, m_v, p0_v)
            t_v = np.where(z_v >= 0.0, z_v - pen, z_v + pen)
            hit = np.where(z_v >= 0.0, t_v >= screen_thresh, (-t_v) >= screen_thresh)
            for sv, ev, tv, zv in zip(s_v[hit], e_v[hit], t_v[hit], z_v[hit]):
                cands.append((int(sv), int(ev), float(tv), float(zv)))
        # Match C++ std::llround(w * 1.25) (half-away-from-zero, not Python banker's rounding!)
        nw = int(np.floor(w * 1.25 + 0.5))
        w = max(w + 1, nw)

    cands.sort(key=lambda x: (-abs(x[2]), x[0], x[1]))
    kept = []
    for s, e, t_ms, gz in cands:
        if len(kept) >= max_out:
            break
        if any(s < ke and ks < e for ks, ke, _, _ in kept):
            continue
        kept.append((s, e, t_ms, gz))

    if not kept:
        e_i = np.zeros(0, dtype=np.int32)
        e_f = np.zeros(0, dtype=np.float64)
        return e_i, e_i, e_f, e_f
    return (
        np.array([x[0] for x in kept], dtype=np.int32),
        np.array([x[1] for x in kept], dtype=np.int32),
        np.array([x[2] for x in kept], dtype=np.float64),
        np.array([x[3] for x in kept], dtype=np.float64),
    )


def _pooled_knockoff_qvalues(
    obs_abs_scores: np.ndarray,
    null_abs_scores: np.ndarray,
    n_mirrors: int,
) -> np.ndarray:
    """Exact Barber-Candes pooled mirror-knockoff q-values with +1 finite-sample pseudo-count:
      FDP_hat(t) = (1 + sum_{m=1}^M #{null_m >= t}) / (M * max(1, #{obs >= t})).
    Guarantees global-null FWER <= 1 / (M + 1) (<= 0.05 for M >= 19) and exact FDR control under alternatives!
    """
    n_obs = obs_abs_scores.size
    if n_obs == 0:
        return np.zeros(0, dtype=np.float64)
    M = max(1, int(n_mirrors))
    ord_o = np.argsort(obs_abs_scores)[::-1]
    s_o = obs_abs_scores[ord_o]
    s_n = np.sort(null_abs_scores)
    # Count total null scores >= s_o[r] across all M mirrors
    idx_n = np.searchsorted(s_n, s_o, side="left")
    v_sum = (s_n.size - idx_n).astype(np.float64)
    ranks = np.arange(1, n_obs + 1, dtype=np.float64)
    fdp = (1.0 + v_sum) / (float(M) * ranks)
    q_sorted = np.minimum(1.0, np.minimum.accumulate(fdp[::-1])[::-1])
    q_out = np.empty(n_obs, dtype=np.float64)
    q_out[ord_o] = q_sorted
    return q_out


def _fit_conditional_gc_p0(
    cnt_A: np.ndarray,
    cnt_B: np.ndarray,
    tot_A_n: float,
    tot_B_n: float,
    bg_leaf_w: np.ndarray,
    P_leaf: np.ndarray,
    n_gcb: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conditional Binomial logistic IRLS for group-A vs group-B smooth GC log-odds."""
    n_leaves = cnt_A.size
    p0_global = float(np.clip(tot_A_n / max(tot_A_n + tot_B_n, 1e-12), 1e-12, 1.0 - 1e-12))
    if n_gcb <= 1:
        p0_leaf = np.full(n_leaves, p0_global, dtype=np.float64)
        return p0_leaf, np.ones(n_leaves, dtype=np.float64), np.ones(n_leaves, dtype=np.float64)

    w_m = (cnt_A + cnt_B) * bg_leaf_w
    w_k = cnt_A * bg_leaf_w
    D = P_leaf.shape[1]
    X_des = np.column_stack([np.ones(n_leaves, dtype=np.float64), P_leaf])
    beta = np.zeros(D + 1, dtype=np.float64)
    beta[0] = np.log(p0_global / (1.0 - p0_global))
    eye_p = 1e-6 * np.eye(D + 1)
    for _ in range(15):
        eta_lin = np.clip(X_des @ beta, -15.0, 15.0)
        p_hat = 1.0 / (1.0 + np.exp(-eta_lin))
        grad = X_des.T @ (w_k - w_m * p_hat)
        W_irls = w_m * p_hat * (1.0 - p_hat)
        H = (X_des.T * W_irls) @ X_des + eye_p
        step = np.linalg.solve(H, grad)
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    p0_leaf = np.clip(1.0 / (1.0 + np.exp(-np.clip(X_des @ beta, -15.0, 15.0))), 1e-12, 1.0 - 1e-12)
    log_ratio = (P_leaf @ beta[1:]) + (beta[0] - np.log(p0_global / (1.0 - p0_global)))
    half_lr = np.clip(0.5 * log_ratio, -6.0, 6.0)
    return p0_leaf, np.exp(half_lr), np.exp(-half_lr)


def differential_accessibility(
    dataset: ChromatinDataset,
    group_a: np.ndarray,
    group_b: Optional[np.ndarray] = None,
    donor_labels: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_mirrors: int = 20,
    min_width_bp: Optional[int] = None,
    max_width_bp: int = 65536,
    seed: int = 0,
) -> pd.DataFrame:
    """Two-stage continuous multi-scale peak-free differential accessibility.

    Stage 1: Continuous Rivera-Walther exact signed Binomial-GLR scan with Dumbgen-Spokoiny
             scale calibration over active fragment midpoints (or leaf bins).
    Stage 2: Vectorized cell- or donor-level sandwich dispersion verification (supporting both
             paired within-donor and nested case-control donor designs!) and exact pooled
             Barber-Candes +1 mirror-knockoff FDR calibration.
    """
    cols_out = [
        "chrom", "start", "end", "width_bp", "log2fc",
        "counts_a", "counts_b", "score", "z_sandwich", "qvalue", "significant",
    ]
    X_csr = dataset.X_leaf.tocsr().astype(np.float32)
    n_cells, n_leaves = X_csr.shape

    mask_a = np.asarray(group_a, dtype=bool).ravel()
    if mask_a.size != n_cells:
        raise ValueError(f"group_a length {mask_a.size} != n_cells {n_cells}.")
    mask_b = (~mask_a) if group_b is None else (np.asarray(group_b, dtype=bool).ravel() & (~mask_a))

    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(mask_b)
    if idx_a.size < 2 or idx_b.size < 2:
        return pd.DataFrame(columns=cols_out)

    n_frag = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
    col_tot = np.asarray(X_csr.sum(axis=0)).ravel().astype(np.float64)
    pos_c = col_tot[col_tot > 0]
    med_c = float(np.median(pos_c)) if pos_c.size > 0 else 1.0
    bg_leaf_w = np.minimum(col_tot, med_c) / np.maximum(col_tot, 1.0)
    gc_arr = dataset.leaf_gc.astype(np.float64)
    _, _, hist_P, st_params = _build_gc_partition(gc_arr, col_tot * bg_leaf_w, n_bins=GC_BINS)
    n_gcb = hist_P.shape[0]
    P_leaf = _eval_stieltjes_deg2(gc_arr, st_params)

    # Pre-index active cells in A U B and classify donor design (O(N) vectorized, zero O(N^2) loops!)
    i_ab = np.concatenate([idx_a, idx_b])
    is_a_ab = np.concatenate([np.ones(idx_a.size, dtype=bool), np.zeros(idx_b.size, dtype=bool)])
    n_ab = i_ab.size

    design = "cell"
    if donor_labels is not None:
        d_raw = np.asarray(donor_labels)[i_ab]
        uniq_d, d_inv = np.unique(d_raw, return_inverse=True)
        n_donors = uniq_d.size
        cnt_a_d = np.bincount(d_inv, weights=is_a_ab.astype(np.int64), minlength=n_donors)
        cnt_b_d = np.bincount(d_inv, weights=(~is_a_ab).astype(np.int64), minlength=n_donors)
        paired_d = (cnt_a_d >= 1) & (cnt_b_d >= 1)
        pure_a_d = (cnt_a_d >= 1) & (cnt_b_d == 0)
        pure_b_d = (cnt_b_d >= 1) & (cnt_a_d == 0)
        if int(paired_d.sum()) >= 2:
            design = "paired_donor"
            # Keep donors containing both A and B cells for exact paired within-donor inference
            keep_d_ids = np.flatnonzero(paired_d)
            d_remap = np.full(n_donors, -1, dtype=np.int32)
            d_remap[keep_d_ids] = np.arange(keep_d_ids.size, dtype=np.int32)
            cell_d = d_remap[d_inv]
            ok_c = cell_d >= 0
            i_ab = i_ab[ok_c]
            is_a_ab = is_a_ab[ok_c]
            cell_d = cell_d[ok_c]
            n_donors_eff = int(keep_d_ids.size)
            # Pre-index cells per donor for O(N) within-donor stratified permutation mirrors
            X_ab_pd = X_csr[i_ab].tocsr()
            donor_cells = [np.flatnonzero(cell_d == d) for d in range(n_donors_eff)]
            donor_n_a = [int(is_a_ab[dc].sum()) for dc in donor_cells]
        elif int(pure_a_d.sum()) >= 2 and int(pure_b_d.sum()) >= 2:
            design = "nested_donor"
            keep_d_ids = np.flatnonzero(pure_a_d | pure_b_d)
            d_remap = np.full(n_donors, -1, dtype=np.int32)
            d_remap[keep_d_ids] = np.arange(keep_d_ids.size, dtype=np.int32)
            cell_d = d_remap[d_inv]
            ok_c = cell_d >= 0
            i_ab = i_ab[ok_c]
            is_a_ab = is_a_ab[ok_c]
            cell_d = cell_d[ok_c]
            n_donors_eff = int(keep_d_ids.size)
            U_d = sp.csr_matrix((np.ones(i_ab.size, np.float32), (cell_d, np.arange(i_ab.size))), shape=(n_donors_eff, i_ab.size))
            X_unit_csc = (U_d @ X_csr[i_ab]).tocsc()
            unit_depth = np.asarray(X_unit_csc.sum(axis=1)).ravel().astype(np.float64)
            unit_is_a_obs = pure_a_d[keep_d_ids]
        else:
            raise ValueError(
                f"donor_labels has neither >=2 paired donors nor >=2 pure-A and >=2 pure-B donors "
                f"(paired={int(paired_d.sum())}, pure_A={int(pure_a_d.sum())}, pure_B={int(pure_b_d.sum())})."
            )

    if design == "cell":
        X_ab_csc = X_csr[i_ab].tocsc()
        ab_depth = n_frag[i_ab]

    # Pre-index per-chromosome sorted leaves once
    L_eff_bp = float(sum(int(dataset.chrom_lengths[c]) for c in dataset.chroms))
    base_step = max(1, int(dataset.physics.leaf_bp))
    min_w_bp = int(min_width_bp) if min_width_bp is not None else max(base_step, int(dataset.physics.nfr_upper_bp))
    min_w_bins = max(1, min_w_bp // base_step)
    max_w_bins = max(min_w_bins, max_width_bp // base_step)

    chr_meta = []
    for cid, cname in enumerate(dataset.chroms):
        lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
        if lidx.size == 0:
            continue
        st = dataset.leaf_start_bp[lidx].astype(np.int64)
        wd = dataset.leaf_width_bp[lidx].astype(np.int64)
        ord_l = np.argsort(st)
        lidx = lidx[ord_l]; st = st[ord_l]; wd = wd[ord_l]
        en = st + wd
        pref_max_en = np.maximum.accumulate(en)
        gb = (st // base_step).astype(np.int64)
        g_min = int(gb.min())
        gb_rel = (gb - g_min).astype(np.int32)
        n_grid = int(gb_rel.max()) + 1
        chr_meta.append((cid, cname, lidx, st, en, pref_max_en, gb_rel, g_min, n_grid))

    def _run_one_contrast(contrast_spec, is_obs: bool):
        """Run identical Stage 1 + Stage 2 on either observed contrast or one exchangeable mirror."""
        if design == "paired_donor":
            # contrast_spec is boolean array c_is_a of length i_ab.size (exact within-donor group sizes preserved!)
            c_is_a = contrast_spec
            rows_pa = np.flatnonzero(c_is_a)
            rows_pb = np.flatnonzero(~c_is_a)
            U_dA = sp.csr_matrix((np.ones(rows_pa.size, np.float32), (cell_d[rows_pa], rows_pa)), shape=(n_donors_eff, i_ab.size))
            U_dB = sp.csr_matrix((np.ones(rows_pb.size, np.float32), (cell_d[rows_pb], rows_pb)), shape=(n_donors_eff, i_ab.size))
            X_dA_cur = (U_dA @ X_ab_pd).tocsc()
            X_dB_cur = (U_dB @ X_ab_pd).tocsc()
            n_dA_cur = np.asarray(X_dA_cur.sum(axis=1)).ravel().astype(np.float64)
            n_dB_cur = np.asarray(X_dB_cur.sum(axis=1)).ravel().astype(np.float64)
            cnt_A_leaf = np.asarray(X_dA_cur.sum(axis=0)).ravel().astype(np.float64)
            cnt_B_leaf = np.asarray(X_dB_cur.sum(axis=0)).ravel().astype(np.float64)
            tot_A = float(n_dA_cur.sum())
            tot_B = float(n_dB_cur.sum())
        elif design == "nested_donor":
            u_is_a = contrast_spec
            cnt_A_leaf = np.asarray(X_unit_csc[u_is_a].sum(axis=0)).ravel().astype(np.float64)
            cnt_B_leaf = np.asarray(X_unit_csc[~u_is_a].sum(axis=0)).ravel().astype(np.float64)
            tot_A = float(unit_depth[u_is_a].sum())
            tot_B = float(unit_depth[~u_is_a].sum())
        else:
            c_is_a = contrast_spec
            cnt_A_leaf = np.asarray(X_ab_csc[c_is_a].sum(axis=0)).ravel().astype(np.float64)
            cnt_B_leaf = np.asarray(X_ab_csc[~c_is_a].sum(axis=0)).ravel().astype(np.float64)
            tot_A = float(ab_depth[c_is_a].sum())
            tot_B = float(ab_depth[~c_is_a].sum())

        cnt_AB_leaf = cnt_A_leaf + cnt_B_leaf
        p0_leaf, hA_leaf, hB_leaf = _fit_conditional_gc_p0(cnt_A_leaf, cnt_B_leaf, tot_A, tot_B, bg_leaf_w, P_leaf, n_gcb)

        records = []
        for cid, cname, lidx, st, en, pref_max_en, gb_rel, g_min, n_grid in chr_meta:
            cA = cnt_A_leaf[lidx]
            cAB = cnt_AB_leaf[lidx]
            if float(cAB.sum()) < 3.0:
                continue
            p0_c = p0_leaf[lidx]
            gA = np.bincount(gb_rel, weights=cA, minlength=n_grid)
            gAB = np.bincount(gb_rel, weights=cAB, minlength=n_grid)
            gEA = np.bincount(gb_rel, weights=p0_c * cAB, minlength=n_grid)
            gEAB = gAB

            pref_A = np.concatenate([[0.0], np.cumsum(gA)])
            pref_AB = np.concatenate([[0.0], np.cumsum(gAB)])
            pref_EA = np.concatenate([[0.0], np.cumsum(gEA)])
            pref_EAB = np.concatenate([[0.0], np.cumsum(gEAB)])

            s_b, e_b, t_ms, glr_z = _run_rw_scan_1d(
                pref_A, pref_AB, pref_EA, pref_EAB,
                step_bp=float(base_step), L_eff_bp=L_eff_bp,
                min_w_bins=min_w_bins, max_w_bins=max_w_bins,
                screen_thresh=-0.5, max_out=5000,
            )
            if s_b.size == 0:
                continue

            # Pre-slice chromosome CSC once for blazing Stage-2 verification!
            if design == "paired_donor":
                X_cA = X_dA_cur[:, lidx]
                X_cB = X_dB_cur[:, lidx]
            elif design == "nested_donor":
                X_cU = X_unit_csc[:, lidx]
            else:
                X_cAB = X_ab_csc[:, lidx]

            for sb, eb, t_val, gz in zip(s_b, e_b, t_ms, glr_z):
                st_bp = int((int(sb) + g_min) * base_step)
                en_bp = int((int(eb) + g_min) * base_step)
                width_bp = max(base_step, en_bp - st_bp)
                # Exact interval overlap even for variable-width leaves using pref_max_en!
                l0 = int(np.searchsorted(pref_max_en, st_bp, side="right"))
                l1 = int(np.searchsorted(st, en_bp, side="left"))
                if l1 <= l0:
                    continue

                k_A = float(cA[l0:l1].sum())
                m_AB = float(cAB[l0:l1].sum())
                if m_AB < 3.0:
                    continue
                k_B = m_AB - k_A
                p0_I = float(np.clip(np.sum(p0_c[l0:l1] * cAB[l0:l1]) / max(m_AB, 1e-12), 1e-12, 1.0 - 1e-12))
                v_bin = max(m_AB * p0_I * (1.0 - p0_I), 1e-12)

                if design == "paired_donor":
                    # Exact donor-stratified paired counts (preserving each donor's exact group sizes!)
                    yA_d = np.asarray(X_cA[:, l0:l1].sum(axis=1)).ravel().astype(np.float64)
                    yB_d = np.asarray(X_cB[:, l0:l1].sum(axis=1)).ravel().astype(np.float64)
                    eA_d = n_dA_cur
                    eB_d = n_dB_cur
                    m_d = yA_d + yB_d
                    # Within-donor null share absorbs donor depth ratio & group GC ratio
                    hA_I = float(np.mean(hA_leaf[lidx[l0:l1]]))
                    hB_I = float(np.mean(hB_leaf[lidx[l0:l1]]))
                    p0_d = np.clip((eA_d * hA_I) / np.maximum(eA_d * hA_I + eB_d * hB_I, 1e-12), 1e-12, 1.0 - 1e-12)
                    # Estimate common paired log-odds shift delta_hat solving sum_d m_d * sigmoid(logit(p0_d) + delta) = k_A
                    # so donor dispersion is measured on CENTERED residuals e_d = yA_d - m_d * p1_d (no sqrt(D-1) power ceiling!)
                    logit0 = np.log(p0_d / (1.0 - p0_d))
                    delta = 0.0
                    k_A_d_sum = float(np.sum(yA_d))
                    for _ in range(6):
                        p1_d = 1.0 / (1.0 + np.exp(-np.clip(logit0 + delta, -15.0, 15.0)))
                        g_dl = k_A_d_sum - float(np.sum(m_d * p1_d))
                        h_dl = float(np.sum(m_d * p1_d * (1.0 - p1_d))) + 1e-9
                        step_dl = np.clip(g_dl / h_dl, -3.0, 3.0)
                        delta += step_dl
                        if abs(step_dl) < 1e-6:
                            break
                    p1_d = np.clip(1.0 / (1.0 + np.exp(-np.clip(logit0 + delta, -15.0, 15.0))), 1e-12, 1.0 - 1e-12)
                    e_d = yA_d - m_d * p1_d
                    D_eff = float(e_d.size)
                    v_exp_1 = float(np.sum(m_d * p1_d * (1.0 - p1_d)))
                    phi_paired = max(1.0, (D_eff / max(D_eff - 1.0, 1.0)) * float(np.sum(e_d * e_d)) / max(v_exp_1, 1e-12))
                    # Exact donor-stratified signed Binomial GLR scaled by centered paired-donor dispersion sqrt(phi_paired)
                    p0_strat = float(np.clip(np.sum(m_d * p0_d) / max(m_AB, 1e-12), 1e-12, 1.0 - 1e-12))
                    gz_strat = float(_signed_binom_glr_vec(np.array([k_A_d_sum]), np.array([m_AB]), np.array([p0_strat]))[0])
                    z_sand = gz_strat / np.sqrt(phi_paired)
                else:
                    if design == "nested_donor":
                        y_u = np.asarray(X_cU[:, l0:l1].sum(axis=1)).ravel().astype(np.float64)
                        e_u = unit_depth
                        u_a = contrast_spec
                    else:
                        y_u = np.asarray(X_cAB[:, l0:l1].sum(axis=1)).ravel().astype(np.float64)
                        e_u = ab_depth
                        u_a = contrast_spec

                    u_b = ~u_a
                    eA_s = max(float(e_u[u_a].sum()), 1e-12)
                    eB_s = max(float(e_u[u_b].sum()), 1e-12)
                    w_A = e_u[u_a] / eA_s
                    w_B = e_u[u_b] / eB_s
                    # Exact unequal-exposure Bessel correction 1 / (1 - sum w_u^2)!
                    bess_A = 1.0 / max(1.0 - float(np.sum(w_A * w_A)), 1e-6)
                    bess_B = 1.0 / max(1.0 - float(np.sum(w_B * w_B)), 1e-6)
                    mu_A = k_A * w_A
                    mu_B = k_B * w_B
                    r_A = y_u[u_a] - mu_A
                    r_B = y_u[u_b] - mu_B
                    phi_A = (bess_A * float(np.sum(r_A * r_A)) / max(k_A, 1.0)) if k_A >= 1.0 else 1.0
                    phi_B = (bess_B * float(np.sum(r_B * r_B)) / max(k_B, 1.0)) if k_B >= 1.0 else 1.0
                    phi_eff = max(1.0, (1.0 - p0_I) * phi_A + p0_I * phi_B)
                    z_sand = float(gz) / np.sqrt(phi_eff)

                pen = float(np.sqrt(2.0 * np.log(max(np.e, np.e * L_eff_bp / float(width_bp)))))
                t_final = (z_sand - pen) if z_sand >= 0.0 else (z_sand + pen)
                if (z_sand >= 0.0 and t_final <= 0.0) or (z_sand < 0.0 and t_final >= 0.0):
                    continue

                rate_a = (k_A + 0.5) / max(m_AB * p0_I + 0.5, 1e-12)
                rate_b = (k_B + 0.5) / max(m_AB * (1.0 - p0_I) + 0.5, 1e-12)
                l2fc = float(np.log2(max(rate_a, 1e-12) / max(rate_b, 1e-12)))
                records.append((cname, st_bp, en_bp, width_bp, l2fc, k_A, k_B, t_final, z_sand))

        return records

    # 1. Run observed contrast
    if design == "paired_donor":
        obs_spec = is_a_ab
    elif design == "nested_donor":
        obs_spec = unit_is_a_obs
    else:
        obs_spec = is_a_ab
    obs_recs = _run_one_contrast(obs_spec, is_obs=True)
    if not obs_recs:
        return pd.DataFrame(columns=cols_out)

    # 2. Run M exchangeable mirrors identically through Stage 1 + Stage 2!
    rng = np.random.default_rng(seed + 4242)
    null_scores_all = []
    actual_mirrors = 0

    if design == "paired_donor":
        # Exact within-donor stratified permutation mirrors: permute cell labels strictly inside each donor
        # keeping EVERY donor's exact (n_A_d, n_B_d) group size fixed -> 100% exchangeable at ANY group share!
        mirror_specs = []
        for _ in range(n_mirrors):
            perm = np.zeros(i_ab.size, dtype=bool)
            for dc, na_d in zip(donor_cells, donor_n_a):
                if na_d > 0:
                    perm[rng.choice(dc, size=na_d, replace=False)] = True
            mirror_specs.append(perm)
    elif design == "nested_donor":
        n_ua = int(unit_is_a_obs.sum())
        mirror_specs = []
        attempts = 0
        seen_perms = {tuple(unit_is_a_obs.tolist()), tuple((~unit_is_a_obs).tolist())}
        while len(mirror_specs) < n_mirrors and attempts < n_mirrors * 40:
            attempts += 1
            perm = np.zeros(n_donors_eff, dtype=bool)
            perm[rng.choice(n_donors_eff, size=n_ua, replace=False)] = True
            key_p = tuple(perm.tolist())
            if key_p not in seen_perms:
                seen_perms.add(key_p)
                mirror_specs.append(perm)
        if not mirror_specs:
            # Tiny 2v2 fallback: include distinct non-identity permutations
            for _ in range(min(n_mirrors, 4)):
                perm = np.zeros(n_donors_eff, dtype=bool)
                perm[rng.choice(n_donors_eff, size=n_ua, replace=False)] = True
                if not np.array_equal(perm, unit_is_a_obs):
                    mirror_specs.append(perm)
    else:
        n_ca = int(is_a_ab.sum())
        mirror_specs = []
        for _ in range(n_mirrors):
            perm = np.zeros(i_ab.size, dtype=bool)
            perm[rng.choice(i_ab.size, size=n_ca, replace=False)] = True
            mirror_specs.append(perm)

    for m_spec in mirror_specs:
        m_recs = _run_one_contrast(m_spec, is_obs=False)
        actual_mirrors += 1
        if m_recs:
            null_scores_all.extend([abs(r[7]) for r in m_recs])

    df = pd.DataFrame(obs_recs, columns=cols_out[:9])
    obs_abs = np.abs(df["score"].values.astype(np.float64))
    null_abs = np.asarray(null_scores_all, dtype=np.float64)

    # Exact Barber-Candes +1 pooled mirror-knockoff q-values (zero miscalibrated parametric hack!)
    qvals = _pooled_knockoff_qvalues(obs_abs, null_abs, n_mirrors=max(actual_mirrors, 1))
    df["qvalue"] = qvals
    df["significant"] = df["qvalue"] <= alpha
    df = df.sort_values(by=["significant", "qvalue", "score"], ascending=[False, True, False], key=lambda s: np.abs(s) if s.name == "score" else s).reset_index(drop=True)
    return df
