"""Unsmoothed cross-modal enhancer-to-gene cis-linking and calibrated Noisy-OR TF-gene prior export for nomos."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.isotonic import IsotonicRegression

from .embedding import _build_gc_bin_basis, _compute_cell_gc_coeffs
from .fragments import ChromatinDataset
from .tn5_bias import GC_BINS, _build_gc_partition, _eval_stieltjes_deg2, eval_gc_bin_tilts, fit_cell_gc_tilts


_EMPTY_LINK_COLS = [
    "chrom", "start", "end", "gene_name", "distance_bp",
    "z_link", "p_trans", "cis_prior", "qvalue", "p_link", "significant",
]


def link_enhancers_to_genes(
    dataset: ChromatinDataset,
    tss_df: pd.DataFrame,
    rna_counts: Optional[sp.spmatrix] = None,
    rna_gene_names: Optional[Sequence[str]] = None,
    elements_df: Optional[pd.DataFrame] = None,
    max_cis_bp: int = 1_000_000,
    n_trans_per_gene: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Unsmoothed, depth- and GC-controlled cross-modal enhancer-to-gene cis-linking.

    Uses raw paired Multiome RNA counts (or raw ATAC TSS chromatin counts strictly excluding
    self-overlapping elements within +-1 kb of the TSS in ATAC-only mode) against raw
    peak-free element counts, calibrated against trans-chromosome null pairs with untrimmed
    Benjamini-Hochberg FDR and monotone isotonic cis-over-trans distance priors.
    """
    X_csr = dataset.X_leaf.tocsr().astype(np.float32)
    n_cells, n_leaves = X_csr.shape
    if n_cells < 10 or len(tss_df) == 0:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    # 1. Fit per-cell Stieltjes degree-3 GC tilts in ONE consistent coordinate basis
    eta, _, _, _, st_params = fit_cell_gc_tilts(dataset, use_huber_background=True)
    cell_depth_full = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
    tot_depth_full = max(float(cell_depth_full.sum()), 1.0)

    # 2. Build element matrix X_el (either user elements_df or active genomic leaves)
    if elements_df is not None and len(elements_df) > 0:
        chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}
        rows_m, cols_m = [], []
        el_cids, el_st, el_en, el_gc_list = [], [], [], []
        # Pre-index sorted leaves per chromosome with prefix max end for variable-width safety
        chr_leaves = {}
        for cid in range(len(dataset.chroms)):
            lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
            if lidx.size > 0:
                st_c = dataset.leaf_start_bp[lidx].astype(np.int64)
                ord_c = np.argsort(st_c)
                lidx = lidx[ord_c]; st_c = st_c[ord_c]
                en_c = st_c + dataset.leaf_width_bp[lidx].astype(np.int64)
                chr_leaves[cid] = (lidx, st_c, np.maximum.accumulate(en_c))

        for row in elements_df.itertuples(index=False):
            ch = str(row.chrom)
            if ch not in chr_to_cid:
                continue
            cid = chr_to_cid[ch]
            if cid not in chr_leaves:
                continue
            lidx, st_c, pmax_e = chr_leaves[cid]
            i0 = int(np.searchsorted(pmax_e, int(row.start), side="right"))
            i1 = int(np.searchsorted(st_c, int(row.end), side="left"))
            if i1 <= i0:
                continue
            eid = len(el_cids)
            el_cids.append(cid)
            el_st.append(int(row.start))
            el_en.append(int(row.end))
            el_gc_list.append(float(dataset.leaf_gc[lidx[i0:i1]].mean()))
            rows_m.append(lidx[i0:i1].astype(np.int32))
            cols_m.append(np.full(i1 - i0, eid, dtype=np.int32))
        if not el_cids:
            return pd.DataFrame(columns=_EMPTY_LINK_COLS)
        M_el = sp.csc_matrix(
            (np.ones(sum(r.size for r in rows_m), dtype=np.float32), (np.concatenate(rows_m), np.concatenate(cols_m))),
            shape=(n_leaves, len(el_cids)),
        )
        X_el = (X_csr @ M_el).tocsc()
        el_cids = np.array(el_cids, dtype=np.int32)
        el_st = np.array(el_st, dtype=np.int64)
        el_en = np.array(el_en, dtype=np.int64)
        el_gc = np.array(el_gc_list, dtype=np.float64)
    else:
        col_tot = np.asarray(X_csr.sum(axis=0)).ravel()
        active = col_tot >= max(5.0, float(np.median(col_tot[col_tot > 0])) if np.any(col_tot > 0) else 5.0)
        if not np.any(active):
            active = col_tot > 0
        sel = np.flatnonzero(active)
        if sel.size == 0:
            return pd.DataFrame(columns=_EMPTY_LINK_COLS)
        X_el = X_csr[:, sel].tocsc()
        el_cids = dataset.leaf_chrom_idx[sel].astype(np.int32)
        el_st = dataset.leaf_start_bp[sel].astype(np.int64)
        el_en = el_st + dataset.leaf_width_bp[sel].astype(np.int64)
        el_gc = dataset.leaf_gc[sel].astype(np.float64)

    n_el = X_el.shape[1]
    if n_el < 5:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    # Sort elements by (chrom, start) for O(log n_el) cis lookup per gene
    ord_el = np.lexsort((el_st, el_cids))
    X_el = X_el[:, ord_el].tocsc()
    el_cids = el_cids[ord_el]
    el_st = el_st[ord_el]
    el_en = el_en[ord_el]
    el_gc = el_gc[ord_el]
    el_mid = el_st + ((el_en - el_st) >> 1)

    # Exact element expectation in the FROZEN genome-wide Stieltjes basis (fixes both 1/f blowup & basis mismatch!)
    el_tot = np.asarray(X_el.sum(axis=0)).ravel().astype(np.float64)
    pi_el_full = el_tot / tot_depth_full  # fraction of FULL genome fragments falling in element e
    # Partition elements into GC bins using the SAME frozen st_params from fit_cell_gc_tilts!
    Q_el = _eval_stieltjes_deg2(el_gc, st_params)
    if float(np.std(el_gc)) < 1e-4 or st_params[3] <= 1e-5:
        el_bin_id = np.zeros(n_el, dtype=np.int32)
        n_gcb = 1
        el_hist_Q = np.zeros((1, 3), dtype=np.float64)
    else:
        g_lo, g_hi = st_params[0], st_params[1]
        gc_c = np.clip(el_gc, g_lo, g_hi)
        qs = np.unique(np.quantile(gc_c, np.linspace(0.0, 1.0, GC_BINS + 1)))
        if qs.size <= 2:
            el_bin_id = np.zeros(n_el, dtype=np.int32)
            n_gcb = 1
        else:
            el_bin_id = np.clip(np.digitize(gc_c, qs[1:-1]), 0, qs.size - 2).astype(np.int32)
            n_gcb = int(qs.size - 1)
        mass_b = np.bincount(el_bin_id, weights=np.maximum(el_tot, 1.0), minlength=n_gcb)
        el_hist_Q = np.zeros((n_gcb, 3), dtype=np.float64)
        for k in range(3):
            num = np.bincount(el_bin_id, weights=np.maximum(el_tot, 1.0) * Q_el[:, k], minlength=n_gcb)
            el_hist_Q[:, k] = num / np.maximum(mass_b, 1e-12)

    h_el_bins = eval_gc_bin_tilts(eta, el_hist_Q)
    B_el, gl_mass = _build_gc_bin_basis(el_bin_id, np.maximum(pi_el_full, 1e-15), n_bins=n_gcb)
    # CRITICAL: _compute_cell_gc_coeffs normalizes alpha @ gl_mass == 1.0, whereas sum(pi_el_full) = f <= 1.0!
    # Multiplying by gl_mass.sum() restores exact E[X_{i,e}] = depth_i * pi_el_full[e] * h_i(g_e) / Z_i!
    alpha_el = _compute_cell_gc_coeffs(h_el_bins, gl_mass).astype(np.float64) * float(gl_mass.sum())
    cell_scale_gc = (cell_depth_full[:, None] * alpha_el).astype(np.float64)  # (n_cells, n_gcb)

    # 3. Prepare raw unsmoothed gene expression Y (Multiome RNA or ATAC-only TSS chromatin)
    chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}
    atac_only = (rna_counts is None)
    if not atac_only:
        if rna_gene_names is None:
            raise ValueError("rna_gene_names must be provided when rna_counts is supplied.")
        Y_csc = sp.csc_matrix(rna_counts, dtype=np.float32)
        g2col = {str(g): i for i, g in enumerate(rna_gene_names)}
        rna_depth = np.asarray(Y_csc.sum(axis=1)).ravel().astype(np.float64)
        tot_rna = max(float(rna_depth.sum()), 1.0)
        valid_genes = []
        for row in tss_df.itertuples(index=False):
            gn = str(row.gene_name)
            ch = str(row.chrom)
            if gn in g2col and ch in chr_to_cid:
                valid_genes.append((gn, chr_to_cid[ch], int(row.tss), g2col[gn]))
    else:
        # ATAC-only mode: raw TSS chromatin activity in [tss - 1000, tss + 1000]
        # (elements overlapping [tss - 1000, tss + 1000] will be strictly excluded from cis tests below!)
        valid_genes = []
        tss_vecs = []
        chr_l = {}
        for cid in range(len(dataset.chroms)):
            lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
            if lidx.size > 0:
                st_c = dataset.leaf_start_bp[lidx].astype(np.int64)
                ord_c = np.argsort(st_c)
                lidx = lidx[ord_c]; st_c = st_c[ord_c]
                en_c = st_c + dataset.leaf_width_bp[lidx].astype(np.int64)
                chr_l[cid] = (lidx, st_c, np.maximum.accumulate(en_c))
        for row in tss_df.itertuples(index=False):
            ch = str(row.chrom)
            if ch not in chr_to_cid or chr_to_cid[ch] not in chr_l:
                continue
            cid = chr_to_cid[ch]
            tpos = int(row.tss)
            lidx, st_c, pmax_e = chr_l[cid]
            i0 = int(np.searchsorted(pmax_e, tpos - 1000, side="right"))
            i1 = int(np.searchsorted(st_c, tpos + 1000, side="left"))
            if i1 <= i0:
                continue
            y_g = np.asarray(X_csr[:, lidx[i0:i1]].sum(axis=1)).ravel().astype(np.float32)
            if float(y_g.sum()) >= 10.0:
                valid_genes.append((str(row.gene_name), cid, tpos, len(tss_vecs)))
                tss_vecs.append(y_g)
        if not valid_genes:
            return pd.DataFrame(columns=_EMPTY_LINK_COLS)
        Y_csc = sp.csc_matrix(np.column_stack(tss_vecs), dtype=np.float32)
        rna_depth = cell_depth_full
        tot_rna = tot_depth_full

    if not valid_genes:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    # Pre-compute per-chrom element slice ranges for O(log n_el) cis lookup!
    el_chr_bounds = {}
    for cid in range(len(dataset.chroms)):
        lo = int(np.searchsorted(el_cids, cid, side="left"))
        hi = int(np.searchsorted(el_cids, cid, side="right"))
        if hi > lo:
            el_chr_bounds[cid] = (lo, hi)

    # Pre-compute log-spaced cis distance bins [0, max_cis_bp] for UNTRIMMED empirical excess prior
    n_dbins = 12
    dbin_edges = np.concatenate([[0.0], np.geomspace(2000.0, float(max_cis_bp), n_dbins)])
    n_tested_per_dbin = np.zeros(n_dbins, dtype=np.int64)
    n_total_cis_tested = 0

    rng = np.random.default_rng(seed + 9091)
    # Keep per-bin cis z-scores strictly ONLY for tail candidates (we track FULL n_tested_per_dbin & n_total_cis_tested!)
    # Store (gene_name, el_idx, dist, z_cis) for candidates with z_cis > 0, and compute exact untrimmed stats!
    cand_g, cand_e, cand_d, cand_z = [], [], [], []
    trans_z_all = []
    all_el_idx = np.arange(n_el, dtype=np.int32)

    for g_name, g_cid, g_tss, g_col in valid_genes:
        if g_cid not in el_chr_bounds:
            continue
        y_col = np.asarray(Y_csc[:, g_col].toarray()).ravel().astype(np.float64)
        y_tot = float(y_col.sum())
        if y_tot < 5.0:
            continue

        # Depth-controlled gene residual r_g = y_g - rna_depth * (y_tot / tot_rna)
        mu_g = rna_depth * (y_tot / tot_rna)
        r_g = y_col - mu_g
        r_g_var = float(np.sum(r_g * r_g))
        if r_g_var < 1e-12:
            continue
        r_g_norm = r_g / np.sqrt(r_g_var)
        r_g_gc = r_g_norm @ cell_scale_gc  # (n_gcb,)
        r_g_sq = r_g_norm * r_g_norm
        r_g_sq_gc = r_g_sq @ cell_scale_gc

        # Fast O(log n_el) cis slice on chromosome g_cid
        c_lo, c_hi = el_chr_bounds[g_cid]
        i0 = c_lo + int(np.searchsorted(el_mid[c_lo:c_hi], g_tss - max_cis_bp, side="left"))
        i1 = c_lo + int(np.searchsorted(el_mid[c_lo:c_hi], g_tss + max_cis_bp, side="right"))
        if i1 <= i0:
            continue
        cis_e = np.arange(i0, i1, dtype=np.int32)

        # In ATAC-only mode, strictly exclude elements overlapping the gene's own TSS window [tss-1000, tss+1000]!
        if atac_only:
            not_self = (el_en[cis_e] <= g_tss - 1000) | (el_st[cis_e] >= g_tss + 1000)
            cis_e = cis_e[not_self]
            if cis_e.size == 0:
                continue

        # Trans-chromosome matched null pool (elements strictly on other chromosomes)
        trans_pool = all_el_idx[(all_el_idx < c_lo) | (all_el_idx >= c_hi)]
        if trans_pool.size == 0:
            continue
        n_tr = min(n_trans_per_gene, trans_pool.size)
        trans_e = rng.choice(trans_pool, size=n_tr, replace=False)

        def _score_elements(e_idx: np.ndarray) -> np.ndarray:
            Xe = X_el[:, e_idx]
            eb = el_bin_id[e_idx]
            pi_e = pi_el_full[e_idx]
            s_obs = np.asarray(r_g_norm @ Xe).ravel().astype(np.float64)
            s_exp = pi_e * r_g_gc[eb]
            num = s_obs - s_exp
            var = np.maximum(pi_e * r_g_sq_gc[eb], 1e-12)
            return num / np.sqrt(var)

        z_cis_raw = _score_elements(cis_e)
        z_trans_raw = _score_elements(trans_e)
        mu_gt = float(np.mean(z_trans_raw))
        sd_gt = max(1.0, float(np.std(z_trans_raw)))
        z_cis = (z_cis_raw - mu_gt) / sd_gt
        z_trans = (z_trans_raw - mu_gt) / sd_gt
        trans_z_all.append(z_trans)

        dists = np.abs(el_mid[cis_e] - g_tss)
        # Accumulate UNTRIMMED denominator counts per distance bin & total tested cis pairs!
        db_idx = np.clip(np.digitize(dists, dbin_edges[1:-1]), 0, n_dbins - 1)
        n_tested_per_dbin += np.bincount(db_idx, minlength=n_dbins)
        n_total_cis_tested += int(cis_e.size)

        # Store positive z_cis candidates (since we only test positive enhancer-gene activation;
        # full n_total_cis_tested and n_tested_per_dbin are preserved for exact untrimmed BH & prior!)
        pos_m = z_cis > 1.0
        if np.any(pos_m):
            cand_g.extend([g_name] * int(pos_m.sum()))
            cand_e.append(cis_e[pos_m])
            cand_d.append(dists[pos_m])
            cand_z.append(z_cis[pos_m])

    if not cand_e or not trans_z_all or n_total_cis_tested == 0:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    el_all = np.concatenate(cand_e)
    dist_all = np.concatenate(cand_d)
    z_cis_all = np.concatenate(cand_z)
    zt_sorted = np.sort(np.concatenate(trans_z_all))
    n_zt = float(zt_sorted.size)

    # 4. Pure empirical trans-chromosome null p-values (zero parametric tail extrapolation!)
    idx_t = np.searchsorted(zt_sorted, z_cis_all, side="left")
    n_ge = n_zt - idx_t
    p_trans = (n_ge + 1.0) / (n_zt + 1.0)

    # 5. UNTRIMMED monotone isotonic cis-over-trans excess prior P_cis(d) (zero trimming bias!)
    z_99 = float(np.percentile(zt_sorted, 99.0))
    cand_db = np.clip(np.digitize(dist_all, dbin_edges[1:-1]), 0, n_dbins - 1)
    n_exceed_bin = np.bincount(cand_db, weights=(z_cis_all >= z_99).astype(np.int64), minlength=n_dbins)

    bin_mid, bin_rate, bin_w = [], [], []
    for b in range(n_dbins):
        nt = int(n_tested_per_dbin[b])
        if nt >= 20:
            bin_mid.append(0.5 * (dbin_edges[b] + dbin_edges[b + 1]))
            bin_rate.append(float(n_exceed_bin[b]) / float(nt))
            bin_w.append(float(nt))

    if len(bin_mid) >= 2:
        iso = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(np.array(bin_mid), np.array(bin_rate), sample_weight=np.array(bin_w))
        rate_at_d = iso.predict(dist_all.astype(np.float64))
    else:
        rate_at_d = np.full(dist_all.size, float(n_exceed_bin.sum()) / max(float(n_total_cis_tested), 1.0))

    # Exact untrimmed excess above 1% trans baseline -> naturally 0.0 everywhere under pure null!
    pi_cis_d = np.clip((rate_at_d - 0.01) / np.maximum(rate_at_d, 0.01), 0.0, 0.99)

    # 6. UNTRIMMED distance-weighted Benjamini-Hochberg FDR across ALL n_total_cis_tested pairs:
    #    weights each distance bin by its untrimmed monotone cis-enrichment prior pi_bin[b] + 0.01, normalized so
    #    the exact average weight across ALL n_total_cis_tested pairs equals 1.000 (on pure null: w == 1.0!).
    bin_centers = 0.5 * (dbin_edges[:-1] + dbin_edges[1:])
    if len(bin_mid) >= 2:
        rate_bin_all = iso.predict(bin_centers)
    else:
        rate_bin_all = np.full(n_dbins, float(n_exceed_bin.sum()) / max(float(n_total_cis_tested), 1.0))
    pi_bin_all = np.clip((rate_bin_all - 0.01) / np.maximum(rate_bin_all, 0.01), 0.0, 0.99)
    raw_w_bin = pi_bin_all + 0.01
    mean_w_all = float(np.sum(n_tested_per_dbin * raw_w_bin)) / max(float(n_total_cis_tested), 1.0)
    w_bin = raw_w_bin / max(mean_w_all, 1e-12)
    w_cand = w_bin[cand_db]
    p_ihw = np.minimum(1.0, p_trans / np.maximum(w_cand, 1e-6))

    ord_p = np.argsort(p_ihw)
    ranks = np.arange(1, p_ihw.size + 1, dtype=np.float64)
    q_s = np.minimum(1.0, np.minimum.accumulate((p_ihw[ord_p] * float(n_total_cis_tested) / ranks)[::-1])[::-1])
    qvals = np.empty_like(p_ihw)
    qvals[ord_p] = q_s

    sig = qvals <= alpha
    # Calibrated link probability: non-zero strictly when empirical cis-over-trans excess & BH support it
    p_link = np.where(sig, pi_cis_d * (1.0 - qvals), 0.0)

    df = pd.DataFrame({
        "chrom": [dataset.chroms[int(c)] for c in el_cids[el_all]],
        "start": el_st[el_all].astype(np.int64),
        "end": el_en[el_all].astype(np.int64),
        "gene_name": cand_g,
        "distance_bp": dist_all.astype(np.int64),
        "z_link": z_cis_all.astype(np.float32),
        "p_trans": p_trans.astype(np.float64),
        "cis_prior": pi_cis_d.astype(np.float32),
        "qvalue": qvals.astype(np.float64),
        "p_link": p_link.astype(np.float32),
        "significant": sig,
    })
    df = df.sort_values(by=["significant", "qvalue", "z_link"], ascending=[False, True, False]).reset_index(drop=True)
    return df


def to_nomos_prior(
    links_df: pd.DataFrame,
    footprints_df: pd.DataFrame,
    tfs: Optional[Sequence[str]] = None,
    genes: Optional[Sequence[str]] = None,
    min_p_bind: float = 0.05,
    min_p_link: float = 0.05,
) -> pd.DataFrame:
    """Export calibrated dimensionless Noisy-OR TF x Gene prior matrix for nomos.Nomos().fit(..., prior=df)."""
    if tfs is None:
        tfs_list = sorted(footprints_df["tf_name"].astype(str).unique().tolist()) if len(footprints_df) > 0 else []
    else:
        tfs_list = [str(t) for t in tfs]
    if genes is None:
        genes_list = sorted(links_df["gene_name"].astype(str).unique().tolist()) if len(links_df) > 0 else []
    else:
        genes_list = [str(g) for g in genes]

    if not tfs_list or not genes_list:
        return pd.DataFrame(0.0, index=tfs_list, columns=genes_list, dtype=np.float32)

    tf_to_i = {t: i for i, t in enumerate(tfs_list)}
    g_to_j = {g: j for j, g in enumerate(genes_list)}
    log_one_minus = np.zeros((len(tfs_list), len(genes_list)), dtype=np.float64)

    if len(links_df) == 0 or len(footprints_df) == 0:
        return pd.DataFrame(0.0, index=tfs_list, columns=genes_list, dtype=np.float32)

    lk = links_df[(links_df["p_link"] >= min_p_link) & (links_df["gene_name"].astype(str).isin(g_to_j))].copy()
    fp = footprints_df[(footprints_df["p_bind"] >= min_p_bind) & (footprints_df["tf_name"].astype(str).isin(tf_to_i))].copy()
    if len(lk) == 0 or len(fp) == 0:
        return pd.DataFrame(0.0, index=tfs_list, columns=genes_list, dtype=np.float32)

    for ch, fp_c in fp.groupby("chrom", sort=False):
        lk_c = lk[lk["chrom"] == ch]
        if len(lk_c) == 0:
            continue
        ctrs = fp_c["center"].to_numpy(dtype=np.int64)
        ord_f = np.argsort(ctrs)
        ctrs = ctrs[ord_f]
        tfs_c = np.array([tf_to_i[str(t)] for t in fp_c["tf_name"].iloc[ord_f]], dtype=np.int32)
        pbs_c = fp_c["p_bind"].to_numpy(dtype=np.float64)[ord_f]

        for row in lk_c.itertuples(index=False):
            i0 = int(np.searchsorted(ctrs, int(row.start), side="left"))
            i1 = int(np.searchsorted(ctrs, int(row.end), side="right"))
            if i1 <= i0:
                continue
            gj = g_to_j[str(row.gene_name)]
            pl = float(row.p_link)
            best_pb = {}
            for k in range(i0, i1):
                ti = int(tfs_c[k])
                pb = float(pbs_c[k])
                if ti not in best_pb or pb > best_pb[ti]:
                    best_pb[ti] = pb
            for ti, pb in best_pb.items():
                p_edge = min(0.999999, max(0.0, pb * pl))
                log_one_minus[ti, gj] += np.log1p(-p_edge)

    prior = (1.0 - np.exp(log_one_minus)).astype(np.float32)
    return pd.DataFrame(prior, index=tfs_list, columns=genes_list)
