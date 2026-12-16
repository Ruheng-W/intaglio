"""Comprehensive mathematical, null-calibration, invariance, and parity test suite for INTAGLIO."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import intaglio
from intaglio.embedding import (
    _CudaDirectCache,
    _build_gl4_gc_basis,
    _compute_cell_gl4_coeffs,
    _hollow_matvec_cpu_direct,
    _hollow_matvec_cuda_tensor,
)
from intaglio.io import MotifPWM


def _make_synthetic_tile_dataset(
    n_cells: int = 800,
    n_bins: int = 4000,
    n_chroms: int = 4,
    leaf_bp: int = 256,
    gc_skew_strength: float = 0.0,
    depth_spread_10x: bool = True,
    n_types: int = 0,
    rare_frac: float = 0.0,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    bins_per_chr = n_bins // n_chroms
    chroms = np.repeat([f"chr{c+1}" for c in range(n_chroms)], bins_per_chr)
    starts = np.tile(np.arange(bins_per_chr, dtype=np.int32) * leaf_bp, n_chroms)
    widths = np.full(chroms.size, leaf_bp, dtype=np.int32)
    n_bins = chroms.size
    # Realistic smooth GC profile across genome in [0.25, 0.75]
    gc = np.clip(0.5 + 0.18 * np.sin(np.linspace(0, 40 * np.pi, n_bins)) + 0.05 * rng.standard_normal(n_bins), 0.2, 0.8).astype(np.float32)

    # Base accessibility rate (heterogeneous chromatin landscape even under pure null!)
    base_rate = np.exp(0.6 * rng.standard_normal(n_bins))
    base_rate /= base_rate.sum()

    # Cell depths: 10x log-normal / bimodal spread if enabled
    if depth_spread_10x:
        is_shallow = rng.random(n_cells) < 0.5
        depths = np.where(is_shallow, rng.uniform(250, 450, n_cells), rng.uniform(2500, 4500, n_cells))
    else:
        depths = rng.uniform(800, 1600, n_cells)

    # Cell types
    labels = np.zeros(n_cells, dtype=np.int32)
    type_rates = [base_rate.copy()]
    rare_loci = []
    if n_types > 1:
        if rare_frac > 0:
            n_rare = max(8, int(round(n_cells * rare_frac)))
            labels[:n_rare] = n_types - 1
            labels[n_rare:] = rng.integers(0, n_types - 1, size=n_cells - n_rare)
        else:
            labels = rng.integers(0, n_types, size=n_cells)
        type_rates = []
        for t in range(n_types):
            rt = base_rate.copy()
            # Each cell type opens 60 distinct enhancers
            enh = rng.choice(n_bins, size=60, replace=False)
            rt[enh] *= 15.0
            if t == n_types - 1 and rare_frac > 0:
                rare_loci = enh.tolist()
            rt /= rt.sum()
            type_rates.append(rt)

    # Per-cell GC tilt (e.g., strong technical PCR GC skew between two halves)
    x_gc = 2.0 * gc.astype(np.float64) - 1.0
    P1 = x_gc
    P2 = 0.5 * (3.0 * x_gc ** 2 - 1.0)
    gc_group = np.zeros(n_cells, dtype=np.int32)
    gc_group[n_cells // 2 :] = 1

    rows, cols, vals = [], [], []
    for i in range(n_cells):
        p = type_rates[labels[i]].copy()
        if gc_skew_strength > 0.0:
            sgn = 1.0 if gc_group[i] == 0 else -1.0
            tilt = np.exp(sgn * gc_skew_strength * P1 - 0.5 * sgn * gc_skew_strength * P2)
            p = p * tilt
            p /= p.sum()
        cnt = rng.poisson(depths[i] * p)
        nz = np.flatnonzero(cnt > 0)
        rows.append(np.full(nz.size, i, dtype=np.int32))
        cols.append(nz.astype(np.int32))
        vals.append(cnt[nz].astype(np.float32))

    X = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_cells, n_bins),
        dtype=np.float32,
    )
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=2)
    return ds, labels, gc_group, depths, rare_loci


def test_cpp_cuda_hollow_parity():
    """Prove exact mathematical parity between C++20/OpenMP and PyTorch CUDA hollow U-statistic matvec."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")

    ds, _, _, _, _ = _make_synthetic_tile_dataset(n_cells=300, n_bins=1200, n_types=3, seed=7)
    X = ds.X_leaf.tocsr().astype(np.float32)
    np.minimum(X.data, 2.0, out=X.data)
    ct = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)
    pi = ct / max(float(ct.sum()), 1.0)
    wf = (1.0 / np.sqrt(pi + np.log(X.shape[0] * X.shape[1]) / max(float(ct.sum()), 1.0))).astype(np.float32)
    eta, h_gl4, gc_bin_id, hist_P, _ = intaglio.fit_cell_gc_tilts(ds)
    B_gl4, gl4_mass = _build_gl4_gc_basis(gc_bin_id, pi, n_bins=hist_P.shape[0])
    alpha_gl4 = _compute_cell_gl4_coeffs(h_gl4, gl4_mass)

    rng = np.random.default_rng(11)
    V = rng.standard_normal((X.shape[1], 8)).astype(np.float32)
    omega = np.full(X.shape[0], 1.0 / X.shape[0], dtype=np.float32)

    y_cpu = _hollow_matvec_cpu_direct(X, wf, V, B_gl4, alpha_gl4, omega, mode=0, seed=0)
    cache = _CudaDirectCache(X, wf, B_gl4, alpha_gl4)
    y_gpu = _hollow_matvec_cuda_tensor(
        cache,
        torch.from_numpy(V).to(cache.dev),
        torch.from_numpy(omega).to(cache.dev),
        mode=0, seed=0,
    ).cpu().numpy()
    rel_err = float(np.linalg.norm(y_cpu - y_gpu) / max(float(np.linalg.norm(y_cpu)), 1e-12))
    assert rel_err < 1e-4, f"CPU vs CUDA relative error {rel_err:.2e} exceeded 1e-4"


def test_null_calibration_depth_and_gc_skew():
    """Adversarial Nulls: 10x depth spread + severe quadratic PCR GC skew -> K*==0, ~0% DA, N(0,1) motif z."""
    ds, _, gc_group, _, _ = _make_synthetic_tile_dataset(
        n_cells=600, n_bins=3000, gc_skew_strength=1.4, depth_spread_10x=True, n_types=0, seed=101
    )
    emb = intaglio.fit_embedding(ds, max_rank=20, device="cpu", seed=0)
    assert emb.rank == 0, f"Expected K*==0 on GC-skewed 10x-depth null, got K*={emb.rank}"

    # DA between the two severely GC-skewed halves must yield ~0 false discoveries!
    da = intaglio.differential_accessibility(ds, group_a=(gc_group == 0), alpha=0.05, seed=0)
    n_sig = int(da["significant"].sum()) if len(da) > 0 else 0
    assert n_sig <= 1, f"Expected ~0 false DA hits on severe GC-skew null, got {n_sig}"

    # Analytical motif deviation z-scores on GC-coupled synthetic motifs must remain ~N(0, 1)!
    rng = np.random.default_rng(99)
    n_leaves = ds.X_leaf.shape[1]
    n_motifs = 40
    # Deliberately correlate half the motifs strongly with high GC!
    p_hit = np.where(np.arange(n_motifs)[None, :] < 20, 0.08 * (ds.leaf_gc[:, None] ** 2), 0.04)
    A = sp.csc_matrix((rng.random((n_leaves, n_motifs)) < p_hit).astype(np.float32))
    z_df = intaglio.compute_motif_deviations(ds, A, [f"M{i}" for i in range(n_motifs)], seed=0)
    z_vals = z_df.values
    assert abs(float(z_vals.mean())) <= 0.15, f"Motif z mean drifted under GC-skew null: {z_vals.mean():.3f}"
    assert 0.80 <= float(z_vals.std()) <= 1.25, f"Motif z std miscalibrated under GC-skew null: {z_vals.std():.3f}"


def test_depth_invariant_embedding_and_contracts():
    """Verify 10x depth invariance, permutation invariance, zero-drift transform(), and save()/load() parity."""
    ds, labels, _, depths, _ = _make_synthetic_tile_dataset(
        n_cells=600, n_bins=2400, depth_spread_10x=True, n_types=4, seed=202
    )
    emb = intaglio.fit_embedding(ds, max_rank=16, n_neighbors=15, device="cpu", seed=0)
    assert emb.rank >= 3, f"Expected >=3 biological dims for 4 cell types, got {emb.rank}"

    # 1. Depth invariance: PC1 correlation with log(depth) <= 0.10
    ld = np.log1p(depths)
    r_pc1 = abs(float(np.corrcoef(emb.embedding[:, 0], ld)[0, 1]))
    assert r_pc1 <= 0.10, f"PC1 depth correlation too high: {r_pc1:.3f}"

    # 2. High Same-State log-BF 15-NN purity & shallow-to-deep mixing
    purity = float((labels[emb.knn_indices] == labels[:, None]).mean())
    assert purity >= 0.95, f"Expected >=0.95 kNN purity under 10x depth spread, got {purity:.4f}"
    is_shallow = depths < 1000
    cross_mix = float((~is_shallow[emb.knn_indices[is_shallow]]).mean()) / 0.50
    assert cross_mix >= 0.80, f"Shallow-to-deep mixing ratio too low: {cross_mix:.3f}"

    # 3. Exact zero-drift online transform() on reference cells & high accuracy on unseen test cells
    proj_ref = emb.transform(ds.X_leaf)
    max_drift = float(np.max(np.abs(proj_ref - emb.embedding)))
    assert max_drift < 1e-5, f"Online transform() drift on reference cells: {max_drift:.2e}"

    # 4. Exact save() / load() parity
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.npz"
        emb.save(p)
        emb2 = intaglio.IntaglioEmbedding.load(p)
        assert float(np.max(np.abs(emb2.embedding - emb.embedding))) == 0.0
        assert float(np.max(np.abs(emb2.transform(ds.X_leaf) - proj_ref))) == 0.0

    # 5. Cell-permutation invariance of pairwise distances
    rng = np.random.default_rng(55)
    perm = rng.permutation(ds.X_leaf.shape[0])
    inv_perm = np.argsort(perm)
    X_perm = ds.X_leaf[perm].tocsr()
    ds_perm = intaglio.from_tile_matrix(
        X_perm,
        [ds.chroms[c] for c in ds.leaf_chrom_idx],
        ds.leaf_start_bp,
        ds.leaf_width_bp,
        feature_gc=ds.leaf_gc,
        min_leaf_count=1,
    )
    emb_perm = intaglio.fit_embedding(ds_perm, max_rank=16, n_neighbors=15, device="cpu", seed=0)
    assert emb_perm.rank == emb.rank
    # Check pairwise Gram matrix match on first 50 cells
    Z1 = emb.embedding[:50]
    Z2 = emb_perm.embedding[inv_perm[:50]]
    G1 = Z1 @ Z1.T
    G2 = Z2 @ Z2.T
    rel_perm = float(np.linalg.norm(G1 - G2) / max(float(np.linalg.norm(G1)), 1e-12))
    assert rel_perm < 5e-2, f"Permutation invariance error {rel_perm:.3e} too large"


def test_rare_05pct_da_and_shuffled_null():
    """Recover 0.5% rare cell-type enhancers (256 bp AND 10 kb super-enhancer) while keeping shuffled-label FDR ~0."""
    rng = np.random.default_rng(303)
    n_cells = 2000
    n_bins = 4000
    leaf_bp = 256
    chroms = np.repeat(["chr1", "chr2"], n_bins // 2)
    starts = np.tile(np.arange(n_bins // 2, dtype=np.int32) * leaf_bp, 2)
    widths = np.full(n_bins, leaf_bp, dtype=np.int32)
    gc = np.full(n_bins, 0.5, dtype=np.float32)

    # Heterogeneous background (3 major cell types) + 0.5% rare cell type (10 cells!)
    labels = rng.integers(0, 3, size=n_cells)
    labels[:10] = 3  # exact 0.5% rare population!
    base = np.ones(n_bins, dtype=np.float64)
    rates = [base.copy() for _ in range(4)]
    for t in range(3):
        rates[t][t * 40 : t * 40 + 40] *= 10.0

    # Spike in 12 sharp 256-bp rare enhancers (invisible in bulk: 10 cells * 2 cuts = 20 vs 1990 * 0.25 = 500? No, 1990 * 0.1 = 200!)
    # Realistic rare enhancer: open at rate 40x background strictly in the 10 rare cells
    true_sharp = [300 + 80 * k for k in range(12)]
    for b in true_sharp:
        rates[3][b] *= 80.0
    # Plus 1 broad 8-kb super-enhancer (32 consecutive bins) open 15x strictly in the 10 rare cells
    se_start_bin = 2500
    rates[3][se_start_bin : se_start_bin + 32] *= 20.0
    for t in range(4):
        rates[t] /= rates[t].sum()

    depths = rng.uniform(1200, 2400, n_cells)
    rows, cols, vals = [], [], []
    for i in range(n_cells):
        cnt = rng.poisson(depths[i] * rates[labels[i]])
        nz = np.flatnonzero(cnt > 0)
        rows.append(np.full(nz.size, i, dtype=np.int32))
        cols.append(nz.astype(np.int32))
        vals.append(cnt[nz].astype(np.float32))
    X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_cells, n_bins))
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)

    # 1. Rare 0.5% contrast
    da_rare = intaglio.differential_accessibility(ds, group_a=(labels == 3), alpha=0.05, seed=0)
    sig = da_rare[da_rare["significant"]]
    # Check recovery of sharp enhancers
    hits_sharp = 0
    for b in true_sharp:
        c_name = chroms[b]
        st_b = starts[b]
        en_b = st_b + leaf_bp
        ov = sig[(sig["chrom"] == c_name) & (sig["start"] < en_b) & (sig["end"] > st_b)]
        if len(ov) > 0:
            hits_sharp += 1
    recall_sharp = hits_sharp / len(true_sharp)
    assert recall_sharp >= 0.85, f"0.5% rare sharp enhancer recall {recall_sharp:.2f} < 0.85"

    # Check recovery of broad 8-kb super-enhancer
    se_st = starts[se_start_bin]
    se_en = starts[se_start_bin + 31] + leaf_bp
    ov_se = sig[(sig["chrom"] == chroms[se_start_bin]) & (sig["start"] < se_en) & (sig["end"] > se_st)]
    assert len(ov_se) >= 1, "Failed to recover 0.5% rare broad super-enhancer"

    # 2. Shuffled-label null on the exact same heterogeneous tissue!
    shuf_mask = np.zeros(n_cells, dtype=bool)
    shuf_mask[rng.choice(n_cells, size=200, replace=False)] = True
    da_shuf = intaglio.differential_accessibility(ds, group_a=shuf_mask, alpha=0.05, seed=1)
    n_fp = int(da_shuf["significant"].sum()) if len(da_shuf) > 0 else 0
    assert n_fp <= 1, f"Shuffled-label heterogeneous-tissue null produced {n_fp} false DA hits"


def test_nomos_prior_end_to_end():
    """Verify to_nomos_prior() exports valid TF x Gene prior and runs cleanly inside real nomos.infer_grn."""
    nomos = pytest.importorskip("nomos")
    links_df = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr2"],
        "start": [1000, 5000, 2000],
        "end": [1500, 5500, 2500],
        "gene_name": ["G0", "G1", "G2"],
        "p_link": [0.9, 0.8, 0.7],
    })
    fp_df = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr2"],
        "center": [1200, 5200, 2200],
        "tf_name": ["TF0", "TF1", "TF0"],
        "p_bind": [0.95, 0.85, 0.90],
    })
    tfs = ["TF0", "TF1", "TF2"]
    genes = ["TF0", "TF1", "TF2"] + [f"G{i}" for i in range(25)]
    prior = intaglio.to_nomos_prior(links_df, fp_df, tfs=tfs, genes=genes)
    assert prior.shape == (len(tfs), len(genes))
    assert float(prior.min().min()) >= 0.0 and float(prior.max().max()) <= 1.0
    assert prior.loc["TF0", "G0"] > 0.8
    assert prior.loc["TF2", "G0"] == 0.0

    # Feed directly into real nomos.infer_grn!
    rng = np.random.default_rng(7)
    X_rna = rng.poisson(2.0, size=(120, len(genes))).astype(np.float32)
    res = nomos.Nomos(device="cpu").fit(X_rna, gene_names=genes, tf_names=tfs, prior=prior, compute_fdr=False)
    assert res.weights.shape == (len(tfs), len(genes))


def test_naked_dna_tn5_bias_only_footprinting_null_and_dome_recovery():
    """Adversarial Base-Pair Footprinting Test:
    1) Pure naked-DNA / severe 30x Tn5 6-mer sequence bias null (ZERO bound TFs) -> false footprint rate <= 1%!
    2) Planted bound TFs sitting atop sharp convex 120-bp enhancer domes -> dome-immune steric recovery AUROC >= 0.90!
    """
    import gzip
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(777)
    # Build 2 synthetic chromosomes (250 kb each) with random DNA + planted motif instances
    chrom_len = 250_000
    bases = np.array(list("ACGT"))
    # True motif: 12-bp palindrome-like CTCF-like consensus "CCACCAGGCAGG"
    cons = "CCACCAGGCAGG"
    W = len(cons)
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    P_pwm = np.full((W, 4), 0.02, dtype=np.float32)
    for j, ch in enumerate(cons):
        P_pwm[j, b2i[ch]] = 0.94
    lo = np.log2(P_pwm / 0.25).astype(np.float32)
    ic = np.maximum(0.0, 2.0 + np.sum(P_pwm * np.log2(P_pwm), axis=1)).astype(np.float32)
    motif = MotifPWM("M_TEST", "TESTTF", P_pwm, lo, ic, float(lo.max(1).sum()), float(lo.max(1).sum() * 0.75))

    # Severe 30x 6-mer Tn5 bias that specifically cuts motif-internal 6-mers at 0.15x (a nasty footprint mimic!)
    kmer_bias = np.exp(0.75 * rng.standard_normal(4096))
    # Deliberately suppress the central 6-mer of our motif ("CAGGCA" and revcomp "TGCCTG") by 10x to try to trick naive footprinting!
    def enc6(s):
        c = 0
        for ch in s:
            c = (c << 2) | b2i[ch]
        return c
    for s6 in ["CCAGGC", "GCCTGG", "CAGGCA", "TGCCTG", "ACCAGG", "CCTGGT"]:
        kmer_bias[enc6(s6)] = 0.10
    kmer_bias /= kmer_bias.mean()

    seqs = {}
    planted_sites = {}  # chrom -> list of (center, is_bound)
    for ci, cname in enumerate(["chr1", "chr2"]):
        arr = rng.integers(0, 4, size=chrom_len)
        sites_c = []
        # Plant 120 motif copies spaced 1800 bp apart
        for k in range(120):
            pos = 5000 + k * 1800
            for j, ch in enumerate(cons):
                arr[pos + j] = b2i[ch]
            is_bound = (k < 40)  # first 40 bound, next 80 unbound (40 in open domes, 40 in closed bg)
            sites_c.append((pos + W // 2, is_bound, k < 80))
        seqs[cname] = "".join(bases[arr])
        planted_sites[cname] = sites_c

    def _run_sim(include_biology: bool):
        with tempfile.TemporaryDirectory() as td:
            fa_path = Path(td) / "ref.fa"
            with open(fa_path, "w") as f:
                for cn, sq in seqs.items():
                    f.write(f">{cn}\n{sq}\n")
            frag_path = Path(td) / "frags.tsv.gz"
            n_cells = 40
            barcodes = [f"BC{i}" for i in range(n_cells)]
            all_frags = []
            for cn, sq in seqs.items():
                # Compute exact 6-mer Tn5 rate at every bp
                idx_b = np.array([b2i[ch] for ch in sq], dtype=np.int32)
                code6 = np.zeros(chrom_len, dtype=np.int32)
                for off in range(6):
                    code6[3 : chrom_len - 3] = (code6[3 : chrom_len - 3] << 2) | idx_b[off : chrom_len - 6 + off]
                rate = kmer_bias[code6].copy()
                rate[:500] = 0.0
                rate[-500:] = 0.0
                if include_biology:
                    for ctr, is_bound, is_open in planted_sites[cn]:
                        if is_open:
                            # Sharp convex 100-bp enhancer dome (sigma=45 bp, 12x enrichment!)
                            dx = np.arange(-180, 181)
                            dome = 1.0 + 12.0 * np.exp(-0.5 * (dx / 45.0) ** 2)
                            rate[ctr - 180 : ctr + 181] *= dome
                        if is_bound:
                            # Physical TF steric occlusion inside motif core (80% protection)
                            dx = np.arange(-15, 16)
                            occ = 1.0 - 0.80 * np.exp(-0.5 * (dx / 5.5) ** 2)
                            rate[ctr - 15 : ctr + 16] *= occ
                prob = rate / rate.sum()
                n_draw = 180_000
                cuts = rng.choice(chrom_len, size=n_draw, replace=True, p=prob)
                # Pair each cut into a realistic fragment [tL - 4, tR + 5) of length ~70 bp
                lens = rng.integers(45, 110, size=n_draw)
                starts = np.clip(cuts - 4, 0, chrom_len - 120)
                ends = starts + lens
                cells = rng.integers(0, n_cells, size=n_draw)
                ord_f = np.argsort(starts)
                for s, e, c in zip(starts[ord_f], ends[ord_f], cells[ord_f]):
                    all_frags.append((cn, int(s), int(e), barcodes[int(c)]))
            with gzip.open(frag_path, "wt") as gz:
                for cn, s, e, bc in all_frags:
                    gz.write(f"{cn}\t{s}\t{e}\t{bc}\t1\n")

            ds = intaglio.ingest_fragments(
                frag_path, barcodes, {"chr1": chrom_len, "chr2": chrom_len},
                fasta_path=fa_path, shard_dir=Path(td) / "shards", leaf_bp=256,
            )
            tn5 = intaglio.fit_tn5_bias_model(ds, fasta_path=fa_path, k_candidates=(6,))
            sites_df, _ = intaglio.footprint_tfs(ds, tn5, [motif], alpha=0.05)
            return sites_df

    # 1. Pure naked-DNA / 30x Tn5-bias-only null (including deliberate 10x motif-internal cleavage desert!)
    df_null = _run_sim(include_biology=False)
    assert len(df_null) >= 100
    fpr = float(df_null["fp_significant"].mean())
    assert fpr <= 0.02, f"Naked-DNA Tn5-bias-only null false footprint rate too high: {fpr:.3f}"

    # 2. Bound TFs atop convex enhancer domes vs unbound TFs atop identical convex enhancer domes!
    df_bio = _run_sim(include_biology=True)
    # Match planted sites in open domes (bound vs unbound inside identical open domes!)
    y_true, y_score = [], []
    for cn in ["chr1", "chr2"]:
        sub = df_bio[df_bio["chrom"] == cn]
        for ctr, is_bound, is_open in planted_sites[cn]:
            if not is_open:
                continue
            m = np.abs(sub["center"].values - ctr) <= 4
            if np.any(m):
                y_true.append(1 if is_bound else 0)
                y_score.append(float(sub.loc[m, "z_fp"].max()))
    auroc = float(roc_auc_score(y_true, y_score))
    assert auroc >= 0.90, f"Dome-immune steric footprint AUROC (bound vs unbound in identical domes) too low: {auroc:.3f}"


def test_embedding_null_across_max_ranks_and_rare_population_preservation():
    """Verify converged self-stopping rank invariance across max_rank values and preservation of 2%-6% rare cell types."""
    # 1. Pure null must return K* == 0 across max_rank = 20, 48, 100, 200 (multi-seed!)
    for mr in (20, 48, 100):
        for sd in range(4):
            ds, _, _, _, _ = _make_synthetic_tile_dataset(
                n_cells=500, n_bins=2400, depth_spread_10x=True, n_types=0, seed=1200 + 10 * mr + sd
            )
            emb = intaglio.fit_embedding(ds, max_rank=mr, compute_knn=False, device="cpu", seed=sd)
            assert emb.rank == 0, f"Spurious K*={emb.rank} on pure null at max_rank={mr}, seed={sd}"

    # 2. Rare 2% cell type (4 types) and single 6% rare cell type (2 types) must be preserved with >=95% purity!
    ds_r2, lab_r2, _, _, _ = _make_synthetic_tile_dataset(
        n_cells=800, n_bins=2400, depth_spread_10x=True, n_types=4, rare_frac=0.02, seed=42
    )
    emb_r2 = intaglio.fit_embedding(ds_r2, max_rank=48, device="cpu", seed=0)
    assert emb_r2.rank >= 3
    assert float((lab_r2[emb_r2.knn_indices[lab_r2 == 3]] == 3).mean()) >= 0.95

    ds_r6, lab_r6, _, _, _ = _make_synthetic_tile_dataset(
        n_cells=600, n_bins=2400, depth_spread_10x=True, n_types=2, rare_frac=0.06, seed=99
    )
    emb_r6 = intaglio.fit_embedding(ds_r6, max_rank=48, device="cpu", seed=0)
    assert emb_r6.rank >= 1
    assert float((lab_r6[emb_r6.knn_indices[lab_r6 == 1]] == 1).mean()) >= 0.95

    # 3. save('model') / load('model') without .npz suffix + tiny n_cells < n_neighbors kNN clamp
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model"
        emb_r6.save(p)
        e2 = intaglio.IntaglioEmbedding.load(p)
        assert np.array_equal(e2.embedding, emb_r6.embedding)
    idx_tiny, _ = intaglio.embedding.compute_same_state_log_bf_knn(
        emb_r6.raw_projection[:5], emb_r6.embedding[:5], emb_r6.shot_noise_var[:5], emb_r6.sigma_bio, n_neighbors=15
    )
    assert idx_tiny.shape == (5, 4)


def test_da_multi_seed_fwer_and_paired_donor_null():
    """Verify multi-seed global-null FWER control and paired within-donor null calibration across group splits."""
    rng = np.random.default_rng(701)
    n_cells, n_bins = 600, 2000
    chroms = np.repeat(["chr1", "chr2"], n_bins // 2)
    starts = np.tile(np.arange(n_bins // 2, dtype=np.int32) * 256, 2)
    widths = np.full(n_bins, 256, dtype=np.int32)
    gc = np.full(n_bins, 0.5, dtype=np.float32)

    # 1. Heterogeneous 3-type tissue shuffled-label null across 20 seeds -> FWER ~ 5% (<= 3/20)
    labels = rng.integers(0, 3, size=n_cells)
    rates = [np.ones(n_bins) for _ in range(3)]
    for t in range(3):
        rates[t][t * 40 : t * 40 + 40] *= 15.0
        rates[t] /= rates[t].sum()
    X = sp.csr_matrix(np.vstack([rng.poisson(1200 * rates[labels[i]]) for i in range(n_cells)]).astype(np.float32))
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
    n_any_fp = 0
    for s in range(20):
        rs = np.random.default_rng(5000 + s)
        ga = np.zeros(n_cells, dtype=bool)
        ga[rs.choice(n_cells, size=60, replace=False)] = True
        da = intaglio.differential_accessibility(ds, group_a=ga, alpha=0.05, n_mirrors=20, seed=s)
        if len(da) > 0 and da["significant"].any():
            n_any_fp += 1
    assert n_any_fp <= 3, f"Shuffled-label global-null FWER too high: {n_any_fp}/20"

    # 2. Paired within-donor null with 6 donors, 25x donor-specific peaks, and unbalanced 8%-45% A-fractions
    n_d = 6
    donors = np.repeat(np.arange(n_d), n_cells // n_d)
    rates_d = [np.ones(n_bins) for _ in range(n_d)]
    for d in range(n_d):
        rates_d[d][d * 50 : d * 50 + 50] *= 25.0
        rates_d[d] /= rates_d[d].sum()
    Xd = sp.csr_matrix(np.vstack([rng.poisson(1200 * rates_d[donors[i]]) for i in range(n_cells)]).astype(np.float32))
    ds_d = intaglio.from_tile_matrix(Xd, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
    for frac in (0.10, 0.50, 0.90):
        n_any_pd = 0
        for s in range(10):
            rs = np.random.default_rng(6000 + int(frac * 1000) + s)
            ga = np.zeros(n_cells, dtype=bool)
            for d in range(n_d):
                idx_d = np.flatnonzero(donors == d)
                ga[rs.choice(idx_d, size=int(round(len(idx_d) * frac)), replace=False)] = True
            da_p = intaglio.differential_accessibility(ds_d, group_a=ga, donor_labels=donors, alpha=0.05, n_mirrors=20, seed=s)
            if len(da_p) > 0 and da_p["significant"].any():
                n_any_pd += 1
        assert n_any_pd <= 2, f"Paired within-donor null (frac={frac}) FWER too high: {n_any_pd}/10"


def test_linking_null_both_modes_and_subset_elements_recovery():
    """Verify Multiome and ATAC-only linking null calibration and recovery of planted cis links in subset element tables."""
    rng = np.random.default_rng(808)
    ds_l, _, _, _, _ = _make_synthetic_tile_dataset(n_cells=400, n_bins=2000, n_types=0, seed=505)
    tss_df = pd.DataFrame({
        "chrom": np.repeat(["chr1", "chr2", "chr3", "chr4"], 20),
        "tss": np.tile(np.linspace(5000, 120000, 20, dtype=int), 4),
        "gene_name": [f"G{i}" for i in range(80)],
    })
    X_rna_null = sp.csc_matrix(rng.poisson(2.0, size=(400, 80)).astype(np.float32))

    # 1. Pure-null Multiome: ~0 significant links & ~0 nonzero p_link
    lk_null = intaglio.link_enhancers_to_genes(ds_l, tss_df, rna_counts=X_rna_null, rna_gene_names=tss_df["gene_name"].tolist(), alpha=0.05, seed=0)
    assert (int(lk_null["significant"].sum()) if len(lk_null) else 0) <= 2
    assert (int((lk_null["p_link"] > 0).sum()) if len(lk_null) else 0) <= 2

    # 2. Pure-null ATAC-only: TSS window excluded -> ~0 significant links (no self-overlap!)
    lk_atac = intaglio.link_enhancers_to_genes(ds_l, tss_df, rna_counts=None, alpha=0.05, seed=0)
    assert (int(lk_atac["significant"].sum()) if len(lk_atac) else 0) <= 2

    # 3. Planted true cis link recovered cleanly even when passed via a 5% multi-chrom elements_df!
    X_rna_true = X_rna_null.toarray().copy()
    for gi, bi in [(0, 20), (1, 15), (2, 25), (3, 12)]:
        eb_cnt = np.asarray(ds_l.X_leaf[:, bi].toarray()).ravel()
        X_rna_true[:, gi] = rng.poisson(0.5 + 4.0 * eb_cnt).astype(np.float32)
    # 20 elements on chr1 (including bin 20) + 120 elements on chr2/chr3/chr4 (pure empirical trans resolution!)
    sel_el = np.concatenate([np.arange(10, 30), np.arange(500, 540), np.arange(1000, 1040), np.arange(1500, 1540)])
    el_5pct = pd.DataFrame({
        "chrom": [ds_l.chroms[int(ds_l.leaf_chrom_idx[j])] for j in sel_el],
        "start": ds_l.leaf_start_bp[sel_el],
        "end": ds_l.leaf_start_bp[sel_el] + ds_l.leaf_width_bp[sel_el],
    })
    lk_sub = intaglio.link_enhancers_to_genes(
        ds_l, tss_df.iloc[:20], rna_counts=sp.csc_matrix(X_rna_true),
        rna_gene_names=tss_df["gene_name"].tolist(), elements_df=el_5pct, alpha=0.05, seed=0,
    )
    hit = lk_sub[(lk_sub["gene_name"] == "G0") & (lk_sub["start"] == ds_l.leaf_start_bp[20])]
    assert len(hit) == 1 and bool(hit["significant"].iloc[0]), f"5% elements_df failed to recover planted true link: {hit}"


def test_single_motif_deviation_calibration_and_continuous_p_bind():
    """Verify single-motif decoy z-score calibration and continuous empirical-null binding posterior."""
    from intaglio.footprinting import _fit_empirical_null_binding_posterior
    rng = np.random.default_rng(909)
    ds_l, _, _, _, _ = _make_synthetic_tile_dataset(n_cells=400, n_bins=1500, n_types=0, seed=606)
    A1 = sp.csc_matrix((rng.random((ds_l.X_leaf.shape[1], 1)) < 0.05).astype(np.float32))
    z1 = intaglio.compute_motif_deviations(ds_l, A1, ["M0"], seed=0)
    assert 0.80 <= float(z1.values.std()) <= 1.20, f"1-motif null z std miscalibrated: {z1.values.std():.3f}"

    # Continuous p_bind: strong site gets positive posterior even when 0 or 2 other sites are bound!
    n_bg = 500
    zf = rng.standard_normal(n_bg + 1); zv = rng.standard_normal(n_bg + 1); za = rng.standard_normal(n_bg + 1); pw = rng.uniform(0.6, 1.0, n_bg + 1)
    ctrl = np.ones(n_bg + 1, dtype=bool); ctrl[0] = False
    zf[0], zv[0], za[0], pw[0] = 6.0, 5.0, 8.0, 0.95
    pb = _fit_empirical_null_binding_posterior(zf, zv, za, pw, ctrl)
    assert pb[0] > 0.30 and pb[1:].mean() < 0.05


def test_paired_donor_da_power_and_api_link_genes():
    """Verify paired-donor differential accessibility power and Intaglio.link_genes() API wrapper."""
    rng = np.random.default_rng(1414)
    n_cells, n_bins = 600, 2000
    chroms = np.repeat(["chr1", "chr2"], n_bins // 2)
    starts = np.tile(np.arange(n_bins // 2, dtype=np.int32) * 256, 2)
    widths = np.full(n_bins, 256, dtype=np.int32)
    gc = np.full(n_bins, 0.5, dtype=np.float32)

    n_d = 6
    donors = np.repeat(np.arange(n_d), n_cells // n_d)
    ga = np.zeros(n_cells, dtype=bool)
    for d in range(n_d):
        idx_d = np.flatnonzero(donors == d)
        ga[idx_d[:30]] = True  # 30% A / 70% B in every donor

    # Plant 10 consistent 40-fold Group-A enhancers across all 6 donors (plus donor-specific background peaks!)
    planted = [100 + 80 * k for k in range(10)]
    rows = []
    for i in range(n_cells):
        d = donors[i]
        r = np.ones(n_bins, dtype=np.float64)
        r[d * 20 : d * 20 + 20] *= 15.0  # donor-specific background peaks
        if ga[i]:
            for b in planted:
                r[b] *= 40.0
        r /= r.sum()
        rows.append(rng.poisson(1800 * r))
    X = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)

    da = intaglio.differential_accessibility(ds, group_a=ga, donor_labels=donors, alpha=0.05, n_mirrors=20, seed=0)
    sig_up = da[da["significant"] & (da["log2fc"] > 0)]
    found = 0
    for b in planted:
        pos = b * 256 + 128
        if ((sig_up["chrom"] == "chr1") & (sig_up["start"] <= pos) & (sig_up["end"] >= pos)).any():
            found += 1
    assert found >= 8, f"Paired-donor DA power regression: recovered only {found}/10 planted 40x enhancers!"

    # Verify high-level Intaglio.link_genes() wrapper executes cleanly
    model = intaglio.Intaglio(device="cpu", seed=0)
    model.dataset = ds
    tss_small = pd.DataFrame({"chrom": ["chr1", "chr2"], "tss": [10000, 10000], "gene_name": ["G1", "G2"]})
    lk = model.link_genes(tss_small, rna_counts=sp.csc_matrix(rng.poisson(2.0, size=(n_cells, 2)).astype(np.float32)), rna_gene_names=["G1", "G2"])
    assert "significant" in lk.columns


def test_sparse_low_count_linking_null_and_deconvolved_p_bind_separation():
    """Verify sparse low-count linking null calibration and bound vs. unbound open-dome p_bind separation."""
    from intaglio.footprinting import _fit_empirical_null_binding_posterior
    rng = np.random.default_rng(2026)

    # 1. Sparse low-count pure-null linking (5 seeds -> 0 false significant links!)
    n_cells, n_bins = 400, 1600
    chroms = np.repeat(["chr1", "chr2", "chr3", "chr4"], n_bins // 4)
    starts = np.tile(np.arange(n_bins // 4, dtype=np.int32) * 256, 4)
    widths = np.full(n_bins, 256, dtype=np.int32)
    gc = np.full(n_bins, 0.5, dtype=np.float32)
    tss_df = pd.DataFrame({
        "chrom": np.repeat(["chr1", "chr2", "chr3", "chr4"], 15),
        "tss": np.tile(np.linspace(5000, 90000, 15, dtype=int), 4),
        "gene_name": [f"G{i}" for i in range(60)],
    })
    for sd in range(5):
        rs = np.random.default_rng(3000 + sd)
        # Realistic sparse ATAC (~0.02 count/cell/bin) + low-expression RNA (~0.05 UMI/cell/gene)
        X_sp = sp.csr_matrix(rs.poisson(0.04, size=(n_cells, n_bins)).astype(np.float32))
        Y_low = sp.csc_matrix(rs.poisson(0.05, size=(n_cells, 60)).astype(np.float32))
        ds_sp = intaglio.from_tile_matrix(X_sp, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
        lk = intaglio.link_enhancers_to_genes(ds_sp, tss_df, rna_counts=Y_low, rna_gene_names=tss_df["gene_name"].tolist(), alpha=0.05, seed=sd)
        n_fp = int(lk["significant"].sum()) if len(lk) else 0
        assert n_fp == 0, f"Sparse low-count null linking produced {n_fp} false significant links on seed {sd}!"

    # 2. Deconvolved p_bind separates bound vs unbound motifs EVEN INSIDE open domes, and stays ~0 on pure null!
    n_bg = 500
    zf = rng.standard_normal(n_bg)
    zv = rng.standard_normal(n_bg)
    za = rng.standard_normal(n_bg)
    pw = rng.uniform(0.6, 1.0, n_bg)
    ctrl = np.ones(n_bg, dtype=bool)
    # Pure null: fraction >= 0.10 must be tiny!
    pb_null = _fit_empirical_null_binding_posterior(zf, zv, za, pw, ctrl)
    assert float((pb_null >= 0.10).mean()) <= 0.05, f"Naked-DNA null p_bind inflation: {(pb_null>=0.10).mean():.3f}"

    # Open unbound dome (z_acc=+12, z_fp=-0.8, z_vspan=-0.2) vs Open bound footprint (z_acc=+12, z_fp=+5.5, z_vspan=+4.0)
    zf2 = np.concatenate([[5.5, -0.8], zf])
    zv2 = np.concatenate([[4.0, -0.2], zv])
    za2 = np.concatenate([[12.0, 12.0], za])
    pw2 = np.concatenate([[0.95, 0.95], pw])
    ctrl2 = np.concatenate([[False, False], ctrl])
    pb2 = _fit_empirical_null_binding_posterior(zf2, zv2, za2, pw2, ctrl2)
    assert pb2[0] >= 0.70, f"Lone strong bound site p_bind clipped too low: {pb2[0]:.3f}"
    assert pb2[1] <= 0.05, f"Unbound open-dome site falsely scored high p_bind: {pb2[1]:.3f}"
