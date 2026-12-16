# INTAGLIO (`intaglio-atac`)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/intaglio/blob/main/paper/INTAGLIO.pdf)

**Zero-tuning, peak-free single-cell ATAC-seq and Multiome chromatin accessibility, Tn5-deconvolved transcription factor footprinting, and cis-regulatory linking.**

INTAGLIO replaces ad-hoc peak calling (`MACS2/3`), sequencing-depth-confounded `TF-IDF + LSI` dimensionality reduction (`Signac` / `ArchR` / `SnapATAC2`), and Monte Carlo background-peak motif scoring (`chromVAR`) with a single unified inhomogeneous Poisson point-process framework operating directly on raw Tn5 fragment files or sparse chromatin tile matrices.

## Core Architecture

1. **Zero-tuning Tn5 & GC reference physics:** Automatically detects the fragment cut-site coordinate convention (pre-shifted 10x fragments vs. unshifted BAM coordinates) from empirical 9-bp palindromic Tn5 cleavage information content, fits a leave-one-chromosome-out hierarchical $k$-mer (`k=6/8` cross-validated on shared $k_{\max}$ categories) + 21-bp flanking dinucleotide cleavage bias model, and fits per-cell Empirical-Bayes Stieltjes degree-3 fragment-GC tilts via strictly convex Newton-Raphson MLE.
2. **Depth-invariant embedding & zero-drift online `transform()`:** Aggregates molecules onto disjoint enhancer tiles with continuous marginal-count enrichment weights, estimates biological covariance via Rao–Blackwell hollow U-statistics with squared Gauss–Markov depth weights, and selects embedding dimensionality automatically by converging a 4-draw Rademacher-Hollow mirror-null spectral edge with symmetric Lanczos iteration (no arbitrary `n_comps`, no `drop-dim-1` heuristic, and `K* = 0` on pure noise). Produces Empirical-Bayes coordinates, Same-State Log-Bayes-Factor neighbor graphs, and frozen zero-drift `transform()` projections scaling cleanly to **1,000,000+ cells** via chunked streaming.
3. **Continuous multi-scale peak-free differential accessibility:** Two-stage Rivera–Walther continuous interval scan using exact signed Binomial Generalized Likelihood Ratios with Dümbgen–Spokoiny scale calibration, cell- or donor-level sandwich dispersion verification (supporting both paired within-donor and nested case-control donor designs), and pooled Barber–Candès `+1` mirror-knockoff FDR control.
4. **Tn5-deconvolved TF footprinting, analytical motif deviations, and `nomos` GRN prior export:** Base-pair $b$-weighted dome-immune steric occlusion filter combined with 2D $(t_L, t_R)$ V-plot short-fragment spanning excess and continuous Empirical-Null local FDR occupancy probabilities (`p_bind`); analytical decoy-calibrated single-cell motif deviation z-scores without peak calling or Monte Carlo sampling; and unsmoothed trans-chromosome-calibrated enhancer-to-gene cis-linking exporting calibrated Noisy-OR `TF × Gene` priors directly for [`nomos-grn`](https://pypi.org/project/nomos-grn/).

---

## Benchmarks

### 1. Chromatin Embedding & 10× Sequencing-Depth Invariance

![INTAGLIO Embedding and 10x Depth Invariance](figures/fig1_embedding_depth_invariance.png)

All five public 10x Genomics Multiome atlases were evaluated on **100% of nuclei** (zero subsampling) against independent ground-truth labels derived strictly from the paired RNA modality. Three human atlases (`PBMC 3k`, `Adult Human Brain 3k`, `Lymph Node Lymphoma 14k`) were held out strictly untouched during method development.

| Atlas (Nuclei) | Split | INTAGLIO $K^*$ (auto) | INTAGLIO 15-NN Purity | SnapATAC2 | SnapATAC2 (drop 1) | TF-IDF + LSI (drop 1) | INTAGLIO Rare Purity | SnapATAC2 Rare | LSI Rare |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human PBMC 10k (11,898) | Benchmark | 29 | **0.890** | 0.883 | 0.884 | 0.861 | **0.357** | 0.354 | 0.291 |
| Human PBMC 10k, 10× depth stress | Benchmark | 9 | **0.848** | 0.837 | 0.837 | 0.832 | **0.312** | 0.275 | 0.253 |
| Mouse Brain E18 (4,878) | Benchmark | 31 | **0.841** | 0.829 | 0.839 | 0.789 | **0.694** | 0.653 | 0.528 |
| Human PBMC 3k (2,711) | Held-out | 12 | 0.885 | 0.883 | **0.888** | 0.841 | 0.969 | **0.987** | 0.838 |
| Adult Human Brain 3k (3,233) | Held-out | 14 | **0.688** | 0.664 | 0.665 | 0.614 | **0.702** | 0.631 | 0.349 |
| Human Lymph Node 14k (14,645) | Held-out | 20 | 0.563 | **0.568** | 0.562 | 0.541 | **0.735** | 0.571 | 0.216 |

Under 10× sequencing-depth heterogeneity (half of PBMC 10k nuclei thinned to 10% fragments), INTAGLIO achieves a shallow-to-deep 15-NN mixing ratio of **1.07** (ideal = 1.00; Same-State log-BF mixing **0.97**), compared to **0.14** for SnapATAC2, **0.20** for SnapATAC2 with dimension 1 dropped, and **0.12** for TF-IDF + LSI with dimension 1 dropped.

---

### 2. Peak-Free Rare-Cell DA, ENCODE3 TF Binding Recovery & Null Calibration

![INTAGLIO Peak-Free DA, ENCODE3 Footprinting, Motif Deviations, and Null Calibration](figures/fig2_peakfree_da_footprinting_motifs.png)

- **Rare-cell enhancers missed by bulk peak calling:** On PBMC 10k, INTAGLIO recovers **3,676** gained elements in 0.46% pDCs (`n = 55` cells) of which **1,306 (35.5%)** fall completely outside bulk `MACS3 3.1.0` peaks (`112,506` peaks), and **5,305** gained elements in 0.78% plasma cells (`n = 93` cells) of which **1,910 (36.0%)** fall outside bulk `MACS3` peaks, hitting canonical marker loci (`LILRA4`, `CLEC4C`, `IL3RA`, `PLD4`, `GZMB`, `SPIB`, `MZB1`, `XBP1`, `JCHAIN`, `IRF4`, `DERL3`, `TNFRSF17`). Matched-size shuffled-label nulls return **0** false discoveries across PBMC 10k (`n = 55`), Mouse Brain E18 (`n = 22`), and held-out Adult Human Brain 3k (`n = 64`).
- **Genome-wide ENCODE3 ChIP-seq TF binding recovery (`5.9M` motif sites across 23 human chromosomes, 19 immune TFs):** INTAGLIO achieves a mean AUROC of **0.696** (AUPRC **0.221**, `CTCF` AUPRC **0.708**), outperforming local chromatin accessibility alone (**0.677**) and PWM motif matching alone (**0.584**).
- **Single-cell motif deviations without peaks:** Across 13 canonical immune lineage TFs on PBMC 10k, INTAGLIO's peak-free analytical decoy-calibrated z-scores outperform peak-based `chromVAR` (`n_bg = 50`) on **7 of 13 TFs** (e.g., `EBF1` 0.928 vs. 0.743, `CEBPB` 0.985 vs. 0.982, `TBX21` 0.958 vs. 0.933, `EOMES` 0.954 vs. 0.931, `RUNX3` 0.794 vs. 0.716, `LEF1` 0.871 vs. 0.821), while peak-based `chromVAR` leads the 13-TF mean (**0.839** vs. **0.817**) primarily on AT-rich motifs (`GATA3`, `TCF4`).
- **Null calibration:**
  - Embedding pure noise across `max_rank` in `{20, 36, 48, 100, 200}`: **0/40** spurious dimensions (`K* = 0`); 16× GC skew + 10× depth null: `K* = 0`.
  - DA shuffled-label global null (`alpha = 0.05`): **3/120** (2.5%) runs with any false discovery; paired within-donor null across 10%/50%/90% group splits: **1/40** (2.5%), **0/40** (0.0%), **2/40** (5.0%); single-donor outlier null: **0** false discoveries.
  - Enhancer–gene linking pure nulls (Multiome and ATAC-only, including sparse low-count regimes): **0/22** runs with false links.
  - Naked-DNA 30× Tn5-bias-only footprinting null: **0.0%** false footprints.

---

### 3. Million-Cell Streaming Scale & Zero-Drift Online Projection

![INTAGLIO 1,000,000-Cell Scaling and Unified Architecture](figures/fig3_million_cell_scaling_architecture.png)

On a synthetic 8-type sparse chromatin benchmark (`200,000` elements, `566.25` nonzeros/cell), INTAGLIO fits **1,000,000 cells** (`566.25M` nonzeros) in **199.1 s** on a single NVIDIA H100 GPU with bounded chunk-streaming peak VRAM of **2.40 GB** (`27.6 GB` host RSS), **100.0%** 8-type 15-NN purity, and zero-drift online `transform()` at **31,465 cells/s** (`31.8 µs/cell`, reference drift `0.0`). On all five real public atlases, unseen 20% held-out nuclei project with `< 10^-6` reference drift.

---

## Installation

INTAGLIO is pure-CPU installable with zero hard GPU dependency (automatically compiling its native C++20/OpenMP core on first import when `g++`/`clang++` and `zlib` are available, or falling back transparently to NumPy/SciPy with a runtime warning). Optional PyTorch CUDA acceleration is used automatically when available.

```bash
pip install intaglio-atac
# Optional GPU acceleration:
pip install "intaglio-atac[gpu]"
# Optional direct GRN integration:
pip install "intaglio-atac[grn]"
```

## Quick Start

```python
import intaglio

# 1. Stream raw 10x fragments.tsv.gz directly (zero peak calling!)
model = intaglio.Intaglio(device="auto")
ds = model.ingest(
    frag_path="atac_fragments.tsv.gz",
    barcodes=barcodes,
    chrom_sizes="hg38.chrom.sizes",
    fasta_path="hg38.fa",
)

# 2. Depth-invariant embedding (automatic rank K*) & zero-drift online projection
emb = model.fit_embedding()
Z = emb.embedding                       # (n_cells, K*)
Z_new = emb.transform(X_unseen_leaves)  # zero-drift online projection
emb.save("pbmc_intaglio_model")

# 3. Continuous multi-scale peak-free differential accessibility (supports paired/nested donors)
da = model.differential_accessibility(
    group_a=(cell_types == "pDC"),
    donor_labels=donors,   # optional: supports both paired within-donor & case-control designs
    alpha=0.05,
)

# 4. Auto-shifted Tn5-deconvolved TF footprinting & peak-free motif deviations
tn5 = model.fit_tn5_bias()
motifs = intaglio.parse_meme_motifs("JASPAR2024_CORE_vertebrates.meme")
sites_df, tf_summary = model.footprint(motifs)

A_real, A_dec, motif_names = intaglio.build_leaf_motif_matrices(ds, motifs, fasta_path="hg38.fa")
motif_z = intaglio.compute_motif_deviations(ds, A_real, motif_names, leaf_decoy_affinity=A_dec)

# 5. Enhancer-to-gene linking & calibrated Noisy-OR prior export for nomos
links_df = model.link_genes(tss_df, rna_counts=X_rna, rna_gene_names=gene_names)
prior_df = model.to_nomos_prior(links_df, sites_df)
# import nomos
# grn = nomos.Nomos().fit(X_rna_dense, gene_names=gene_names, tf_names=tf_names, prior=prior_df)
```

---

## Constant Audit (Zero Dataset-Specific Tuning Knobs)

INTAGLIO eliminates dataset-specific tuning knobs (`n_features`, `n_comps`, `drop-dim-1`, MACS peak bandwidth/q-value, `n_bg` background peaks, `±250 kb` cis cutoffs). The remaining fixed physical, statistical, and computational constants are documented transparently below:

| Constant | Value | Origin / Role |
|---|---|---|
| Tn5 steric kernel width | `4.5 bp` | Physical half-width of the 9-bp Tn5 homodimer cleavage complex |
| Diploid repeat ceiling | `max(2, ceil(20 * mean_per_bin))` | Exact diploid ploidy (`2`) on sparse whole-genome scATAC; scales linearly on denser tile matrices |
| GC partition bins | `16` quantiles, degree `3` | Orthonormal Stieltjes cubic basis over non-negative empirical GC quantile bins |
| Mirror-null draws & $TW_1$ factor | `4` draws, `1 + 3 N^{-2/3}` | Converged Lanczos Rademacher-Hollow edge with Johnstone finite-sample Tracy-Widom margin |
| Embedding safety rank ceiling | `max_rank = 48` | Upper safety cap; real atlases self-stop automatically below this ceiling (`K* = 9–31`) |
| Pooled DA mirror knockoffs | `n_mirrors = 20` | Exact Barber–Candès `+1` exchangeability resolution (`1 / (20 + 1) = 4.76% <= 5%`) |
| Nominal FDR level | `alpha = 0.05` | User-specified statistical error target |
| PWM match threshold | `Phi^{-1}(1 - 1e-4)` | Standard information-theoretic motif scan threshold |

---

## Honest Limitations

- **Single-cell motif deviations on AT-rich motifs:** Peak-free analytical motif deviations beat peak-based `chromVAR` on 7 of 13 canonical immune TFs (`EBF1`, `CEBPB`, `TBX21`, `EOMES`, `RUNX3`, `LEF1`, `TCF7`), but trail `chromVAR` on strongly AT-rich motifs (`GATA3`, `TCF4`), leaving the 13-TF mean at `0.817` vs. `0.839`.
- **Marginal trans-chromosome E-G linking on strongly clustered multi-lineage atlases:** Using strict empirical trans-chromosome p-values guarantees `0` false discoveries on pure nulls (both Multiome and ATAC-only), but on strongly partitioned 12-lineage tissues like PBMC 10k, cross-chromosome lineage co-accessibility populates the trans tail up to `z ~ 40`, making marginal unadjusted trans-null BH overly conservative (`0` marginal links at `q <= 0.05` on unstratified PBMC 10k despite `z_link` up to `42.5` at `MS4A1`/`PAX5`/`CD79A`/`NKG7`). Running `link_enhancers_to_genes` within a lineage or supplying candidate regulatory elements from a lineage contrast recovers strong cis links cleanly.
- **Extreme-scale pure-noise edge:** On pure unstructured noise at `N >= 10,000` cells, slight right-skew of the observed hollow spectrum relative to the sign-symmetric mirror can occasionally retain `K* = 1` (~1 in 6 runs), shrunk close to zero by Empirical Bayes.
- **1,000,000-cell scaling benchmark:** The 1M-cell timing and VRAM numbers (`199.1 s`, `2.40 GB` VRAM) were measured on a synthetic replicated 8-type sparse chromatin matrix (`566.25M` nonzeros); real 1M-cell biological atlases with higher feature diversity may have larger host RSS and wall time proportional to `nnz`.

---

## License & Citation

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
