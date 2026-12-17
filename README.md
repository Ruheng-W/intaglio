# INTAGLIO (`intaglio-atac`)

[![Paper (v0.1.0 preprint)](https://img.shields.io/badge/Paper-v0.1.0_PDF-b31b1b.svg)](paper/INTAGLIO.pdf)


https://github.com/user-attachments/assets/a77735ed-8e04-4863-ae24-bb29bc1da9e8

**Zero-tuning, peak-free single-cell ATAC-seq and Multiome chromatin accessibility, Tn5-deconvolved transcription factor footprinting, and cis-regulatory linking.**

INTAGLIO replaces ad-hoc peak calling (`MACS2/3`), sequencing-depth-confounded `TF-IDF + LSI` dimensionality reduction (`Signac` / `ArchR` / `SnapATAC2`), and Monte Carlo background-peak motif scoring (`chromVAR`) with a single unified inhomogeneous Poisson point-process framework operating directly on raw Tn5 fragment files or sparse chromatin tile matrices.

## What's New in v0.2.0

- **Peak-free single-cell motif deviations now beat `chromVAR`-style peak scoring by +4.66 pp (`0.885` vs. `0.839` across 13 immune lineage TFs):** `compute_motif_deviations` now conditions directly on each cell's observed open-weighted fragment mass across 8 log-accessibility strata while fitting a smooth per-cell cubic Stieltjes exponential-family GC tilt across 16 GC bins inside every accessibility stratum, with zero-mean decoy centering and automatic within-stratum decoy augmentation. This closes the v0.1.0 AT-rich and GC-extreme gaps (`GATA3`: `0.432 -> 0.802` vs. `0.745`; `TCF4`: `0.705 -> 0.928` vs. `0.908`) and substantially reduces promoter-class FRiP null inflation (`std = 0.99–1.11`, `0.3–0.7%` beyond `|z| > 3` on single-class shifts and `std = 1.43`, `2.8%` on two-group ×3 contrasts, down from `std = 3.3–4.5` in v0.1.0).
- **Large-$N$ pure-noise spectral edge calibration (`0/444` spurious dimensions across `N = 200..20,000` for tile-rate spread up to lognormal $\sigma = 1.0$):** Replaced the 1D $N^{-2/3}$ Tracy–Widom factor with the 2D Johnstone hollow Marchenko–Pastur relative edge width depending smoothly on both $(N, P)$ and tighter positive-edge Lanczos convergence (`tol = 3e-4`, `max_steps = 40`), removing the ~1-in-6 spurious `K* = 1` edge skew at $N \ge 10{,}000$ under moderate rate heterogeneity with zero $N$-threshold switches and zero regression across all five real atlases (see Honest Limitations for heavy-tailed $\sigma = 1.5$ rates).
- **Linking calibration, nucleosome-periodicity null fix & zero-compiler fallback:** `link_enhancers_to_genes` now applies per-gene trans-null standardization, pure empirical trans-chromosome p-values (`n_trans_per_gene = 5000`, zero parametric tail extrapolation), and distance-weighted Benjamini–Hochberg FDR—lifting 6-lineage planted recall from `1%` to `75%` (`0.048` realized FDR and `99%` recall on unclustered planted links, `0.056` in 6-lineage simulations, `0/60` on pure nulls, `0/59` on ATAC-only nulls, and `0/10` in cell-permuted PBMC 3k nulls); on whole unstratified PBMC 3k the strongest immune cis candidates (`DERL3`, `IGLC3`, `PHLDA3`, `IGKC`) reach `q = 0.03–0.12` depending on the trans-draw seed (`0` or `1` link at `q <= 0.05`; v0.1.0: `q = 0.22`). `infer_fragment_physics` now requires a two-sided valley prominence (`>1.15×`, `z >= 5.0`) so flat uniform length distributions return `has_nucleosome_periodicity=False`. `ingest_fragments` now falls back cleanly to pure-Python gzip streaming with matching overlap-collision counting when no C++20 compiler is available, alongside `cibuildwheel` Linux/macOS wheel publishing.
- **Numerically hardened `p_bind` occupancy posterior:** NaN/±inf-safe isotonic prediction, robust scale `max(0.5, min(std, IQR / 1.349))` Silverman bandwidth, `[q0.1%, q99.9%]` quantile-bounded KDE grid with analytic normal tail extension, and `float64` `p_bind` + `occupancy_score` outputs preventing extreme-outlier bandwidth collapse and `float32` saturation ties.

---

## Core Architecture

1. **Zero-tuning Tn5 & GC reference physics:** Automatically detects the fragment cut-site coordinate convention (pre-shifted 10x fragments vs. unshifted BAM coordinates) from empirical 9-bp palindromic Tn5 cleavage information content, fits a leave-one-chromosome-out hierarchical $k$-mer (`k=6/8` cross-validated on shared $k_{\max}$ categories) + 21-bp flanking dinucleotide cleavage bias model, and fits per-cell Empirical-Bayes Stieltjes degree-3 fragment-GC tilts via strictly convex Newton-Raphson MLE.
2. **Depth-invariant embedding & zero-drift online `transform()`:** Aggregates molecules onto disjoint enhancer tiles with continuous marginal-count enrichment weights, estimates biological covariance via Rao–Blackwell hollow U-statistics with squared Gauss–Markov depth weights, and selects embedding dimensionality automatically by converging a 4-draw Rademacher-Hollow mirror-null positive upper spectral edge with symmetric Lanczos iteration scaled by the 2D Johnstone hollow Tracy–Widom relative width. Produces Empirical-Bayes coordinates, Same-State Log-Bayes-Factor neighbor graphs, and frozen zero-drift `transform()` projections scaling cleanly to **1,000,000+ cells** via chunked streaming.
3. **Continuous multi-scale peak-free differential accessibility:** Two-stage Rivera–Walther continuous interval scan using exact signed Binomial Generalized Likelihood Ratios with Dümbgen–Spokoiny scale calibration, cell- or donor-level sandwich dispersion verification (supporting both paired within-donor and nested case-control donor designs), and pooled Barber–Candès `+1` mirror-knockoff FDR control.
4. **Tn5-deconvolved TF footprinting, peak-free motif deviations, and `nomos` GRN prior export:** Base-pair $b$-weighted dome-orthogonalized steric occlusion filter combined with 2D $(t_L, t_R)$ V-plot short-fragment spanning excess and numerically hardened Empirical-Null local FDR (`p_bind`); peak-free accessibility-stratified cubic-GC analytical motif deviation z-scores without peak calling or Monte Carlo sampling; and unsmoothed trans-chromosome-calibrated enhancer-to-gene cis-linking exporting calibrated Noisy-OR `TF × Gene` priors directly for [`nomos-grn`](https://pypi.org/project/nomos-grn/).

---

## Benchmarks

### 1. Chromatin Embedding & 10× Sequencing-Depth Invariance

![INTAGLIO Embedding and 10x Depth Invariance](figures/fig1_embedding_depth_invariance.png)

All five public 10x Genomics Multiome atlases were evaluated on **100% of nuclei** (zero subsampling) against independent ground-truth labels derived strictly from the paired RNA modality. Three human atlases (`PBMC 3k`, `Adult Human Brain 3k`, `Lymph Node Lymphoma 14k`) were held out strictly untouched during method development. 2D scatter visualizations in Figure 1 are rendered with `MERIDIAN`.

| Atlas (Nuclei) | Split | INTAGLIO $K^*$ (auto) | INTAGLIO 15-NN Purity | SnapATAC2 | SnapATAC2 (drop 1) | TF-IDF + LSI (drop 1) | INTAGLIO Rare Purity | SnapATAC2 Rare | LSI Rare |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human PBMC 10k (11,898) | Benchmark | 29 | **0.889** | 0.883 | 0.884 | 0.861 | **0.357** | 0.354 | 0.291 |
| Human PBMC 10k, 10× depth stress | Benchmark | 10 | **0.849** | 0.837 | 0.837 | 0.832 | **0.313** | 0.275 | 0.253 |
| Mouse Brain E18 (4,878) | Benchmark | 31 | **0.841** | 0.829 | 0.839 | 0.789 | **0.695** | 0.653 | 0.528 |
| Human PBMC 3k (2,711) | Held-out | 12 | 0.885 | 0.883 | **0.888** | 0.841 | 0.971 | **0.987** | 0.838 |
| Adult Human Brain 3k (3,233) | Held-out | 14 | **0.687** | 0.664 | 0.665 | 0.614 | **0.704** | 0.631 | 0.349 |
| Human Lymph Node 14k (14,645) | Held-out | 21 | 0.563 | **0.568** | 0.562 | 0.541 | **0.738** | 0.571 | 0.216 |

Under 10× sequencing-depth heterogeneity (half of PBMC 10k nuclei thinned to 10% fragments), INTAGLIO achieves a shallow-to-deep 15-NN mixing ratio of **1.06** (ideal = 1.00; Same-State log-BF mixing **0.97**), compared to **0.14** for SnapATAC2, **0.20** for SnapATAC2 with dimension 1 dropped, and **0.12** for TF-IDF + LSI with dimension 1 dropped.

---

### 2. Peak-Free Rare-Cell DA, Motif Deviations, Footprinting & Null Calibration

![INTAGLIO Peak-Free DA, Motif Deviations, Footprinting, and Null Calibration](figures/fig2_peakfree_da_footprinting_motifs.png)

- **Single-cell motif deviations without peaks (`+4.66 pp` ahead of `chromVAR`-style peak scoring):** Across 13 canonical immune lineage TFs on PBMC 10k, INTAGLIO v0.2.0's peak-free accessibility-stratified cubic-GC analytical z-scores achieve a mean AUROC of **0.885** vs. **0.839** for a textbook Python `chromVAR`-style implementation (`n_bg = 50` GC- and accessibility-matched background peaks on 10x Cell Ranger ARC peaks), winning **9 of 13 TFs** and tying `SPI1` (`0.962` vs. `0.962`) and `CEBPB` (`0.981` vs. `0.982`), including strong gains on AT-rich `GATA3` (**0.802** vs. 0.745), GC-rich `TCF4` (**0.928** vs. 0.908), `EBF1` (**0.925** vs. 0.743), `RUNX3` (**0.841** vs. 0.716), `LEF1` (**0.896** vs. 0.821), `TCF7` (**0.950** vs. 0.891), `TBX21` (**0.974** vs. 0.933), `EOMES` (**0.972** vs. 0.931), and `IRF4` (**0.883** vs. 0.862).
- **Rare-cell enhancers missed by bulk peak calling:** On PBMC 10k, INTAGLIO recovers **3,676** gained elements in 0.46% pDCs (`n = 55` cells) of which **1,306 (35.5%)** fall completely outside bulk `MACS3 3.1.0` peaks (`112,506` peaks), and **5,305** gained elements in 0.78% plasma cells (`n = 93` cells) of which **1,910 (36.0%)** fall outside bulk `MACS3` peaks, hitting canonical marker loci (`LILRA4`, `CLEC4C`, `IL3RA`, `PLD4`, `GZMB`, `SPIB`, `MZB1`, `XBP1`, `JCHAIN`, `IRF4`, `DERL3`, `TNFRSF17`). Matched-size shuffled-label nulls return **0** false discoveries across PBMC 10k (`n = 55`), Mouse Brain E18 (`n = 22`), and held-out Adult Human Brain 3k (`n = 64`).
- **Genome-wide ENCODE3 ChIP-seq TF binding recovery (`3,352,533` evaluated sites with `total_cuts >= 5` out of `5,905,294` scanned sites across 23 chromosomes, 19 immune TFs):** On controlled 12× convex enhancer dome simulations, dome-orthogonalized `z_fp` achieves `AUROC >= 0.95` and `0.0%` false footprints on naked-DNA 30× Tn5-bias nulls. On genome-wide PBMC 10k scATAC (where median evaluated sites have ~10 total cuts across 131 bp), standalone `p_bind` achieves mean AUROC **0.522** (on the chr19–22 5-TF subset, CTCF `z_vspan` AUROC is **0.620** and the real-minus-decoy `p_bind` margin is **+0.059**), while a composite combining `p_bind` + local accessibility + PWM achieves **0.695** (`0.6946`, AUPRC **0.221**) vs. local accessibility alone **0.677** (AUPRC **0.219**) and PWM alone **0.584** (AUPRC **0.145**). Matched ablation shows accessibility + PWM alone without `p_bind` reaches **0.713** AUROC (**0.231** AUPRC), reflecting the low per-base coverage of 11,898-cell scATAC relative to deep bulk DNase/ATAC-seq (see Honest Limitations below).
- **Null calibration:**
  - Embedding pure noise (`N = 200..20,000`, `P = 3,000..60,000`, `max_rank = 8..128`, GPU & CPU, tile-rate spread up to lognormal $\sigma = 1.0$): **0/444** spurious dimensions (`K* = 0`), plus **0/20** on `N = 10,000` uniform & inhomogeneous nulls and `K* = 0` on 16× GC skew + 10× depth nulls.
  - Motif deviations: top-10% ×3 promoter-class step-function null `std = 0.99–1.11`, `0.3–0.7%` beyond `|z| > 3` (`std = 1.43`, `2.8%` on two-group ×3 contrasts, down from `3.3–4.5` in v0.1.0); continuous 16× GC skew single-motif `std = 0.955`, `diff = -0.115`; ultra-sparse 15 frags/cell `mean = -0.0002, std = 0.990`.
  - DA shuffled-label global null (`alpha = 0.05`): **3/120** (2.5%) runs with any false discovery; paired within-donor null across 10%/50%/90% group splits: **1/40** (2.5%), **0/40** (0.0%), **2/40** (5.0%); single-donor outlier null: **0** false discoveries.
  - Enhancer–gene linking pure nulls (Multiome and ATAC-only, including sparse low-count regimes): **0/22** runs with false links.
  - Naked-DNA 30× Tn5-bias-only footprinting null: **0.0%** false footprints; unbound 12× convex enhancer domes (`0.5×–6×` depth): **0–0.7%** at `p_bind >= 0.5`.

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
```

---

## Constant Audit (Zero Dataset-Specific Tuning Knobs)

INTAGLIO eliminates dataset-specific tuning knobs (`n_features`, `n_comps`, `drop-dim-1`, MACS peak bandwidth/q-value, `n_bg` background peaks, `±250 kb` cis cutoffs). Every remaining fixed physical, statistical, and numerical constant is documented transparently below:

| Constant | Value | Origin / Role |
|---|---|---|
| Tn5 steric kernel width | `4.5 bp` | Physical half-width of the 9-bp Tn5 homodimer cleavage complex |
| Diploid repeat ceiling | `max(2, ceil(20 * mean_per_bin))` | Exact diploid ploidy (`2`) on sparse whole-genome scATAC; scales linearly on denser tile matrices |
| Embedding GC partition | `16` quantiles, degree `3` | Orthonormal Stieltjes cubic basis over non-negative empirical GC quantile bins |
| Motif-deviation 2D quadrature | `8` log-acc strata × `16` GC bins, degree `3` | Direct per-cell count conditioning on accessibility strata with cubic Stieltjes GC tilt inside each stratum (`lam_eb = 0.25`, logits clipped `±12`, Newton step cap `±1.5`, decoy target `>= 16`) |
| Mirror-null draws & 2D $TW_1$ margin | `4` draws, `1 + 3.5 * tw_rel(N, P)` | Converged positive-edge Lanczos (`tol = 3e-4`, `max_steps = 40`) scaled by the 2D Johnstone hollow Marchenko–Pastur Tracy–Widom relative edge width |
| Embedding safety rank ceiling | `max_rank = 48` | Upper safety cap; real atlases self-stop automatically below this ceiling (`K* = 10–31`) |
| Pooled DA mirror knockoffs | `n_mirrors = 20` | Exact Barber–Candès `+1` exchangeability resolution (`1 / (20 + 1) = 4.76% <= 5%`) |
| Footprinting KDE grid & floors | `512` pts on `[q0.1%, q99.9%]`, `s_scale >= 0.5`, `bw >= 0.30` | Robust IQR Silverman KDE with analytic normal tail extension and empirical density floor `1 / (N * bw * sqrt(2*pi))` |
| Nucleosome periodicity prominence | `> 1.15×` both valleys, `z >= 5.0` | Two-sided Poisson prominence test on smoothed fragment-length histogram |
| Linking trans null & distance weights | `n_trans_per_gene = 5000`, `eps = 0.01` | Pure empirical trans-chromosome p-values with distance-weighted Benjamini–Hochberg FDR |
| Nominal FDR level & PWM threshold | `alpha = 0.05`, `Phi^{-1}(1 - 1e-4)` | User-specified statistical error target and standard information-theoretic motif scan threshold |

---

## Honest Limitations

- **Standalone `p_bind` on sparse scATAC vs. deep bulk ATAC-seq:** On controlled 12× enhancer domes, INTAGLIO's steric occlusion filter separates bound vs. unbound motifs (`AUROC >= 0.95`) with `0.0%` false footprints on naked-DNA 30× Tn5 nulls and `0–0.7%` false calls on unbound dome summits. However, on genome-wide 11,898-cell PBMC 10k scATAC (`3,352,533` evaluated sites, median ~10 cuts/131-bp window), per-base coverage limits standalone `p_bind` to `0.522` AUROC across 19 ENCODE3 TFs, column-shuffled decoy motifs are still called at `p_bind >= 0.5` at ~19% in the most-open chromatin quintile vs. 2–4% elsewhere, and a matched ablation shows accessibility + PWM alone (`0.713` AUROC / `0.231` AUPRC) outperforms adding `p_bind` (`0.695` / `0.221`). True per-base TF footprinting requires deeper pseudobulk coverage (~100M+ fragments per cell type) than a single 10k-cell PBMC dataset provides.
- **Heavy-tailed pure-noise embedding edge:** While pure-noise matrices with tile-rate spread up to lognormal $\sigma = 1.0$ return `K* = 0` in `444/444` runs across `N = 200..20,000`, strongly heavy-tailed pure-noise rates ($\sigma = 1.5$) still produce a spurious depth axis (`K* = 1`) in `38/66` runs (7–9/10 at `P = 3,000`, 1/6 at `N = 10,000`) due to differential truncation at the diploid repeat cap.
- **Motif-deviation comparator & extreme GC skew:** Our PBMC 10k motif comparator is a textbook Python `chromVAR`-style implementation (`n_bg = 50` GC- and accessibility-matched background peaks on 10x ARC peaks) rather than the Bioconductor R package. Under extreme 16× continuous GC skew between cell groups, residual motif-group mean shifts are reduced from `>1.1` (v0.1.0) to up to `~0.3` z; on a two-group ×3 promoter-class contrast, z std is `1.43` (down from `3.3–4.5` in v0.1.0).
- **Marginal trans-chromosome E-G linking on strongly clustered multi-lineage atlases:** Per-gene trans standardization and distance-weighted BH on pure empirical trans-chromosome p-values (`n_trans_per_gene = 5000`) recover strong cis links (`75%` recall and `0.056` realized FDR in 6-lineage simulations vs. `0.05` nominal; `99%` recall and `0.048` FDR on unclustered planted links; `0/60` on pure nulls and `0/10` on cell-permuted PBMC 3k); on whole unstratified PBMC 3k the strongest immune cis candidates (`DERL3`, `IGLC3`, `PHLDA3`, `IGKC`) reach `q = 0.03–0.12` depending on the trans-draw seed (`0` or `1` link at `q <= 0.05`; v0.1.0: `q = 0.22`), as cross-chromosome lineage co-accessibility makes whole-tissue marginal trans-nulls conservative compared to within-lineage linking.
- **1,000,000-cell scaling benchmark:** The 1M-cell timing and VRAM numbers (`199.1 s`, `2.40 GB` VRAM) were measured on a synthetic replicated 8-type sparse chromatin matrix (`566.25M` nonzeros); real 1M-cell biological atlases with higher feature diversity may have larger host RSS and wall time proportional to `nnz`.

---

## License & Citation

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
