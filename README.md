# INTAGLIO (`intaglio-atac`)

[![Paper (v0.1.0 preprint)](https://img.shields.io/badge/Paper-v0.1.0_PDF-b31b1b.svg)](paper/INTAGLIO.pdf)


https://github.com/user-attachments/assets/a77735ed-8e04-4863-ae24-bb29bc1da9e8

**Zero-tuning, peak-free single-cell ATAC-seq and Multiome chromatin accessibility, Tn5-deconvolved transcription factor footprinting, and cis-regulatory linking.**

INTAGLIO replaces ad-hoc peak calling (`MACS2/3`), sequencing-depth-confounded `TF-IDF + LSI` dimensionality reduction (`Signac` / `ArchR` / `SnapATAC2`), and Monte Carlo background-peak motif scoring (`chromVAR`) with a single unified inhomogeneous Poisson point-process framework operating directly on raw Tn5 fragment files, `AnnData` (`.h5ad`), paired-end BAMs, or sparse chromatin tile matrices.

## What's New in v0.4.0 (Exact Nulls, Localization & Parity Release)

- **Odd-Centered 9-bp Tn5 Homodimer Parity Fix & Openness-Stratified Decoy Footprinting:**
  - Switches default `k_core` candidates from `(6, 8)` to strictly centered odd **`(7, 9)`** (`[x - 4 .. x + 4]` inclusive, matching the canonical 9-bp Tn5 homodimer palindrome and `log_dinuc` mask `[10 - half_k : 10 + (k - half_k) - 1]` with zero gap or overlap), improving held-out `chr22` LOCO log-likelihood per cut on PBMC 10k from **`1.0776`** (`k = 8`) to **`1.1746`** (`k = 9`, **`+0.0970` nats/cut**, `alpha_k`: `1.30 -> 0.70`).
  - Computes the exact paired-end Campbell Poisson variance `V_frag` (accounting for both-ends-in-window fragment covariance) inside `intaglio_footprint_sites_chrom`, and calibrates `p_bind` against **openness-stratified column-shuffled decoy motifs** (`use_decoy_null=True` by default, up to 10 openness strata; falls back to theoretical `N(0, 1 + bw^2)` below 50 decoys).
  - On PBMC 10k `chr19–22` across 19 ENCODE3 immune TFs (`7.2 s` including matched decoys), standalone `p_bind` AUROC rises from **`0.4958`** (v0.3.0) to **`0.5383`** (**`+4.25 pp`**; `total_cuts >= 50`: `0.5269 -> 0.5470`), and composite rank-sum `acc + PWM + p_bind` rises from **`0.6116`** to **`0.6354`** (**`+2.38 pp`**), though unweighted rank-sum `acc + PWM` alone remains **`0.6473`** (`14/19` TFs lower when adding `p_bind` with equal weight on sparse scATAC). On the 5-TF (`CTCF`, `SPI1`, `RUNX3`, `IRF4`, `ELF1`) held-out decoy quantile check (`chr19–22`), decoy `p_bind >= 0.5` stays at **`<= 0.9%`** across all 7 openness quantiles (max `0.87%`, `0.0%` in the top 1% most-open sites).
- **Minimal-Significant-Interval (NOT) Element Calling + Pythagorean Homogeneity Merge:**
  - `call_accessible_elements()` now orders candidates by **width ascending** (Rivera–Walther / Narrowest-Over-Threshold minimal intervals), merges strictly adjacent (`e_I == s_J`) homogeneous Pass-1 intervals via the exact Pythagorean Poisson–Binomial split identity (`2*GLR_Bin <= 2*log(e * L_eff / w_{I u J})`, never bridging dead background gaps), computes the 10-kb local background strictly over non-outlier bins, and runs a Pass-2 residual rescan with Pass-1 bins masked.
  - On PBMC 10k, genome-wide coverage drops from **`30.82%`** of hg38 (`140,160` calls, median `2,560 bp`, **`71.1%`** of covered bases in `>= 10 kb` regions) to **`12.21%`** unique union coverage (`12.24%` summed across calls, `451,538` calls, median **`512 bp`**, **`1.0%`** in `>= 10 kb` regions, `14.4 s`), raising base-pair precision vs. 10x Cell Ranger ARC peaks (`3.94%` of hg38) from **`0.122`** to **`0.262`** (**`2.15×`**) and F1 from **`0.217`** to **`0.397`** (**`1.83×`**; recall `0.957 -> 0.812`), while keeping **`0/5`** false calls across uniform Poisson nulls (`lambda = 0.5..100`) and recovering `3/3` exact `512-bp` enhancers inside 15 kb and `10/10` exact `768-bp` peaks.
  - Adds a resolution-gated Westfall–Young global-null top-hit floor `(1 + sum_m 1[max_m >= s_o[0]]) / (M + 1)` to `_pooled_permutation_qvalues()` whenever `1 / (M + 1) <= alpha`.
- **FWL-Orthogonalized Enhancer–Gene Linking, Heteroskedastic Poisson Sandwich Variance & True Local FDR:**
  - `link_enhancers_to_genes()` projects out an orthonormal SVD basis `Q_Z` spanning `[1, cell_scale_gc]` (plus optional `embedding` for strictly within-state linking) and replaces the homoskedastic global-rate variance with the exact single-pass sparse heteroskedastic Poisson sandwich variance `V_hat = (r_g_perp^2)^T X_e`.
  - Replaces tail-area `p_link = 1 - qvalue` with conservative (`pi_0 = 1`) monotone distance-stratified empirical local FDR `p_link = 1 - f_0(z) / f_d(z)` (updating `to_nomos_prior` default `min_p_link` to `0.50`).
  - On whole unstratified PBMC 3k (`12,561` expressed genes, default mode), significant links at `q <= 0.05` jump from **`4`** (`3` genes, v0.3.0) to **`27`** (`18` genes, including shared-locus `CD8A`/`CD8B`, `IL7R`, `NKG7`, `BCL11B`, `JUN`, `CD79A`, `RUNX3`, `IRAK3`, `RGCC`, `PRDM2`, `NDFIP1`; **`8`** links / `5` genes under opt-in within-state `embedding` conditioning), with `0.0433` mean realized FDR at `1.000` recall across 30 planted-link seeds and `0.0518` FDR at `1.000` recall across 20 6-lineage seeds (`[0, 0, 0, 1, 0]` across 5 cell-permuted PBMC 3k nulls).
- **Diploid-Censored Poisson Saturation Null, Effective `N_eff`, Lanczos Shift & Streaming Store Chunks:**
  - Appends a compact rank-`<= 4` Fisher-Rao-weighted residual basis (fitted via converged Sinkhorn iteration on a `64 × 64` log-quantile grid in `O(1)` time in `N` and `P`, saved cleanly for zero-drift `transform()`) modeling `E[min(Poisson(d_i r_j), c)] - n_i pi_j` whenever heavy-tailed rates approach `repeat_cap`.
  - Eliminates spurious heavy-tailed pure-noise dimensions from **`12/66`** (`sigma = 1.5`) and **`48/66`** (`sigma = 2.0`) down to **`0/66`** and **`0/66`** (`0/198` total across `sigma = 1.0, 1.5, 2.0`), while preserving real-atlas purity (`PBMC 10k`: `0.8890` vs. `0.8891`, rare `0.3598` vs. `0.3619`, save/load drift `7e-09`; `10×` stress: `0.8543`, rare `0.3213`, mixing `1.076`; `Mouse Brain E18`: `K* = 34` vs. `35`, `0.8408`, rare `0.7014`; `PBMC 3k`: `0.8866`; held-out `Adult Human Brain 3k`: `0.6873`).
  - Replaces raw `n_cells` with effective sample size `N_eff = 1 / sum(omega_i^2)` in `_tw_rel`, applies a zero-cost Lanczos spectral shift `sigma_s = max(0, -lambda_min)` during indefinite hollow subspace iteration, and adds `CompactChromatinStore.from_row_chunks()` to eliminate silent `sp.vstack` full-matrix materialization inside `embedding.py`.

---

## What's New in v0.3.0 (Production-Scale & Canonicalization Release)

- **Lossless Disk-Backed `CompactChromatinStore` (`5.0 B/nnz` for `uint8 + int32` CSR+CSC):** Automatically selects the smallest lossless count dtype (`uint8` for integers `<= 255`, `uint16` for `<= 65535`, `float32` otherwise—never clipping or rounding counts) with a fast C++20 CSR→CSC transpose (`3.02 s` on `100M` nonzeros) and memory-mapped chunk streaming.
- **Atomic-Free Feature-Parallel C++20 Matvec & Dynamic VRAM Sizing:** Two-phase CSR+CSC hollow SpMM (`intaglio_hollow_spmm_csr_csc`) eliminates `omp atomic` contention, lifts the 16-thread ceiling, caches `int32` indices once, and sizes GPU residency dynamically from `torch.cuda.mem_get_info()`.
- **Production-Scale Memory & Runtime Breakthroughs (Measured Live):**
  - `compute_motif_deviations`: chunked 2D BLAS evaluation finishes **`500,000` cells × `800` motifs in `116.9 s` at `9.89 GB` peak RSS** (vs. `150–350 GB` OOM in v0.2.0).
  - `compute_gene_activity` & ATAC-only `link_enhancers_to_genes`: single sparse multiply `X @ M_tss` finishes **`100,000` cells × `20,000` genes in `0.53 s`** (vs. multi-hour CSR column slicing and `80–240 GB` dense OOM).
  - `compute_same_state_log_bf_knn`: batched GPU exact top-k when CUDA is available and `PyNNDescent` approximate neighbor retrieval on CPU above `20,000` cells (replacing `O(N^2)` brute force).
  - `footprint_tfs`: shared C++20 per-chromosome LOCO Tn5 bias track scores **`200` JASPAR motifs (`733,166` sites) on `chr22` in `5.96 s`**, with capless default scanning and optional `out_dir` per-motif `.tsv.gz` export.
- **All-Settings Completeness & Portability:**
  - Multi-sample parallel `ingest_samples()` with automatic `sample#barcode` prefixing and merged shard offsets, `from_anndata()` (`.h5ad` / `SnapATAC2` / `Muon`), `from_bam()` (single-cell `CB` tag or bulk paired-end BAM), sparse `compute_gene_activity()`, one-sample `call_accessible_elements()` (iterative Poisson upper-tail trimmed background, `0` false calls on uniform Poisson nulls), and two-condition `differential_footprinting()` (Cauchy–Schwarz paired-end factor `2.0` + fragment-df Student-$t$ calibration).
  - Opt-in marginal **`(batch × GC_bin)`** covariate centering inside `fit_embedding(..., batch_labels=...)` with zero-drift `transform(..., batch_labels=...)` and `save()`/`load()` parity.
  - Universal chromosome support in `load_chrom_sizes()` (UCSC `chr1`, Ensembl `1`, NCBI `NC_*`, *Drosophila* `2L`, *C. elegans* `I`, plant `Chr1`), `>256`-scaffold pooled shards (no `EMFILE` crash), `int64` leaf coordinates, macOS OpenMP-free C++20 compile fallback, and aligned `Intaglio()` Quick Start API (`ingest`, `fit_embedding`, `fit_tn5_bias`, `footprint`).
- **Canonical Statistical Upgrades:**
  - Conservative 0.01-bit ceiling Touzet–Varré DP PWM thresholds under empirical genome GC composition (`pvalue = 1e-4` for base-pair footprinting, `motif_pvalue = 5e-4` for leaf motif deviations; ultra-short motifs where consensus exceeds `pvalue` fall back to consensus)—eliminating AT-vs-GC motif density distortion on 41%-GC human DNA with **`10/13` TFs ahead of `chromVAR`-style and `1` tie (`CEBPB`)** (mean AUROC **`0.880–0.882`** vs. `0.839`, including `TCF4 0.942`, `SPI1 0.970`, `RUNX3 0.846`).
  - `tw_rel(N, P)`-tied Lanczos/subspace tolerances and uncapped self-stopping rank (`max_rank = None`; `PBMC 10k`: `K* = 32`, `0.889` 15-NN purity).
  - `alpha`-derived permutation mirrors (`n_mirrors = max(20, ceil(1 / alpha) - 1)`) and uncapped broad-domain DA (`max_width_bp = None`, detecting `>65 kb` domains cleanly).
  - Leave-one-chromosome-out cross-fitted distance-weighted BH in `link_enhancers_to_genes()` with continuous tail-posterior `p_link = 1 - qvalue` (never zeroing significant distal links).
  - All-chromosome LOCO cross-validation with continuous 1D Gamma–Poisson Empirical-Bayes shrinkage for both k-mer and dinucleotide Tn5 bias tables, plus continuous palindromic-symmetry cut-shift detection.

---

## Core Architecture

1. **Zero-tuning Tn5 & GC reference physics:** Automatically detects the fragment cut-site coordinate convention via continuous palindromic reverse-complement symmetry + central 9-bp KL scanning (defaulting to `(0, 0)` on unbiased synthetic cuts), fits a leave-one-chromosome-out hierarchical odd-centered $k$-mer (`k = 7/9` all-chromosome CV) + 21-bp flanking dinucleotide bias model with continuous Gamma–Poisson Empirical-Bayes shrinkage, and fits per-cell Stieltjes degree-3 fragment-GC tilts via strictly convex Newton–Raphson MLE.
2. **Depth- & GC-invariant embedding with optional marginal batch centering and zero-drift `transform()`:** Aggregates molecules onto disjoint enhancer tiles with continuous marginal-count enrichment weights, estimates biological covariance via Rao–Blackwell hollow U-statistics, and selects embedding rank automatically (uncapped) using a 4-draw Rademacher-Hollow mirror-null positive upper spectral edge scaled by the 2D Johnstone hollow Tracy–Widom relative width with `tw_rel`-tied solver tolerances.
3. **Continuous multi-scale peak-free differential accessibility & one-sample element calling:** Rivera–Walther continuous interval scan using exact signed Binomial Generalized Likelihood Ratios with Dümbgen–Spokoiny scale calibration, cell- or donor-level sandwich dispersion verification (paired within-donor & nested case-control), `alpha`-derived pooled permutation FDR, and one-sample `call_accessible_elements()` against an unbiased iterative Poisson upper-tail trimmed background.
4. **Tn5-deconvolved TF footprinting, differential footprinting, peak-free motif deviations, and `nomos` prior export:** Shared per-chromosome LOCO Tn5 bias track + steric occlusion filter + 2D V-plot spanning excess + numerically hardened Empirical-Null `p_bind`; paired-end Cauchy–Schwarz + fragment-df Student-$t$ two-condition `differential_footprinting()`; chunked BLAS accessibility-stratified cubic-GC motif deviations; and LOCO cross-fitted distance-weighted cis-linking exporting Noisy-OR `TF × Gene` priors directly for [`nomos-grn`](https://pypi.org/project/nomos-grn/).

---

## Benchmarks

### 1. Chromatin Embedding & 10× Sequencing-Depth Invariance

![INTAGLIO Embedding and 10x Depth Invariance](figures/fig1_embedding_depth_invariance.png)

All five public 10x Genomics Multiome atlases were evaluated on **100% of nuclei** (zero subsampling) against independent ground-truth labels derived strictly from paired RNA. Three human atlases (`PBMC 3k`, `Adult Human Brain 3k`, `Lymph Node Lymphoma 14k`) were held out untouched during method development. 2D scatter visualizations in Figure 1 are rendered with `MERIDIAN`. (With v0.3.0 uncapped rank and `tw_rel`-tied tolerances, PBMC 10k selects `K* = 32` at `0.889` 15-NN purity, `0.362` rare purity.)

| Atlas (Nuclei) | Split | INTAGLIO $K^*$ (v0.2.0 / v0.3.0) | INTAGLIO 15-NN Purity | SnapATAC2 | SnapATAC2 (drop 1) | TF-IDF + LSI (drop 1) | INTAGLIO Rare Purity | SnapATAC2 Rare | LSI Rare |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human PBMC 10k (11,898) | Benchmark | 29 / 32 | **0.889** | 0.883 | 0.884 | 0.861 | **0.362** | 0.354 | 0.291 |
| Human PBMC 10k, 10× depth stress | Benchmark | 10 | **0.849** | 0.837 | 0.837 | 0.832 | **0.313** | 0.275 | 0.253 |
| Mouse Brain E18 (4,878) | Benchmark | 31 | **0.841** | 0.829 | 0.839 | 0.789 | **0.695** | 0.653 | 0.528 |
| Human PBMC 3k (2,711) | Held-out | 12 | 0.885 | 0.883 | **0.888** | 0.841 | 0.971 | **0.987** | 0.838 |
| Adult Human Brain 3k (3,233) | Held-out | 14 | **0.687** | 0.664 | 0.665 | 0.614 | **0.704** | 0.631 | 0.349 |
| Human Lymph Node 14k (14,645) | Held-out | 21 | 0.563 | **0.568** | 0.562 | 0.541 | **0.738** | 0.571 | 0.216 |

Under 10× sequencing-depth heterogeneity (half of PBMC 10k nuclei thinned to 10% fragments), INTAGLIO achieves a shallow-to-deep 15-NN mixing ratio of **1.06** (ideal = 1.00; Same-State log-BF mixing **0.97**), compared to **0.14** for SnapATAC2, **0.20** for SnapATAC2 with dimension 1 dropped, and **0.12** for TF-IDF + LSI with dimension 1 dropped.

---

### 2. Peak-Free Rare-Cell DA, Motif Deviations, Footprinting & Null Calibration

![INTAGLIO Peak-Free DA, Motif Deviations, Footprinting, and Null Calibration](figures/fig2_peakfree_da_footprinting_motifs.png)

- **Single-cell motif deviations without peaks (`10/13` TFs ahead, `1` tie vs. `chromVAR`-style peak scoring):** Across 13 canonical immune lineage TFs on PBMC 10k, INTAGLIO v0.3.0's peak-free accessibility-stratified cubic-GC analytical z-scores with genome-GC DP PWM thresholds (`motif_pvalue = 5e-4`) achieve a mean AUROC of **0.880–0.882** (v0.2.0 Gaussian threshold: `0.885`) vs. **0.839** (`0.8385`) for a textbook Python `chromVAR`-style implementation (`n_bg = 50` GC- and accessibility-matched background peaks on 10x Cell Ranger ARC peaks), winning **10 of 13 TFs** (`SPI1` **0.970** vs. 0.962, `TCF4` **0.942** vs. 0.908, `TBX21` **0.975** vs. 0.933, `EOMES` **0.973** vs. 0.931, `TCF7` **0.948** vs. 0.891, `LEF1` **0.898** vs. 0.821, `IRF4` **0.875** vs. 0.862, `EBF1` **0.870** vs. 0.743, `RUNX3` **0.846** vs. 0.716, `GATA3` **0.794** vs. 0.745), tying `CEBPB` (`0.981–0.982` vs. `0.982`), and trailing on `IRF8` (`0.859` vs. `0.860`) and `PAX5` (`0.515` vs. `0.547`).
- **Rare-cell enhancers missed by bulk peak calling:** On PBMC 10k, INTAGLIO recovers **3,676** gained elements in 0.46% pDCs (`n = 55` cells; **35.5%** outside bulk `MACS3 3.1.0` peaks) and **5,305** gained elements in 0.78% plasma cells (`n = 93` cells; **36.0%** outside `MACS3` peaks), hitting canonical marker loci (`LILRA4`, `CLEC4C`, `IL3RA`, `PLD4`, `MZB1`, `XBP1`, `JCHAIN`, `IRF4`, `DERL3`, `TNFRSF17`). Matched-size shuffled-label nulls return **0** false discoveries across PBMC 10k, Mouse Brain E18, and held-out Adult Human Brain 3k.
- **Genome-wide ENCODE3 ChIP-seq TF binding recovery (`3,352,533` evaluated sites with `total_cuts >= 5` out of `5,905,294` scanned sites across 23 chromosomes, 19 immune TFs):** On controlled 12× convex enhancer dome simulations, dome-orthogonalized `z_fp` achieves `AUROC >= 0.95` and `0.0%` false footprints on naked-DNA 30× Tn5-bias nulls. On genome-wide PBMC 10k scATAC (median ~10 cuts per 131-bp window), standalone `p_bind` achieves mean AUROC **0.522** (on the chr19–22 5-TF subset, CTCF `z_vspan` AUROC is **0.620** and the real-minus-decoy `p_bind` margin is **+0.059**), while a composite combining `p_bind` + local accessibility + PWM achieves **0.695** (AUPRC **0.221**) vs. local accessibility alone **0.677** (AUPRC **0.219**) and PWM alone **0.584** (AUPRC **0.145**). Matched ablation shows accessibility + PWM alone without `p_bind` reaches **0.713** AUROC (**0.231** AUPRC); see Honest Limitations below.
- **Null calibration:**
  - Embedding pure noise (`N = 200..20,000`, `P = 3,000..60,000`, tile-rate spread up to lognormal $\sigma = 1.0$): **0/444** spurious dimensions (`K* = 0`), plus **0/20** at `N = 10,000` and **0/10** on pure-batch nulls with `batch_labels`.
  - One-sample `call_accessible_elements()`: **0** false calls across uniform Poisson nulls (`lambda = 0.5, 2, 5, 25, 100` counts/leaf) and **10/10** exact-width recovery (`768 bp`) on planted 12× peaks.
  - Two-condition `differential_footprinting()`: on 3 random 50/50 null splits of real PBMC 10k (`chr19–22`, 13 TFs, `~62,700` tested sites), site `z_diff` std = `0.84–0.85`, `|z| > 1.96 = 3.0%`, `0.02%` BH calls (`10–14 / 62,700`), and **`0/13` false TFs** across all 3 splits.
  - Motif deviations: top-10% ×3 promoter-class step-function null `std = 0.99–1.11`, `0.3–0.7%` beyond `|z| > 3` (`std = 1.43`, `2.8%` on two-group ×3 contrasts); continuous 16× GC skew single-motif `std = 0.955`, `diff = -0.115`.
  - DA shuffled-label global null (`alpha = 0.05`, 240 independent seeds): **17/240 (7.1%)** with uncapped default `max_width_bp = None`, **15/240 (6.2%)** at the v0.2.0 `65,536-bp` cap, and **10/240 (4.2%)** at `n_mirrors = 99` (paired donor null: `1/40`, `0/40`, `2/40`; single-donor outlier null: `0`).
  - Enhancer–gene linking: `0/16` Multiome pure nulls, `0/4` ATAC-only pure nulls, `0/10` cell-permuted PBMC 3k nulls, and `0.037–0.059` realized FDR in 6-lineage planted simulations (`0.82–1.00` recall).
  - Naked-DNA 30× Tn5-bias-only footprinting null: **0.0%** false footprints; unbound 12× convex enhancer domes (`0.5×–6×` depth): **0–0.7%** at `p_bind >= 0.5`.

---

### 3. Production-Scale Memory, Throughput & Zero-Drift Online Projection

![INTAGLIO 1,000,000-Cell Scaling and Unified Architecture](figures/fig3_million_cell_scaling_architecture.png)

| Scale Benchmark (Measured Live) | Problem Size | Wall Time | Peak Memory / Footprint |
|---|---|---:|---:|
| `CompactChromatinStore` C++20 CSR+CSC build | `500,000` cells × `50,000` leaves (`100M` nnz) | `3.02 s` | `5.00 B/nnz` (`500 MB` CSR) |
| Chunked BLAS `compute_motif_deviations` | `500,000` cells × `800` motifs | `116.9 s` | `9.89 GB` peak RSS |
| Sparse `compute_gene_activity` (`X @ M_tss`) | `100,000` cells × `20,000` genes | `0.53 s` | `7.35M` sparse nnz |
| Shared-track `footprint_tfs` (real PBMC 10k `chr22`) | `200` JASPAR motifs (`733,166` sites) | `5.96 s` | 1 bias track/chrom |
| 1M-cell streaming embedding (v0.2.0 run, synthetic 8-type, H100) | `1,000,000` cells × `200,000` tiles (`566M` nnz) | `199.1 s` | `2.40 GB` VRAM / `27.6 GB` RSS |
| Zero-drift online `transform()` (v0.2.0 run) | `1,000,000`-cell frozen model | `31.8 µs/cell` | `0.0` reference drift |

---

## Installation

INTAGLIO is pure-CPU installable with zero hard GPU dependency (automatically compiling its native C++20/OpenMP core on first import when `g++`/`clang++` and `zlib` are available—cleanly falling back to serial C++20 on stock Apple Clang or pure Python/NumPy when no compiler is present).

```bash
pip install intaglio-atac
# Optional GPU acceleration:
pip install "intaglio-atac[gpu]"
# Optional FASTA / AnnData / CPU ANN / BAM / GRN extras:
pip install "intaglio-atac[fasta,anndata,ann,grn]"
```

## Quick Start

```python
import intaglio

# 1. Stream raw 10x fragments.tsv.gz directly (or ingest_samples / from_anndata / from_bam!)
model = intaglio.Intaglio(device="auto")
ds = model.ingest(
    frag_path="atac_fragments.tsv.gz",
    barcodes=barcodes,
    chrom_sizes="hg38.chrom.sizes",
    fasta_path="hg38.fa",
    store_dir="pbmc_store",  # optional: disk-backed lossless CompactChromatinStore
)

# 2. Depth- & GC-invariant embedding (uncapped automatic rank K*) & zero-drift projection
emb = model.fit_embedding()  # pass batch_labels=... for opt-in marginal batch centering
Z = emb.embedding                       # (n_cells, K*)
Z_new = emb.transform(X_unseen_leaves)  # zero-drift online projection
emb.save("pbmc_intaglio_model")

# 3. Peak-free gene activity, one-sample accessible elements, and multi-scale DA
gene_act, gene_names = model.gene_activity(tss_df)
elements_df = model.call_elements(alpha=0.05)
da = model.differential_accessibility(
    group_a=(cell_types == "pDC"),
    donor_labels=donors,   # optional: supports paired within-donor & case-control designs
    alpha=0.05,
)

# 4. Auto-shifted Tn5-deconvolved TF footprinting, differential footprinting & motif deviations
tn5 = model.fit_tn5_bias()
motifs = intaglio.parse_meme_motifs("JASPAR2024_CORE_vertebrates.meme")
sites_df, tf_summary = model.footprint(motifs)
diff_sites, diff_tfs = model.differential_footprinting(motifs, group_a=(cell_types == "B_Naive"))

A_real, A_dec, motif_names = intaglio.build_leaf_motif_matrices(ds, motifs, fasta_path="hg38.fa")
motif_z = intaglio.compute_motif_deviations(ds, A_real, motif_names, leaf_decoy_affinity=A_dec)

# 5. Enhancer-to-gene linking & Noisy-OR prior export for nomos
links_df = model.link_genes(tss_df, rna_counts=X_rna, rna_gene_names=gene_names)
prior_df = model.to_nomos_prior(links_df, sites_df)
```

---

## Constant Audit (Zero Dataset-Specific Tuning Knobs)

INTAGLIO eliminates dataset-specific tuning knobs (`n_features`, `n_comps`, `drop-dim-1`, MACS peak bandwidth/q-value, `n_bg` background peaks, `±250 kb` cis cutoffs). Every remaining fixed physical, statistical, and numerical constant is documented transparently below:

| Constant | Value | Origin / Role |
|---|---|---|
| Tn5 steric kernel width & shift KL guard | `4.5 bp`, chi-square(27) 5-sigma KL guard | Physical half-width of the 9-bp Tn5 homodimer; unbiased synthetic cuts keep `(0, 0)` |
| Tn5 Gamma–Poisson EB bounds | `alpha in [0.25, 1000]` | Continuous 1D marginal-likelihood MLE bounds for both k-mer and dinucleotide shrinkage |
| Diploid repeat ceiling & saturation null | `max(2, ceil(20 * mean_per_bin))`; `64 × 64` log-quantile Sinkhorn (`max_iter = 32`, `tol = 1e-6`, step clip `[0.2, 5]`), rank `<= 4` SVD (`s > 1e-4 * s_0`; active when `lam_ub >= 0.05 * c`, `1 - m_c/lam >= 1e-3`, `c < 50`) | Exact diploid ploidy (`2`) plus low-rank Fisher-Rao-weighted censored-Poisson residual null (`0/198` noise dims for `sigma <= 2.0`) |
| Embedding GC partition | `16` quantiles, degree `3` | Orthonormal Stieltjes cubic basis over non-negative empirical GC quantile bins |
| Motif-deviation 2D quadrature | `8` log-acc strata × `16` GC bins, degree `3` | Direct per-cell count conditioning on accessibility strata with cubic Stieltjes GC tilt inside each stratum (`lam_eb = 0.25`, logits `±12`, step `±1.5`, decoy target `>= 16`, chunk `16,384` cells) |
| Mirror-null draws, 2D $TW_1$ margin & solver tols | `4` draws, `1 + 3.5 * tw_rel(N, P)`, `tol_lanczos = clip(0.5*tw_rel, 5e-5, 3e-4)` (`max_steps = 50`), `tol_sub = clip(0.75*tw_rel, 1e-4, 1e-3)` (`14` iters) | Converged positive-edge Lanczos & subspace tolerances tied smoothly to 2D Johnstone hollow TW edge width down to float32-safe floors; rank is uncapped (`max_rank = None`) |
| Pooled DA permutation mirrors & widths | `n_mirrors = max(20, ceil(1 / alpha) - 1)`, `max_width_bp = None`, WY floor when `1 / (M + 1) <= alpha` | Scales mirror count automatically with `alpha` with exact Westfall–Young top-hit guard; scans Rivera–Walther ladder up to full chromosome length |
| One-sample element calling background | Iterative `mu + 4*sqrt(max(mu, 1))` upper-tail trim, `10-kb` non-outlier local window, `C_pois = 1000`, `max_width_bp = None` (uncapped) | Width-ascending NOT scan + exact Pythagorean adjacent merge + Pass-2 residual rescan (`0` FPs on uniform Poisson nulls) |
| Differential footprinting variance | Paired-end Cauchy–Schwarz factor `2.0`, `d0 = 10` variance moderation, `df = max(2, 0.5*(TA+TB) - 2)` | Exact 2-cuts-per-fragment upper bound plus empirical closed-control dispersion floor and fragment-df Student-$t$ |
| Footprinting KDE grid & decoy null | `512` pts on `[q0.1%, q99.9%]`, `s_scale >= 0.5`, `bw >= 0.30`, `n_strata = min(10, max(1, n_dec // 200))` (`>= 50` decoys/stratum, MAD floor `0.5`) | Robust IQR Silverman KDE calibrated against openness-stratified column-shuffled decoy motifs (falls back to `N(0, 1 + bw^2)` below 50 decoys) |
| Nucleosome periodicity prominence | `> 1.15×` both valleys, `z >= 5.0` | Two-sided Poisson prominence test on smoothed fragment-length histogram |
| Linking trans null, sandwich & lfdr | `n_trans_per_gene = 5000`, `12` distance bins, `-2*SE` excess shrink, `eps = 0.01`, `256`-pt KDE (`bw >= 0.25`, per-bin guard `>= 100` cands / `>= 200` tested), `to_nomos_prior(min_p_link = 0.50)` | FWL-centered Poisson sandwich variance with LOCO cross-fitted distance-weighted BH and conservative (`pi_0 = 1`) monotone distance-stratified empirical `p_link = 1 - f_0(z) / f_d(z)` |
| DP-quantized genome-GC PWM thresholds | `0.01`-bit conservative ceiling DP; `p = 1e-4` (`footprint_tfs`), `motif_pvalue = 5e-4` (`build_leaf_motif_matrices`) | Conservative upper-bound DP (`P <= p`, except ultra-short motifs falling back to consensus); `5e-4` is an empirical default selected on PBMC 10k (`1e-4 -> 0.866`, `2.5e-4 -> 0.874`, `5e-4 -> 0.880`) |
| Gene-activity distance decay | `upstream = 2000 bp`, `downstream = 500 bp`, `decay_bp = 5000` | Standard promoter + exponentially distance-weighted gene-body accumulation |

---

## Honest Limitations

- **One-sample `call_accessible_elements()` coverage & broad domains:** In v0.4.0, width-ascending NOT localization with Pythagorean adjacent merging cuts PBMC 10k hg38 coverage from `30.82%` (`71.1%` in `>= 10 kb` regions) to `12.21%` unique union coverage (`12.24%` summed, median width `512 bp`, `1.0%` in `>= 10 kb` regions; `451,538` calls, `0.812` vs. `0.957` recall / `0.262` vs. `0.122` precision / `0.397` vs. `0.217` F1 vs. 10x Cell Ranger ARC peaks covering `3.94%`). This remains broader than `MACS3`/10x narrow peaks because it reports all marginally significant accessible regions across hg38 without a fixed fold-enrichment post-filter. Conversely, Pass-1 narrowest-first claiming marks bins with `tv > 0` before BH, which can fragment or suppress uniform broad domains (and Pass-2 intervals can overlap/bridge Pass-1 calls); use uncapped two-sample `differential_accessibility()` for broad-mark comparisons.
- **Tile-matrix / `AnnData` column order in `transform()`:** `from_tile_matrix()` and `from_anndata()` filter low-count tiles (`min_leaf_count`) and sort columns into genomic `(chrom, start)` order; pass `X_new` in the exact leaf column order of `dataset.X_leaf` when calling `transform(X_new)`.
- **Standalone `p_bind` on sparse scATAC vs. deep bulk ATAC-seq:** On controlled 12× enhancer domes, INTAGLIO's steric occlusion filter separates bound vs. unbound motifs (`AUROC >= 0.95`) with `0.0%` false footprints on naked-DNA 30× Tn5 nulls and `0–0.7%` false calls on unbound dome summits. In v0.4.0, odd-centered 9-bp Tn5 bias plus openness-stratified decoy calibration lifts 19-TF PBMC 10k `chr19–22` standalone `p_bind` AUROC from `0.4958` to `0.5383` (`total_cuts >= 50`: `0.5269 -> 0.5470`) and composite rank-sum `acc + PWM + p_bind` from `0.6116` to `0.6354`, while holding 5-TF held-out decoy `p_bind >= 0.5` at `<= 0.9%` across all openness quantiles (replacing v0.3.0's genome-wide 23-chromosome ~19% top-quintile decoy rate and `0.522` / `0.695` AUROC). However, equal-weight rank-sum `acc + PWM` alone still achieves `0.6473` on `chr19–22` (`0.713` genome-wide in v0.3.0), because true per-base TF footprinting requires deeper pseudobulk coverage (~100M+ fragments per cell type) than a single 10k-cell PBMC dataset provides.
- **Marginal batch centering scope (`batch_labels`):** Passing `batch_labels` into `fit_embedding()` centers each batch's marginal feature accessibility and per-batch GC tilt cleanly for additive technical batch offsets, but does not remove severe multiplicative per-locus batch distortions and should not be enabled blindly across compositionally distinct biological conditions (e.g., Tumor vs. Normal), where per-batch marginal centering can over-correct biological composition differences. For this reason `batch_labels` is strictly opt-in. Dense `B_gc` scales as `(n_features × n_batches × 16)`, making it best suited for up to tens of batches/chemistries rather than hundreds of individual donors.
- **Heavy-tailed pure-noise embedding edge:** In v0.4.0, the rank-`<= 4` diploid-censored Poisson saturation null eliminates spurious depth axes on our 66-seed heavy-tailed lognormal pure-noise suite (`sigma = 1.0`: `0/66`, `sigma = 1.5`: `0/66` vs. `12/66` in v0.3.0, `sigma = 2.0`: `0/66` vs. `48/66` in v0.3.0). Extreme non-Poisson overdispersion beyond the diploid repeat cap can still produce spurious axes if unmodeled.
- **Motif-deviation comparator & extreme GC skew:** Our PBMC 10k motif comparator is a textbook Python `chromVAR`-style implementation (`n_bg = 50` GC- and accessibility-matched background peaks on 10x ARC peaks) rather than the Bioconductor R package. Under extreme 16× continuous GC skew between cell groups, residual motif-group mean shifts are reduced from `>1.1` (v0.1.0) to up to `~0.3` z; on a two-group ×3 promoter-class contrast, z std is `1.43` (down from `3.3–4.5` in v0.1.0).
- **Trans-chromosome E-G linking on multi-lineage atlases:** In v0.4.0, FWL projection onto `[1, cell_scale_gc]` plus the exact heteroskedastic Poisson sandwich variance raises whole-PBMC 3k (`12,561` expressed genes) `q <= 0.05` discoveries from `4` (`3` genes) to `27` (`18` genes) while maintaining `0.0433` realized FDR (`1.000` recall) across 30 planted-link seeds and `0.0518` FDR (`1.000` recall) across 20 6-lineage seeds (`[0, 0, 0, 1, 0]` across 5 cell-permuted PBMC 3k nulls). Passing `embedding=...` isolates strictly within-state links (`8` links / `5` genes on PBMC 3k), which intentionally discards strictly binary lineage-only enhancers.
- **1,000,000-cell scaling benchmark:** The 1M-cell embedding timing and VRAM numbers (`199.1 s`, `2.40 GB` VRAM) were measured on a synthetic replicated 8-type sparse chromatin matrix (`566.25M` nonzeros, `compute_knn=False`); real 1M-cell human atlases with `~10B` fragments (`~9.5B` nonzeros) require the disk-backed `CompactChromatinStore` (`~48 GB` on disk) and proportional wall time.

---

## License & Citation

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
