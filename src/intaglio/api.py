"""High-level unified INTAGLIO API for peak-free single-cell ATAC & Multiome analysis."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .differential import differential_accessibility
from .embedding import IntaglioEmbedding, fit_embedding
from .footprinting import build_leaf_motif_matrices, compute_motif_deviations, footprint_tfs
from .fragments import ChromatinDataset, from_tile_matrix, ingest_fragments
from .io import MotifPWM, load_chrom_sizes, load_tss_table, parse_meme_motifs
from .linking import link_enhancers_to_genes, to_nomos_prior
from .tn5_bias import Tn5BiasModel, fit_tn5_bias_model


class Intaglio:
    """Unified, zero-tuning, peak-free single-cell ATAC-seq & Multiome engine."""

    def __init__(self, device: str = "auto", seed: int = 0) -> None:
        self.device = device
        self.seed = seed
        self.dataset: Optional[ChromatinDataset] = None
        self.tn5_model: Optional[Tn5BiasModel] = None
        self.embedding_model: Optional[IntaglioEmbedding] = None

    def fit_fragments(
        self,
        frag_path: str | Path,
        barcodes: Sequence[str],
        chrom_sizes: Dict[str, int],
        fasta_path: Optional[str | Path] = None,
        shard_dir: Optional[str | Path] = None,
        max_rank: int = 48,
        n_neighbors: int = 15,
        fit_tn5: bool = True,
    ) -> IntaglioEmbedding:
        """Ingest raw fragments.tsv.gz, fit leave-one-chr-out Tn5 bias, and compute depth-invariant embedding."""
        self.dataset = ingest_fragments(
            frag_path=frag_path,
            barcodes=barcodes,
            chrom_sizes=chrom_sizes,
            fasta_path=fasta_path,
            shard_dir=shard_dir,
        )
        if fit_tn5 and fasta_path is not None:
            self.tn5_model = fit_tn5_bias_model(self.dataset, fasta_path=fasta_path)
        self.embedding_model = fit_embedding(
            self.dataset,
            max_rank=max_rank,
            n_neighbors=n_neighbors,
            device=self.device,
            seed=self.seed,
        )
        return self.embedding_model

    def fit_tile_matrix(
        self,
        X: sp.spmatrix,
        chroms: Sequence[str],
        starts: Sequence[int],
        widths: Sequence[int],
        barcodes: Optional[Sequence[str]] = None,
        feature_gc: Optional[np.ndarray] = None,
        max_rank: int = 48,
        n_neighbors: int = 15,
    ) -> IntaglioEmbedding:
        """Fit INTAGLIO directly on any sparse cell x tile/region matrix."""
        self.dataset = from_tile_matrix(
            X=X,
            chroms_per_feature=chroms,
            starts_per_feature=starts,
            widths_per_feature=widths,
            barcodes=barcodes,
            feature_gc=feature_gc,
        )
        self.embedding_model = fit_embedding(
            self.dataset,
            max_rank=max_rank,
            n_neighbors=n_neighbors,
            device=self.device,
            seed=self.seed,
        )
        return self.embedding_model

    def transform(self, X_new: sp.spmatrix) -> np.ndarray:
        """Bit-exact zero-drift online projection of unseen cells."""
        if self.embedding_model is None:
            raise RuntimeError("Call fit_fragments() or fit_tile_matrix() before transform().")
        return self.embedding_model.transform(X_new)

    def differential_accessibility(
        self,
        group_a: np.ndarray,
        group_b: Optional[np.ndarray] = None,
        donor_labels: Optional[np.ndarray] = None,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Multi-scale continuous peak-free differential accessibility."""
        if self.dataset is None:
            raise RuntimeError("Fit a dataset first.")
        return differential_accessibility(
            self.dataset,
            group_a=group_a,
            group_b=group_b,
            donor_labels=donor_labels,
            alpha=alpha,
            seed=self.seed,
        )

    def footprint_tfs(
        self,
        motifs: Sequence[MotifPWM],
        cell_mask: Optional[np.ndarray] = None,
        chroms: Optional[Sequence[str]] = None,
        alpha: float = 0.05,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Tn5-deconvolved dome-immune steric + 2D V-plot TF footprinting."""
        if self.dataset is None or self.tn5_model is None:
            raise RuntimeError("Requires fit_fragments(..., fasta_path=..., fit_tn5=True).")
        return footprint_tfs(
            self.dataset,
            self.tn5_model,
            motifs=motifs,
            cell_mask=cell_mask,
            chroms=chroms,
            alpha=alpha,
        )

    def motif_deviations(
        self,
        motifs: Sequence[MotifPWM],
        leaf_motif_affinity: Optional[sp.spmatrix] = None,
        leaf_decoy_affinity: Optional[sp.spmatrix] = None,
    ) -> pd.DataFrame:
        """Analytical peak-free single-cell motif deviation z-scores calibrated on dinucleotide decoys."""
        if self.dataset is None:
            raise RuntimeError("Fit a dataset first.")
        if leaf_motif_affinity is None:
            leaf_motif_affinity, leaf_decoy_affinity, names = build_leaf_motif_matrices(
                self.dataset, motifs=motifs, seed=self.seed
            )
        else:
            names = [m.tf_name for m in motifs]
        return compute_motif_deviations(
            self.dataset,
            leaf_motif_affinity=leaf_motif_affinity,
            motif_names=names,
            leaf_decoy_affinity=leaf_decoy_affinity,
            seed=self.seed,
        )

    def link_genes(
        self,
        tss_df: pd.DataFrame,
        rna_counts: Optional[sp.spmatrix] = None,
        rna_gene_names: Optional[Sequence[str]] = None,
        elements_df: Optional[pd.DataFrame] = None,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Unsmoothed cross-modal cis-regulatory enhancer-to-gene linking."""
        if self.dataset is None:
            raise RuntimeError("Fit a dataset first.")
        return link_enhancers_to_genes(
            self.dataset,
            tss_df=tss_df,
            rna_counts=rna_counts,
            rna_gene_names=rna_gene_names,
            elements_df=elements_df,
            alpha=alpha,
            seed=self.seed,
        )

    @staticmethod
    def to_nomos_prior(
        links_df: pd.DataFrame,
        footprint_sites_df: pd.DataFrame,
        tfs: Optional[Sequence[str]] = None,
        genes: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Export calibrated non-negative TF x Gene prior matrix for `nomos.infer_grn(..., prior=df)`."""
        return to_nomos_prior(links_df, footprint_sites_df, tfs=tfs, genes=genes)
