"""INTAGLIO: Zero-tuning, peak-free single-cell ATAC-seq & Multiome analysis."""
from .api import Intaglio
from .differential import differential_accessibility
from .embedding import IntaglioEmbedding, compute_same_state_log_bf_knn, fit_embedding
from .footprinting import build_leaf_motif_matrices, compute_motif_deviations, footprint_tfs
from .fragments import ChromatinDataset, FragmentPhysics, from_tile_matrix, ingest_fragments
from .io import MotifPWM, load_chrom_sizes, load_tss_table, parse_meme_motifs
from .linking import link_enhancers_to_genes, to_nomos_prior
from .tn5_bias import Tn5BiasModel, fit_cell_gc_tilts, fit_tn5_bias_model

__version__ = "0.2.0"

__all__ = [
    "Intaglio",
    "IntaglioEmbedding",
    "ChromatinDataset",
    "FragmentPhysics",
    "Tn5BiasModel",
    "MotifPWM",
    "ingest_fragments",
    "from_tile_matrix",
    "fit_tn5_bias_model",
    "fit_cell_gc_tilts",
    "fit_embedding",
    "compute_same_state_log_bf_knn",
    "differential_accessibility",
    "footprint_tfs",
    "build_leaf_motif_matrices",
    "compute_motif_deviations",
    "link_enhancers_to_genes",
    "to_nomos_prior",
    "parse_meme_motifs",
    "load_chrom_sizes",
    "load_tss_table",
]
