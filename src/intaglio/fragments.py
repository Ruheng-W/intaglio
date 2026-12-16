"""Streaming fragment ingestion, empirical fragment-length physics, and unified chromatin store."""
from __future__ import annotations

import ctypes
import gzip
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from ._native import get_native_lib


@dataclass
class FragmentPhysics:
    """Empirical biophysical scales derived directly from the fragment-length distribution."""
    nfr_mode_bp: float         # Mode of sub-nucleosomal fragment length
    nfr_upper_bp: int          # First local minimum above NFR mode (or median on unimodal naked DNA)
    nuc_repeat_bp: int         # Mono-nucleosome repeat length L_nuc (~168-200 bp)
    leaf_bp: int               # Data-driven leaf lattice width (power-of-2 anchored to NFR scale)
    has_nucleosome_periodicity: bool
    len_hist: np.ndarray       # (1024,) empirical fragment length histogram


@dataclass
class ChromatinDataset:
    """Unified peak-free chromatin representation supporting raw fragments OR sparse tile matrices."""
    X_leaf: sp.csr_matrix                    # (n_cells, n_active_leaves) molecule midpoint counts
    barcodes: np.ndarray                     # (n_cells,) cell barcode strings
    chroms: List[str]                        # ordered chromosome names
    chrom_lengths: Dict[str, int]            # chrom -> length in bp
    leaf_chrom_idx: np.ndarray               # (n_active_leaves,) int32 chrom id
    leaf_start_bp: np.ndarray                # (n_active_leaves,) int32 genomic start bp
    leaf_width_bp: np.ndarray                # (n_active_leaves,) int32 genomic width bp
    leaf_gc: np.ndarray                      # (n_active_leaves,) float32 GC fraction in [0, 1]
    cell_nfrag: np.ndarray                   # (n_cells,) float64 total kept fragments
    cell_collisions: np.ndarray              # (n_cells,) int64 diploid >2-overlap collisions
    cell_gc_moments: Optional[np.ndarray]    # (n_cells, 4) exact fragment-GC Legendre sums [1, P1, P2, P3]
    physics: FragmentPhysics
    shard_dir: Optional[str] = None          # binary per-chrom (start, end, cell_id) shards for 1bp / RW scan
    fasta_path: Optional[str] = None


def infer_fragment_physics(len_hist: np.ndarray) -> FragmentPhysics:
    """Derive empirical NFR scale, nucleosome repeat L_nuc, and leaf resolution directly from p(l)."""
    h = np.asarray(len_hist, dtype=np.float64)
    total = h.sum()
    if total <= 0:
        return FragmentPhysics(
            nfr_mode_bp=60.0, nfr_upper_bp=120, nuc_repeat_bp=180,
            leaf_bp=256, has_nucleosome_periodicity=False, len_hist=h,
        )
    # Smooth slightly with 11-bp triangular kernel to locate true physical modes/valleys
    ker = np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1], dtype=np.float64)
    ker /= ker.sum()
    hs = np.convolve(h, ker, mode="same")

    # NFR mode in [20, 120] bp
    nfr_mode = int(20 + np.argmax(hs[20:121]))
    # Mono-nucleosome peak candidate in [145, 240] bp
    nuc_peak = int(145 + np.argmax(hs[145:241]))
    # Valley between NFR mode and mono-nucleosome peak
    valley_lo = min(nfr_mode + 10, 120)
    valley_hi = max(valley_lo + 5, nuc_peak - 5)
    valley = int(valley_lo + np.argmin(hs[valley_lo:valley_hi + 1]))

    # Two-sided valley check + Poisson prominence z-test on the smoothed histogram (n_eff = 1/sum(ker^2)):
    # A genuine mono-nucleosome peak (~180-200 bp) rises cleanly above BOTH the NFR-mono trough
    # (valley) and the post-mononucleosome trough (~250-330 bp), whereas uniform/flat nulls do not.
    r_lo = min(nuc_peak + 15, hs.size - 1)
    r_hi = min(330, hs.size - 1)
    valley_r = int(r_lo + np.argmin(hs[r_lo : r_hi + 1])) if r_hi > r_lo else valley
    v_ref = max(float(hs[valley]), float(hs[valley_r]))
    n_eff_ker = 1.0 / float(np.sum(ker * ker))
    pk_val = float(hs[nuc_peak])
    # Exact Poisson z-statistic for peak excess over the higher flanking valley (scaled by kernel n_eff)
    z_nuc = (pk_val - v_ref) / np.sqrt(max((pk_val + v_ref) / n_eff_ker, 1e-12))
    has_nuc = bool(pk_val > 1.15 * v_ref and z_nuc >= 5.0 and pk_val > 0.05 * float(hs[nfr_mode]))
    if has_nuc:
        nfr_upper = int(np.clip(valley, 80, 155))
        nuc_repeat = int(np.clip(nuc_peak, 150, 220))
    else:
        # Unimodal naked-DNA / synthetic fragment distribution fallback: median(l)
        cdf = np.cumsum(h) / total
        med = int(np.searchsorted(cdf, 0.5))
        nfr_upper = int(np.clip(med, 60, 180))
        nuc_repeat = int(np.clip(max(med, 168), 140, 240))

    # Data-driven power-of-2 leaf width anchored to ~2 * nfr_upper (128, 256, or 512 bp)
    target = 2.0 * nfr_upper
    p2 = int(2 ** np.round(np.log2(max(target, 128.0))))
    leaf_bp = int(np.clip(p2, 128, 512))
    return FragmentPhysics(
        nfr_mode_bp=float(nfr_mode),
        nfr_upper_bp=nfr_upper,
        nuc_repeat_bp=nuc_repeat,
        leaf_bp=leaf_bp,
        has_nucleosome_periodicity=has_nuc,
        len_hist=h,
    )


def _compute_leaf_gc_from_seq(seq_bytes: bytes, bin_ids: np.ndarray, leaf_bp: int) -> np.ndarray:
    """Vectorized GC fraction per active leaf bin from chromosome ASCII sequence."""
    arr = np.frombuffer(seq_bytes, dtype=np.uint8)
    is_gc = ((arr == ord("G")) | (arr == ord("g")) | (arr == ord("C")) | (arr == ord("c"))).astype(np.int32)
    pref = np.empty(len(arr) + 1, dtype=np.int32)
    pref[0] = 0
    np.cumsum(is_gc, out=pref[1:])
    starts = np.minimum(bin_ids.astype(np.int64) * leaf_bp, len(arr))
    ends = np.minimum(starts + leaf_bp, len(arr))
    lens = np.maximum(ends - starts, 1)
    return ((pref[ends] - pref[starts]) / lens).astype(np.float32)


def _ingest_fragments_python_fallback(
    frag_path: str | Path,
    barcodes: Sequence[str],
    chrom_sizes: Dict[str, int],
    fasta_path: Optional[str | Path],
    shard_dir: Optional[str | Path],
    leaf_bp: Optional[int],
    min_leaf_count: int,
) -> ChromatinDataset:
    """Pure-Python gzip fallback for ingest_fragments when no C++20 compiler/shared library is available."""
    import gzip
    import warnings

    warnings.warn(
        "INTAGLIO native C++20 core unavailable; running pure-Python fragment ingestion fallback.",
        RuntimeWarning,
        stacklevel=3,
    )
    bc_arr = np.asarray(barcodes, dtype=str)
    n_cells = int(bc_arr.size)
    bc_map = {str(b): i for i, b in enumerate(bc_arr)}
    chrom_list = list(chrom_sizes.keys())
    chr_map = {c: i for i, c in enumerate(chrom_list)}
    chr_lens = [int(chrom_sizes[c]) for c in chrom_list]

    len_hist = np.zeros(1024, dtype=np.int64)
    cell_nfrag = np.zeros(n_cells, dtype=np.int64)
    cell_collisions = np.zeros(n_cells, dtype=np.int64)
    per_chr_frags: List[List[Tuple[int, int, int]]] = [[] for _ in chrom_list]

    open_fn = gzip.open if str(frag_path).endswith(".gz") else open
    with open_fn(str(frag_path), "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            cid = chr_map.get(parts[0])
            if cid is None:
                continue
            cell = bc_map.get(parts[3])
            if cell is None:
                continue
            s = int(parts[1])
            e = int(parts[2])
            if e <= s or s < 0 or e > chr_lens[cid]:
                continue
            cnt = int(parts[4]) if len(parts) >= 5 and parts[4].isdigit() else 1
            if cnt < 1:
                cnt = 1
            flen = e - s
            if flen < 1024:
                len_hist[flen] += 1
            cell_nfrag[cell] += 1
            per_chr_frags[cid].append((s, e, cell))

    # Match C++20 collision definition: fragment starting before a cell's 2nd-most-recent active end on a chrom
    for flist in per_chr_frags:
        if not flist:
            continue
        last_e1 = np.full(n_cells, -1, dtype=np.int64)
        last_e2 = np.full(n_cells, -1, dtype=np.int64)
        for s, e, cell in flist:
            if s < last_e2[cell]:
                cell_collisions[cell] += 1
            if e >= last_e1[cell]:
                last_e2[cell] = last_e1[cell]
                last_e1[cell] = e
            elif e > last_e2[cell]:
                last_e2[cell] = e

    physics = infer_fragment_physics(len_hist)
    if leaf_bp is not None:
        physics.leaf_bp = int(leaf_bp)
    lb = int(physics.leaf_bp)

    if shard_dir is not None:
        os.makedirs(shard_dir, exist_ok=True)
        for cid, flist in enumerate(per_chr_frags):
            arr = np.asarray(flist, dtype=np.int32).reshape(-1, 3) if flist else np.zeros((0, 3), dtype=np.int32)
            arr.tofile(os.path.join(str(shard_dir), f"chr_{cid}.bin"))

    fa = None
    if fasta_path is not None:
        import pyfaidx
        fa = pyfaidx.Fasta(str(fasta_path))

    csr_blocks, leaf_cids, leaf_starts, leaf_widths, leaf_gcs = [], [], [], [], []
    for cid, cname in enumerate(chrom_list):
        flist = per_chr_frags[cid]
        if not flist:
            continue
        frags = np.asarray(flist, dtype=np.int32).reshape(-1, 3)
        mids = frags[:, 0] + ((frags[:, 1] - frags[:, 0]) >> 1)
        bins = (mids // lb).astype(np.int32)
        cells = frags[:, 2].astype(np.int32)
        n_bins_c = (chr_lens[cid] + lb - 1) // lb
        X_c = sp.coo_matrix((np.ones(frags.shape[0], dtype=np.float32), (cells, bins)), shape=(n_cells, n_bins_c)).tocsc()
        col_tot = np.asarray(X_c.sum(axis=0)).ravel()
        keep = np.flatnonzero(col_tot >= min_leaf_count)
        if keep.size == 0:
            continue
        csr_blocks.append(X_c[:, keep].tocsr())
        leaf_cids.append(np.full(keep.size, cid, dtype=np.int32))
        leaf_starts.append((keep * lb).astype(np.int32))
        leaf_widths.append(np.full(keep.size, lb, dtype=np.int32))
        if fa is not None and cname in fa:
            seq_b = str(fa[cname][: chr_lens[cid]]).encode("ascii")
            leaf_gcs.append(_compute_leaf_gc_from_seq(seq_b, keep, lb))
        else:
            leaf_gcs.append(np.full(keep.size, 0.5, dtype=np.float32))

    if csr_blocks:
        X_leaf = sp.hstack(csr_blocks, format="csr").astype(np.float32)
        l_cid = np.concatenate(leaf_cids)
        l_st = np.concatenate(leaf_starts)
        l_wd = np.concatenate(leaf_widths)
        l_gc = np.concatenate(leaf_gcs)
    else:
        X_leaf = sp.csr_matrix((n_cells, 0), dtype=np.float32)
        l_cid = np.zeros(0, dtype=np.int32)
        l_st = np.zeros(0, dtype=np.int32)
        l_wd = np.zeros(0, dtype=np.int32)
        l_gc = np.zeros(0, dtype=np.float32)

    return ChromatinDataset(
        X_leaf=X_leaf,
        barcodes=bc_arr,
        chroms=chrom_list,
        chrom_lengths={c: int(chrom_sizes[c]) for c in chrom_list},
        leaf_chrom_idx=l_cid,
        leaf_start_bp=l_st,
        leaf_width_bp=l_wd,
        leaf_gc=l_gc,
        cell_nfrag=cell_nfrag.astype(np.float64),
        cell_collisions=cell_collisions,
        cell_gc_moments=None,
        physics=physics,
        shard_dir=str(shard_dir) if shard_dir is not None else None,
        fasta_path=str(fasta_path) if fasta_path is not None else None,
    )


def ingest_fragments(
    frag_path: str | Path,
    barcodes: Sequence[str],
    chrom_sizes: Dict[str, int],
    fasta_path: Optional[str | Path] = None,
    shard_dir: Optional[str | Path] = None,
    leaf_bp: Optional[int] = None,
    min_leaf_count: int = 2,
) -> ChromatinDataset:
    """Stream raw fragments.tsv.gz directly into INTAGLIO's peak-free ChromatinDataset (C++20/OpenMP with Python fallback)."""
    lib = get_native_lib()
    if lib is None:
        return _ingest_fragments_python_fallback(
            frag_path=frag_path,
            barcodes=barcodes,
            chrom_sizes=chrom_sizes,
            fasta_path=fasta_path,
            shard_dir=shard_dir,
            leaf_bp=leaf_bp,
            min_leaf_count=min_leaf_count,
        )

    bc_arr = np.asarray(barcodes, dtype=str)
    n_cells = len(bc_arr)
    chroms = list(chrom_sizes.keys())
    n_chroms = len(chroms)
    chrom_lens = np.array([chrom_sizes[c] for c in chroms], dtype=np.int64)

    if shard_dir is None:
        shard_dir = tempfile.mkdtemp(prefix="intaglio_shards_")
    else:
        os.makedirs(shard_dir, exist_ok=True)
    shard_dir_str = str(shard_dir)

    bc_flat = ("\0".join(bc_arr.tolist()) + "\0").encode("utf-8")
    chr_flat = ("\0".join(chroms) + "\0").encode("utf-8")

    # Pass 1: streaming C++20/zlib ingestion -> length histogram, cell totals, collisions, binary chrom shards
    provisional_leaf = int(leaf_bp or 256)
    chrom_offsets = np.zeros(n_chroms, dtype=np.int64)
    for c_i in range(1, n_chroms):
        chrom_offsets[c_i] = chrom_offsets[c_i - 1] + (chrom_lens[c_i - 1] + provisional_leaf - 1) // provisional_leaf

    len_hist = np.zeros(1024, dtype=np.int64)
    cell_nfrag = np.zeros(n_cells, dtype=np.int64)
    cell_collisions = np.zeros(n_cells, dtype=np.int64)

    n_kept = lib.intaglio_stream_fragments_to_bins(
        str(frag_path).encode("utf-8"),
        bc_flat,
        ctypes.c_int32(n_cells),
        chr_flat,
        chrom_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        chrom_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_int32(n_chroms),
        ctypes.c_int32(provisional_leaf),
        len_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        cell_nfrag.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        cell_collisions.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        shard_dir_str.encode("utf-8"),
    )
    if n_kept < 0:
        raise RuntimeError(f"intaglio_stream_fragments_to_bins failed with code {n_kept}")

    physics = infer_fragment_physics(len_hist)
    actual_leaf_bp = int(leaf_bp if leaf_bp is not None else physics.leaf_bp)
    physics.leaf_bp = actual_leaf_bp

    # Optional FASTA reader for exact fragment-GC moments & leaf GC
    fa = None
    if fasta_path is not None:
        import pyfaidx
        fa = pyfaidx.Fasta(str(fasta_path))

    cell_gc_sums = np.zeros((n_cells, 4), dtype=np.float64) if fa is not None else None

    # Pass 2: build active-leaf CSR across chromosomes + exact per-cell fragment-GC Legendre moments
    leaf_chrom_list = []
    leaf_start_list = []
    leaf_gc_list = []
    csr_blocks = []

    for cid, cname in enumerate(chroms):
        sfile = Path(shard_dir_str) / f"chr_{cid}.bin"
        if not sfile.exists() or sfile.stat().st_size == 0:
            continue
        raw = np.fromfile(sfile, dtype=np.int32)
        if raw.size == 0:
            continue
        frags = raw.reshape(-1, 3)
        n_f = frags.shape[0]
        clen = int(chrom_lens[cid])
        n_bins = int((clen + actual_leaf_bp - 1) // actual_leaf_bp)
        bin_totals = np.zeros(n_bins, dtype=np.int64)

        seq_bytes = None
        seq_ptr = ctypes.POINTER(ctypes.c_uint8)()
        if fa is not None and cname in fa:
            seq_str = str(fa[cname][:clen])
            seq_bytes = seq_str.encode("ascii")
            seq_arr = np.frombuffer(seq_bytes, dtype=np.uint8)
            seq_ptr = seq_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        gc_ptr = (
            cell_gc_sums.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if cell_gc_sums is not None
            else ctypes.POINTER(ctypes.c_double)()
        )
        lib.intaglio_shard_gc_and_bin_counts(
            frags.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int64(n_f),
            seq_ptr,
            ctypes.c_int64(len(seq_bytes) if seq_bytes is not None else 0),
            ctypes.c_int32(actual_leaf_bp),
            ctypes.c_int32(n_bins),
            ctypes.c_int32(n_cells),
            bin_totals.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            gc_ptr,
        )

        active_bins = np.flatnonzero(bin_totals >= min_leaf_count).astype(np.int32)
        if active_bins.size == 0:
            continue

        # Map original bin id -> compact active local column id
        remap = np.full(n_bins, -1, dtype=np.int32)
        remap[active_bins] = np.arange(active_bins.size, dtype=np.int32)

        mids = frags[:, 0] + ((frags[:, 1] - frags[:, 0]) >> 1)
        b_ids = mids // actual_leaf_bp
        valid = (b_ids >= 0) & (b_ids < n_bins)
        cols = np.full(n_f, -1, dtype=np.int32)
        cols[valid] = remap[b_ids[valid]]
        keep = cols >= 0
        if not np.any(keep):
            continue

        rows_c = frags[keep, 2]
        cols_c = cols[keep]
        # COO -> CSR sums duplicate molecule midpoints in same leaf bin cleanly
        mat_c = sp.coo_matrix(
            (np.ones(rows_c.size, dtype=np.float32), (rows_c, cols_c)),
            shape=(n_cells, int(active_bins.size)),
        ).tocsr()
        csr_blocks.append(mat_c)

        leaf_chrom_list.append(np.full(active_bins.size, cid, dtype=np.int32))
        leaf_start_list.append((active_bins.astype(np.int64) * actual_leaf_bp).astype(np.int32))
        if seq_bytes is not None:
            leaf_gc_list.append(_compute_leaf_gc_from_seq(seq_bytes, active_bins, actual_leaf_bp))
        else:
            leaf_gc_list.append(np.full(active_bins.size, 0.5, dtype=np.float32))

    if not csr_blocks:
        raise RuntimeError("No active genomic leaves found after fragment ingestion.")

    X_leaf = sp.hstack(csr_blocks, format="csr").astype(np.float32)
    leaf_chrom_idx = np.concatenate(leaf_chrom_list)
    leaf_start_bp = np.concatenate(leaf_start_list)
    leaf_width_bp = np.full(leaf_chrom_idx.size, actual_leaf_bp, dtype=np.int32)
    leaf_gc = np.concatenate(leaf_gc_list)

    return ChromatinDataset(
        X_leaf=X_leaf,
        barcodes=bc_arr,
        chroms=chroms,
        chrom_lengths=dict(chrom_sizes),
        leaf_chrom_idx=leaf_chrom_idx,
        leaf_start_bp=leaf_start_bp,
        leaf_width_bp=leaf_width_bp,
        leaf_gc=leaf_gc,
        cell_nfrag=cell_nfrag.astype(np.float64),
        cell_collisions=cell_collisions,
        cell_gc_moments=cell_gc_sums,
        physics=physics,
        shard_dir=shard_dir_str,
        fasta_path=str(fasta_path) if fasta_path is not None else None,
    )


def from_tile_matrix(
    X: sp.spmatrix,
    chroms_per_feature: Sequence[str],
    starts_per_feature: Sequence[int],
    widths_per_feature: Sequence[int],
    barcodes: Optional[Sequence[str]] = None,
    feature_gc: Optional[np.ndarray] = None,
    min_leaf_count: int = 2,
) -> ChromatinDataset:
    """Wrap any sparse cell x tile/region matrix directly into INTAGLIO's peak-free ChromatinDataset."""
    X_csr = sp.csr_matrix(X, dtype=np.float32)
    n_cells, n_feat = X_csr.shape
    if barcodes is None:
        bc_arr = np.array([f"cell_{i}" for i in range(n_cells)], dtype=str)
    else:
        bc_arr = np.asarray(barcodes, dtype=str)

    # Sort features strictly by (chrom, start) so dyadic multiscale tree respects genome order
    chr_arr = np.asarray(chroms_per_feature, dtype=str)
    st_arr = np.asarray(starts_per_feature, dtype=np.int64)
    wd_arr = np.asarray(widths_per_feature, dtype=np.int32)
    gc_arr = np.full(n_feat, 0.5, dtype=np.float32) if feature_gc is None else np.asarray(feature_gc, dtype=np.float32)

    col_tot = np.asarray(X_csr.sum(axis=0)).ravel()
    keep = col_tot >= min_leaf_count
    if not np.any(keep):
        keep = col_tot > 0

    X_csr = X_csr[:, keep].tocsr()
    chr_arr = chr_arr[keep]
    st_arr = st_arr[keep]
    wd_arr = wd_arr[keep]
    gc_arr = gc_arr[keep]

    uniq_chroms = list(dict.fromkeys(chr_arr.tolist()))
    chr_to_id = {c: i for i, c in enumerate(uniq_chroms)}
    cid_arr = np.array([chr_to_id[c] for c in chr_arr], dtype=np.int32)

    order = np.lexsort((st_arr, cid_arr))
    X_csr = X_csr[:, order].tocsr()
    cid_arr = cid_arr[order]
    st_arr = st_arr[order].astype(np.int32)
    wd_arr = wd_arr[order].astype(np.int32)
    gc_arr = gc_arr[order].astype(np.float32)

    chrom_lengths = {}
    for i, c in enumerate(uniq_chroms):
        m = cid_arr == i
        chrom_lengths[c] = int((st_arr[m] + wd_arr[m]).max()) if np.any(m) else 0

    cell_nfrag = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)

    # Compute exact tile-GC Legendre moments per cell from X_csr and gc_arr
    x_gc = 2.0 * gc_arr.astype(np.float64) - 1.0
    P_gc = np.column_stack([
        np.ones_like(x_gc),
        x_gc,
        0.5 * (3.0 * x_gc ** 2 - 1.0),
        0.5 * (5.0 * x_gc ** 3 - 3.0 * x_gc),
    ])
    cell_gc_moments = np.asarray(X_csr @ P_gc, dtype=np.float64)

    med_w = int(np.median(wd_arr)) if wd_arr.size > 0 else 256
    physics = FragmentPhysics(
        nfr_mode_bp=float(min(med_w // 2, 60)),
        nfr_upper_bp=min(med_w, 128),
        nuc_repeat_bp=180,
        leaf_bp=med_w,
        has_nucleosome_periodicity=False,
        len_hist=np.zeros(1024, dtype=np.float64),
    )

    return ChromatinDataset(
        X_leaf=X_csr,
        barcodes=bc_arr,
        chroms=uniq_chroms,
        chrom_lengths=chrom_lengths,
        leaf_chrom_idx=cid_arr,
        leaf_start_bp=st_arr,
        leaf_width_bp=wd_arr,
        leaf_gc=gc_arr,
        cell_nfrag=cell_nfrag,
        cell_collisions=np.zeros(n_cells, dtype=np.int64),
        cell_gc_moments=cell_gc_moments,
        physics=physics,
        shard_dir=None,
        fasta_path=None,
    )
