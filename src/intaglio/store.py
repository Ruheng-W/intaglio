"""Disk-backed compact CSR/CSC chromatin matrix store (uint8/uint16/float32 + int32) for million-cell scale."""
from __future__ import annotations

import ctypes
import json
import shutil
import tempfile
import weakref
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np
import scipy.sparse as sp


class CompactChromatinStore:
    """Memory-mapped cell x leaf sparse matrix storing lossless uint8/uint16/float32 counts + int32 indices.

    Uses uint8 (5 B/nnz) automatically for integer counts in [0, 255], uint16 (6 B/nnz) for integers
    in [0, 65535], and float32 (8 B/nnz) otherwise — never silently truncating or rounding counts.
    Sets `__array_ufunc__ = None` so `ndarray @ store` dispatches cleanly to `__rmatmul__`.
    """

    __array_ufunc__ = None

    def __init__(
        self,
        store_dir: str | Path,
        shape: Tuple[int, int],
        nnz: int,
        dtype: str | np.dtype = "uint8",
        has_csc: bool = False,
        temp_owned: bool = False,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.shape = (int(shape[0]), int(shape[1]))
        self.nnz = int(nnz)
        self.dtype = np.dtype(dtype)
        self.has_csc = bool(has_csc)
        self._temp_owned = bool(temp_owned)
        if self._temp_owned:
            self._finalizer = weakref.finalize(self, shutil.rmtree, str(self.store_dir), True)

        n_rows, n_cols = self.shape
        self.indptr = np.memmap(self.store_dir / "csr_indptr.bin", dtype=np.int64, mode="r", shape=(n_rows + 1,))
        if self.nnz > 0:
            self.indices = np.memmap(self.store_dir / "csr_indices.bin", dtype=np.int32, mode="r", shape=(self.nnz,))
            self.data = np.memmap(self.store_dir / "csr_data.bin", dtype=self.dtype, mode="r", shape=(self.nnz,))
        else:
            self.indices = np.zeros(0, dtype=np.int32)
            self.data = np.zeros(0, dtype=self.dtype)

        if self.has_csc:
            self.csc_indptr = np.memmap(self.store_dir / "csc_indptr.bin", dtype=np.int64, mode="r", shape=(n_cols + 1,))
            if self.nnz > 0:
                self.csc_indices = np.memmap(self.store_dir / "csc_indices.bin", dtype=np.int32, mode="r", shape=(self.nnz,))
                self.csc_data = np.memmap(self.store_dir / "csc_data.bin", dtype=self.dtype, mode="r", shape=(self.nnz,))
            else:
                self.csc_indices = np.zeros(0, dtype=np.int32)
                self.csc_data = np.zeros(0, dtype=self.dtype)
        else:
            self.csc_indptr = None
            self.csc_indices = None
            self.csc_data = None

    @staticmethod
    def _select_lossless_dtype(data: np.ndarray) -> np.dtype:
        """Select smallest lossless storage dtype without ever clipping or rounding."""
        if data.size == 0:
            return np.dtype(np.uint8)
        dmin = float(data.min())
        dmax = float(data.max())
        if dmin >= 0.0 and np.all(np.isfinite(data)):
            is_int = np.issubdtype(data.dtype, np.integer) or bool(np.all(data == np.rint(data)))
            if is_int:
                if dmax <= 255.0:
                    return np.dtype(np.uint8)
                if dmax <= 65535.0:
                    return np.dtype(np.uint16)
        return np.dtype(np.float32)

    @classmethod
    def from_csr(
        cls,
        X: sp.spmatrix,
        store_dir: Optional[str | Path] = None,
        build_csc: bool = True,
    ) -> "CompactChromatinStore":
        """Serialize any sparse matrix into a lossless compact memory-mapped CSR(+CSC) store."""
        X_csr = X.tocsr() if not sp.isspmatrix_csr(X) else X
        n_rows, n_cols = X_csr.shape
        if n_cols >= (1 << 31):
            raise ValueError(f"Column count {n_cols} exceeds int32 capacity.")
        temp_owned = store_dir is None
        sdir = Path(tempfile.mkdtemp(prefix="intaglio_store_")) if temp_owned else Path(store_dir)
        sdir.mkdir(parents=True, exist_ok=True)

        nnz = int(X_csr.nnz)
        st_dtype = cls._select_lossless_dtype(X_csr.data)

        indptr_mm = np.memmap(sdir / "csr_indptr.bin", dtype=np.int64, mode="w+", shape=(n_rows + 1,))
        indptr_mm[:] = X_csr.indptr.astype(np.int64, copy=False)
        indptr_mm.flush()
        del indptr_mm

        if nnz > 0:
            idx_mm = np.memmap(sdir / "csr_indices.bin", dtype=np.int32, mode="w+", shape=(nnz,))
            dat_mm = np.memmap(sdir / "csr_data.bin", dtype=st_dtype, mode="w+", shape=(nnz,))
            chunk = 16_000_000
            for p0 in range(0, nnz, chunk):
                p1 = min(nnz, p0 + chunk)
                idx_mm[p0:p1] = X_csr.indices[p0:p1].astype(np.int32, copy=False)
                if np.issubdtype(st_dtype, np.integer):
                    dat_mm[p0:p1] = np.rint(X_csr.data[p0:p1]).astype(st_dtype)
                else:
                    dat_mm[p0:p1] = X_csr.data[p0:p1].astype(st_dtype, copy=False)
            idx_mm.flush()
            dat_mm.flush()
            del idx_mm, dat_mm

        has_csc = False
        if build_csc:
            cls._build_csc_on_disk(sdir, n_rows, n_cols, nnz, st_dtype)
            has_csc = True

        meta = {"shape": [n_rows, n_cols], "nnz": nnz, "dtype": st_dtype.name, "has_csc": has_csc}
        (sdir / "meta.json").write_text(json.dumps(meta))
        return cls(sdir, (n_rows, n_cols), nnz, dtype=st_dtype, has_csc=has_csc, temp_owned=temp_owned)

    @classmethod
    def from_row_chunks(
        cls,
        chunk_iter: Iterator[sp.spmatrix],
        shape: Tuple[int, int],
        dtype: str | np.dtype = "float32",
        store_dir: Optional[str | Path] = None,
        build_csc: bool = True,
    ) -> "CompactChromatinStore":
        """Stream CSR row chunks directly to disk-backed memmap files without ever calling sp.vstack."""
        n_rows, n_cols = int(shape[0]), int(shape[1])
        if n_cols >= (1 << 31):
            raise ValueError(f"Column count {n_cols} exceeds int32 capacity.")
        st_dtype = np.dtype(dtype)
        temp_owned = store_dir is None
        sdir = Path(tempfile.mkdtemp(prefix="intaglio_store_")) if temp_owned else Path(store_dir)
        sdir.mkdir(parents=True, exist_ok=True)

        indptr = np.empty(n_rows + 1, dtype=np.int64)
        indptr[0] = 0
        row_cur = 0
        nnz_cur = 0
        is_int = np.issubdtype(st_dtype, np.integer)

        with open(sdir / "csr_indices.bin", "wb") as f_idx, open(sdir / "csr_data.bin", "wb") as f_dat:
            for Xc in chunk_iter:
                Xc_csr = Xc if sp.isspmatrix_csr(Xc) else Xc.tocsr()
                nr = int(Xc_csr.shape[0])
                if int(Xc_csr.shape[1]) != n_cols:
                    raise ValueError(f"Chunk columns {Xc_csr.shape[1]} != declared shape[1] {n_cols}.")
                if nr == 0:
                    continue
                if row_cur + nr > n_rows:
                    raise ValueError(f"Chunk rows exceed declared shape ({row_cur + nr} > {n_rows}).")
                indptr[row_cur + 1 : row_cur + nr + 1] = Xc_csr.indptr[1:].astype(np.int64) + nnz_cur
                if Xc_csr.nnz > 0:
                    np.ascontiguousarray(Xc_csr.indices, dtype=np.int32).tofile(f_idx)
                    if is_int:
                        ii = np.iinfo(st_dtype)
                        cd = Xc_csr.data
                        if not np.all(np.isfinite(cd)):
                            raise ValueError(f"Non-finite values cannot be stored as {st_dtype}.")
                        if float(cd.min()) < float(ii.min) or float(cd.max()) > float(ii.max):
                            raise ValueError(f"Chunk values [{cd.min()}, {cd.max()}] overflow {st_dtype}.")
                        if not np.issubdtype(cd.dtype, np.integer) and not np.all(cd == np.rint(cd)):
                            raise ValueError(f"Non-integer values cannot be stored losslessly as {st_dtype}.")
                        np.ascontiguousarray(np.rint(cd), dtype=st_dtype).tofile(f_dat)
                    else:
                        np.ascontiguousarray(Xc_csr.data, dtype=st_dtype).tofile(f_dat)
                row_cur += nr
                nnz_cur += int(Xc_csr.nnz)

        if row_cur != n_rows:
            raise ValueError(f"Chunk row total {row_cur} != declared shape[0] {n_rows}.")
        if nnz_cur == 0:
            (sdir / "csr_indices.bin").unlink(missing_ok=True)
            (sdir / "csr_data.bin").unlink(missing_ok=True)

        indptr_mm = np.memmap(sdir / "csr_indptr.bin", dtype=np.int64, mode="w+", shape=(n_rows + 1,))
        indptr_mm[:] = indptr
        indptr_mm.flush()
        del indptr_mm

        has_csc = False
        if build_csc:
            cls._build_csc_on_disk(sdir, n_rows, n_cols, nnz_cur, st_dtype)
            has_csc = True

        meta = {"shape": [n_rows, n_cols], "nnz": nnz_cur, "dtype": st_dtype.name, "has_csc": has_csc}
        (sdir / "meta.json").write_text(json.dumps(meta))
        return cls(sdir, (n_rows, n_cols), nnz_cur, dtype=st_dtype, has_csc=has_csc, temp_owned=temp_owned)

    @staticmethod
    def _build_csc_on_disk(
        sdir: Path,
        n_rows: int,
        n_cols: int,
        nnz: int,
        st_dtype: np.dtype,
        chunk_rows: int = 32768,
    ) -> None:
        """Two-pass streaming CSR -> CSC transpose on disk (C++20 fast path for uint8, bounded-RAM fallback for all dtypes)."""
        csr_indptr = np.memmap(sdir / "csr_indptr.bin", dtype=np.int64, mode="r", shape=(n_rows + 1,))
        csc_indptr = np.memmap(sdir / "csc_indptr.bin", dtype=np.int64, mode="w+", shape=(n_cols + 1,))
        if nnz == 0:
            csc_indptr[:] = 0
            csc_indptr.flush()
            return
        csr_indices = np.memmap(sdir / "csr_indices.bin", dtype=np.int32, mode="r", shape=(nnz,))
        csr_data = np.memmap(sdir / "csr_data.bin", dtype=st_dtype, mode="r", shape=(nnz,))

        if st_dtype == np.dtype(np.uint8):
            from ._native import get_native_lib
            lib = get_native_lib()
            if lib is not None and hasattr(lib, "intaglio_csr_to_csc_u8"):
                csc_indices = np.memmap(sdir / "csc_indices.bin", dtype=np.int32, mode="w+", shape=(nnz,))
                csc_data = np.memmap(sdir / "csc_data.bin", dtype=np.uint8, mode="w+", shape=(nnz,))
                lib.intaglio_csr_to_csc_u8(
                    csr_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    csr_data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_int32(n_rows),
                    ctypes.c_int32(n_cols),
                    csc_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    csc_data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                )
                csc_indptr.flush()
                csc_indices.flush()
                csc_data.flush()
                return

        col_counts = np.zeros(n_cols, dtype=np.int64)
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(n_rows, r0 + chunk_rows)
            p0, p1 = int(csr_indptr[r0]), int(csr_indptr[r1])
            if p1 > p0:
                col_counts += np.bincount(csr_indices[p0:p1], minlength=n_cols)
        csc_indptr[0] = 0
        np.cumsum(col_counts, out=csc_indptr[1:])
        csc_indptr.flush()

        csc_indices = np.memmap(sdir / "csc_indices.bin", dtype=np.int32, mode="w+", shape=(nnz,))
        csc_data = np.memmap(sdir / "csc_data.bin", dtype=st_dtype, mode="w+", shape=(nnz,))
        cursors = np.array(csc_indptr[:-1], dtype=np.int64)
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(n_rows, r0 + chunk_rows)
            p0, p1 = int(csr_indptr[r0]), int(csr_indptr[r1])
            if p1 <= p0:
                continue
            lens = np.diff(csr_indptr[r0 : r1 + 1])
            rows_chunk = np.repeat(np.arange(r0, r1, dtype=np.int32), lens)
            cols_chunk = np.array(csr_indices[p0:p1], dtype=np.int32)
            vals_chunk = np.array(csr_data[p0:p1], dtype=st_dtype)
            ord_c = np.argsort(cols_chunk, kind="mergesort")
            cols_s = cols_chunk[ord_c]
            rows_s = rows_chunk[ord_c]
            vals_s = vals_chunk[ord_c]
            u_cols, u_idx, u_cnt = np.unique(cols_s, return_index=True, return_counts=True)
            for uc, ui, cnt in zip(u_cols, u_idx, u_cnt):
                dst0 = int(cursors[uc])
                dst1 = dst0 + int(cnt)
                csc_indices[dst0:dst1] = rows_s[ui : ui + cnt]
                csc_data[dst0:dst1] = vals_s[ui : ui + cnt]
                cursors[uc] = dst1
        csc_indices.flush()
        csc_data.flush()

    @classmethod
    def open(cls, store_dir: str | Path) -> "CompactChromatinStore":
        sdir = Path(store_dir)
        meta = json.loads((sdir / "meta.json").read_text())
        return cls(
            sdir,
            tuple(meta["shape"]),
            int(meta["nnz"]),
            dtype=meta.get("dtype", "uint8"),
            has_csc=bool(meta.get("has_csc", False)),
        )

    def row_chunk_csr(self, r0: int, r1: int, dtype=np.float32) -> sp.csr_matrix:
        """Materialize strictly rows [r0, r1) as an in-memory CSR matrix."""
        r0 = max(0, int(r0))
        r1 = min(self.shape[0], int(r1))
        p0 = int(self.indptr[r0])
        p1 = int(self.indptr[r1])
        ip = (self.indptr[r0 : r1 + 1] - p0).astype(np.int64, copy=False)
        if p1 <= p0:
            return sp.csr_matrix((np.zeros(0, dtype=dtype), np.zeros(0, dtype=np.int32), ip), shape=(r1 - r0, self.shape[1]))
        idx = np.array(self.indices[p0:p1], dtype=np.int32, copy=True)
        dat = np.array(self.data[p0:p1], dtype=dtype, copy=True)
        return sp.csr_matrix((dat, idx, ip), shape=(r1 - r0, self.shape[1]))

    def iter_row_chunks(self, chunk_cells: int = 32768, dtype=np.float32) -> Iterator[Tuple[int, int, sp.csr_matrix]]:
        n_rows = self.shape[0]
        for r0 in range(0, n_rows, chunk_cells):
            r1 = min(n_rows, r0 + chunk_cells)
            yield r0, r1, self.row_chunk_csr(r0, r1, dtype=dtype)

    def sum(self, axis: Optional[int] = None, chunk_cells: int = 32768):
        if axis is None:
            tot = 0.0
            for _, _, Xc in self.iter_row_chunks(chunk_cells, dtype=np.float32):
                tot += float(Xc.sum())
            return tot
        if axis == 0:
            out = np.zeros(self.shape[1], dtype=np.float64)
            for _, _, Xc in self.iter_row_chunks(chunk_cells, dtype=np.float32):
                out += np.asarray(Xc.sum(axis=0)).ravel()
            return out.reshape(1, -1)
        if axis == 1:
            out = np.zeros(self.shape[0], dtype=np.float64)
            for r0, r1, Xc in self.iter_row_chunks(chunk_cells, dtype=np.float32):
                out[r0:r1] = np.asarray(Xc.sum(axis=1)).ravel()
            return out.reshape(-1, 1)
        raise ValueError(f"Unsupported axis {axis}")

    def dot_right(self, B, chunk_cells: int = 32768) -> np.ndarray:
        """Compute X @ B chunk-by-chunk without loading full matrix into RAM."""
        if sp.issparse(B):
            out = np.zeros((self.shape[0], B.shape[1]), dtype=np.float64)
            for r0, r1, Xc in self.iter_row_chunks(chunk_cells, dtype=np.float32):
                prod = Xc @ B
                out[r0:r1] = prod.toarray() if sp.issparse(prod) else prod
            return out
        B_arr = np.asarray(B)
        if B_arr.ndim == 1:
            out = np.zeros(self.shape[0], dtype=np.float64)
            for r0, r1, Xc in self.iter_row_chunks(chunk_cells, dtype=np.float32):
                out[r0:r1] = Xc @ B_arr
            return out
        out = np.zeros((self.shape[0], B_arr.shape[1]), dtype=np.float64)
        for r0, r1, Xc in self.iter_row_chunks(chunk_cells, dtype=np.float32):
            out[r0:r1] = Xc @ B_arr
        return out

    def dot_left(self, v: np.ndarray, chunk_cells: int = 32768) -> np.ndarray:
        """Compute v @ X chunk-by-chunk without loading full matrix into RAM."""
        v_arr = np.asarray(v, dtype=np.float64)
        if v_arr.ndim == 1:
            out = np.zeros(self.shape[1], dtype=np.float64)
            for r0, r1, Xc in self.iter_row_chunks(chunk_cells, dtype=np.float32):
                out += v_arr[r0:r1] @ Xc
            return out
        out = np.zeros((v_arr.shape[0], self.shape[1]), dtype=np.float64)
        for r0, r1, Xc in self.iter_row_chunks(chunk_cells, dtype=np.float32):
            out += v_arr[:, r0:r1] @ Xc
        return out

    def __matmul__(self, other):
        return self.dot_right(other)

    def __rmatmul__(self, other):
        return self.dot_left(other)

    def tocsc_cols(self, col_indices: np.ndarray) -> sp.csc_matrix:
        """Fast O(nnz_sub) extraction of selected columns from the CSC twin (or streamed CSR)."""
        cols = np.asarray(col_indices, dtype=np.int64)
        n_rows = self.shape[0]
        n_sub = int(cols.size)
        if self.has_csc and self.csc_indptr is not None:
            lens = self.csc_indptr[cols + 1] - self.csc_indptr[cols]
            tot = int(lens.sum())
            indptr = np.zeros(n_sub + 1, dtype=np.int64)
            np.cumsum(lens, out=indptr[1:])
            if tot == 0:
                return sp.csc_matrix((n_rows, n_sub), dtype=np.float32)
            indices = np.empty(tot, dtype=np.int32)
            data = np.empty(tot, dtype=np.float32)
            cur = 0
            for c, ln in zip(cols, lens):
                ln_i = int(ln)
                if ln_i > 0:
                    p0 = int(self.csc_indptr[c])
                    indices[cur : cur + ln_i] = self.csc_indices[p0 : p0 + ln_i]
                    data[cur : cur + ln_i] = self.csc_data[p0 : p0 + ln_i]
                    cur += ln_i
            return sp.csc_matrix((data, indices, indptr), shape=(n_rows, n_sub))
        blocks = [Xc[:, cols].tocsc() for _, _, Xc in self.iter_row_chunks(32768, dtype=np.float32)]
        return sp.vstack(blocks, format="csc") if blocks else sp.csc_matrix((n_rows, n_sub), dtype=np.float32)

    def tocsr(self) -> sp.csr_matrix:
        return self.row_chunk_csr(0, self.shape[0], dtype=np.float32)

    def astype(self, dtype) -> sp.csr_matrix:
        return self.row_chunk_csr(0, self.shape[0], dtype=dtype)
