"""Native C++20/OpenMP library bindings for INTAGLIO with automatic compilation and pure-Python fallback."""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

_LIB: Optional[ctypes.CDLL] = None
_TRIED: bool = False


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.intaglio_stream_fragments_to_bins.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32,
        ctypes.c_char_p, c_i64_p, c_i64_p, ctypes.c_int32, ctypes.c_int32,
        c_i64_p, c_i64_p, c_i64_p, ctypes.c_char_p,
    ]
    lib.intaglio_stream_fragments_to_bins.restype = ctypes.c_int64

    lib.intaglio_shard_gc_and_bin_counts.argtypes = [
        c_i32_p, ctypes.c_int64, c_u8_p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i64_p, c_f64_p,
    ]
    lib.intaglio_shard_gc_and_bin_counts.restype = ctypes.c_int64

    lib.intaglio_count_tn5_bias_chrom.argtypes = [
        c_i32_p, ctypes.c_int64, c_u8_p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.intaglio_count_tn5_bias_chrom.restype = ctypes.c_int64

    lib.intaglio_hollow_spmm.argtypes = [
        c_i64_p, c_i32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_uint64,
        c_f32_p, c_f32_p,
    ]
    lib.intaglio_hollow_spmm.restype = None

    lib.intaglio_rivera_walther_scan.argtypes = [
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
        c_i32_p, c_i32_p, c_f64_p, c_f64_p,
    ]
    lib.intaglio_rivera_walther_scan.restype = ctypes.c_int32

    lib.intaglio_footprint_sites_chrom.argtypes = [
        c_i32_p, ctypes.c_int64,
        c_i32_p, c_i32_p, c_i32_p, ctypes.c_int64,
        c_i32_p, c_i32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32,
        c_f64_p, c_f64_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
    ]
    lib.intaglio_footprint_sites_chrom.restype = None

    lib.intaglio_scan_pwm_one.argtypes = [
        c_i8_p, c_i32_p, ctypes.c_int64,
        c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
        c_i32_p, c_f32_p, c_i8_p,
    ]
    lib.intaglio_scan_pwm_one.restype = ctypes.c_int32


def _try_load(path: Path) -> Optional[ctypes.CDLL]:
    if not path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(path))
        _configure_signatures(lib)
        return lib
    except OSError:
        return None


def get_native_lib(compile_if_missing: bool = True) -> Optional[ctypes.CDLL]:
    """Load libintaglio_core.so, compiling on demand into a user cache directory if absent or incompatible."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    here = Path(__file__).resolve().parent
    lib = _try_load(here / "libintaglio_core.so")
    if lib is not None:
        _LIB = lib
        return _LIB
    cpp_path = here / "csrc" / "intaglio_core.cpp"
    if compile_if_missing and cpp_path.exists():
        src_hash = hashlib.sha256(cpp_path.read_bytes()).hexdigest()[:16]
        import warnings
        uid = os.getuid() if hasattr(os, "getuid") else 0
        default_cache = Path.home() / ".cache" / "intaglio"
        cache_dir = Path(os.environ.get("INTAGLIO_CACHE_DIR", default_cache))
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(cache_dir, 0o700)
        except OSError:
            pass
        # Verify cache directory is owned by current user before loading any compiled library from it
        safe_cache = True
        if hasattr(os, "getuid"):
            st = os.stat(cache_dir)
            if st.st_uid != uid or (st.st_mode & 0o022):
                safe_cache = False
        cached_so = cache_dir / f"libintaglio_core_{src_hash}.so"
        lib = _try_load(cached_so) if safe_cache else None
        if lib is None and safe_cache:
            cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
            if cxx:
                tmp_so = cache_dir / f".libintaglio_core_{src_hash}_{os.getpid()}.so"
                cmd = [cxx, "-O3", "-std=c++20", "-fopenmp", "-shared", "-fPIC", str(cpp_path), "-lz", "-o", str(tmp_so)]
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0:
                    os.replace(tmp_so, cached_so)
                    lib = _try_load(cached_so)
                else:
                    if tmp_so.exists():
                        tmp_so.unlink(missing_ok=True)
                    warnings.warn(
                        f"INTAGLIO native C++20 build failed ({cxx}, exit {res.returncode}); falling back to pure Python/NumPy.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                warnings.warn(
                    "No C++20 compiler (g++/clang++) found on PATH; INTAGLIO falling back to pure Python/NumPy.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        _LIB = lib
    return _LIB
