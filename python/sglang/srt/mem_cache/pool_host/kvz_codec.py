"""Page codecs of the compressed host KV pool (``SGLANG_HICACHE_KVZ_HOST``).

``kvz_codec.c`` is built once per source hash with the system gcc against ``libzstd.so.1`` (or
the library file ``SGLANG_HICACHE_KVZ_LIBZSTD`` names) and loaded through ctypes; each call parallelises over pages on its own threads and runs without the
GIL. See the C file for the stored page format.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
from functools import cache
from typing import Optional

import numpy as np

CODEC_RAW, CODEC_ZSTD = 0, 1

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kvz_codec.c")
_u64p = ctypes.POINTER(ctypes.c_uint64)
_PTR = ctypes.c_void_p


@cache
def _lib() -> ctypes.CDLL:
    zstd = os.environ.get("SGLANG_HICACHE_KVZ_LIBZSTD", "")
    with open(_SRC, "rb") as f:
        src = f.read()
    tag = hashlib.sha256(src + zstd.encode()).hexdigest()[:16]
    root = os.environ.get("SGLANG_CACHE_DIR") or os.path.expanduser("~/.cache/sglang")
    out = os.path.join(root, "kvz", f"libkvz-{tag}-{platform.machine()}.so")
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        arch = "-mcpu=native" if platform.machine() == "aarch64" else "-march=native"
        link = (
            [zstd, f"-Wl,-rpath,{os.path.dirname(zstd)}"]
            if zstd
            else ["-l:libzstd.so.1"]
        )
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=os.path.dirname(out))
        os.close(fd)
        subprocess.run(
            [
                "gcc",
                "-O3",
                arch,
                "-shared",
                "-fPIC",
                "-pthread",
                _SRC,
                "-o",
                tmp,
                *link,
            ],
            check=True,
        )
        os.replace(tmp, out)
    lib = ctypes.CDLL(out)
    lib.kvz_new.restype = _PTR
    lib.kvz_new.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.kvz_free.argtypes = [_PTR]
    lib.kvz_zstd_version.restype = ctypes.c_uint
    page_args = [_PTR, ctypes.c_int, _PTR, _PTR, ctypes.c_uint64]
    arena_args = [_PTR, ctypes.c_uint64, _PTR, ctypes.c_int]
    for fn in (lib.kvz_compress, lib.kvz_decompress):
        fn.restype = ctypes.c_int
        fn.argtypes = page_args + arena_args + [_PTR] * 5
    lib.kvz_prefault.restype = ctypes.c_int
    lib.kvz_prefault.argtypes = [_PTR, _PTR, ctypes.c_uint64]
    lib.kvz_rans_encode.restype = ctypes.c_int
    lib.kvz_rans_encode.argtypes = page_args + [
        ctypes.c_int,
        ctypes.c_int,
        _PTR,
        _PTR,
        ctypes.c_uint64,
        _PTR,
    ]
    lib.kvz_rans_decode.restype = ctypes.c_int
    lib.kvz_rans_decode.argtypes = page_args + [
        ctypes.c_int,
        ctypes.c_int,
        _PTR,
        _PTR,
        _PTR,
        ctypes.c_uint64,
        _PTR,
    ]
    return lib


def library_path() -> str:
    return _lib()._name


def zstd_version() -> str:
    v = _lib().kvz_zstd_version()
    return f"{v // 10000}.{v // 100 % 100}.{v % 100}"


def _p(a: Optional[np.ndarray]):
    return None if a is None else a.ctypes.data


class PageCodec:
    """One caller's codec: its own zstd contexts and scratch, used from one thread at a time."""

    def __init__(self, threads: int, level: int = 1):
        self.threads = threads
        self.level = level
        self._ctx = _lib().kvz_new(threads, level)

    def __del__(self):
        if getattr(self, "_ctx", None):
            _lib().kvz_free(self._ctx)
            self._ctx = None

    def compress(
        self,
        k_ptrs,
        v_ptrs,
        frame,
        arena,
        seg_bytes,
        segs,
        ksize,
        vsize,
        codec,
        crc=None,
    ):
        """Pages i: frames at k_ptrs[i] / v_ptrs[i] into the segments segs[i]; fills ksize, vsize,
        codec (and crc). Returns the per-page error flags (0 = ok)."""
        bad = np.zeros(len(k_ptrs), dtype=np.int32)
        _lib().kvz_compress(
            self._ctx,
            len(k_ptrs),
            _p(k_ptrs),
            _p(v_ptrs),
            frame,
            _p(arena),
            seg_bytes,
            _p(segs),
            segs.shape[1],
            _p(ksize),
            _p(vsize),
            _p(codec),
            _p(crc),
            _p(bad),
        )
        return bad

    def decompress(
        self,
        k_ptrs,
        v_ptrs,
        frame,
        arena,
        seg_bytes,
        segs,
        ksize,
        vsize,
        codec,
        crc=None,
    ):
        """Inverse of ``compress`` into k_ptrs[i] / v_ptrs[i]; flags 2 for a CRC mismatch."""
        bad = np.zeros(len(k_ptrs), dtype=np.int32)
        _lib().kvz_decompress(
            self._ctx,
            len(k_ptrs),
            _p(k_ptrs),
            _p(v_ptrs),
            frame,
            _p(arena),
            seg_bytes,
            _p(segs),
            segs.shape[1],
            _p(ksize),
            _p(vsize),
            _p(codec),
            _p(crc),
            _p(bad),
        )
        return bad

    def prefault(self, arena: np.ndarray) -> None:
        _lib().kvz_prefault(self._ctx, _p(arena), arena.nbytes)

    def rans_encode(
        self, k_ptrs, v_ptrs, frame, page_tokens, lanes, fc, blob, blob_size
    ):
        _lib().kvz_rans_encode(
            self._ctx,
            len(k_ptrs),
            _p(k_ptrs),
            _p(v_ptrs),
            frame,
            page_tokens,
            lanes,
            _p(fc),
            _p(blob),
            blob.shape[1],
            _p(blob_size),
        )

    def rans_decode(self, k_ptrs, v_ptrs, frame, page_tokens, lanes, fc, s2s, blob):
        bad = np.zeros(len(k_ptrs), dtype=np.int32)
        _lib().kvz_rans_decode(
            self._ctx,
            len(k_ptrs),
            _p(k_ptrs),
            _p(v_ptrs),
            frame,
            page_tokens,
            lanes,
            _p(fc),
            _p(s2s),
            _p(blob),
            blob.shape[1],
            _p(bad),
        )
        return bad
