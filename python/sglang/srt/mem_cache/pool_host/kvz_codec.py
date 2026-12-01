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

CODEC_RAW, CODEC_ZSTD, CODEC_RANS = 0, 1, 2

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
        fn.argtypes = page_args + arena_args + [_PTR] * 5 + [_PTR, ctypes.c_int, ctypes.c_int]
    lib.kvz_rans_count.restype = ctypes.c_int
    lib.kvz_rans_count.argtypes = page_args + [ctypes.c_int, ctypes.c_int, _PTR]
    lib.kvz_rans_build.restype = None
    lib.kvz_rans_build.argtypes = [ctypes.c_int, _PTR, _PTR, _PTR]
    lib.kvz_prefault.restype = ctypes.c_int
    lib.kvz_prefault.argtypes = [_PTR, _PTR, ctypes.c_uint64]
    lib.kvz_rans_bits.restype = ctypes.c_int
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
    lib.kvz_rans_encode_grouped.restype = ctypes.c_int
    lib.kvz_rans_encode_grouped.argtypes = lib.kvz_rans_encode.argtypes + [ctypes.c_int]
    lib.kvz_rans_decode_grouped.restype = ctypes.c_int
    lib.kvz_rans_decode_grouped.argtypes = page_args + [
        ctypes.c_int,
        ctypes.c_int,
        _PTR,
        _PTR,
        ctypes.c_uint64,
        _PTR,
        ctypes.c_int,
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
        rans: Optional["RansTables"] = None,
    ):
        """Pages i: frames at k_ptrs[i] / v_ptrs[i] into the segments segs[i] (rANS with the
        trained ``rans`` tables, else zstd); fills ksize, vsize, codec (and crc). Returns the
        per-page error flags (0 = ok)."""
        bad = np.zeros(len(k_ptrs), dtype=np.int32)
        rc = _lib().kvz_compress(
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
            *_rans_args(rans, rans.fc if rans else None),
        )
        assert rc >= 0, rc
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
        rans: Optional["RansTables"] = None,
    ):
        """Inverse of ``compress`` into k_ptrs[i] / v_ptrs[i] (``rans`` for codec 2 pages);
        flags 2 for a CRC mismatch."""
        bad = np.zeros(len(k_ptrs), dtype=np.int32)
        rc = _lib().kvz_decompress(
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
            *_rans_args(rans, rans.dt if rans else None),
        )
        assert rc >= 0, rc
        return bad

    def prefault(self, arena: np.ndarray) -> None:
        _lib().kvz_prefault(self._ctx, _p(arena), arena.nbytes)

    def rans_encode(
        self, k_ptrs, v_ptrs, frame, page_tokens, lanes, fc, blob, blob_size, group=0
    ):
        lib = _lib()
        args = [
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
        ]
        rc = (
            lib.kvz_rans_encode_grouped(*args, group)
            if group
            else lib.kvz_rans_encode(*args)
        )
        assert rc == 0, rc

    def rans_decode(
        self, k_ptrs, v_ptrs, frame, page_tokens, lanes, fc, s2s, blob, group=0, dt=None
    ):
        """group 0: the per-page loop on (fc, s2s); else the grouped decoder on ``dt``."""
        lib = _lib()
        bad = np.zeros(len(k_ptrs), dtype=np.int32)
        head = [self._ctx, len(k_ptrs), _p(k_ptrs), _p(v_ptrs), frame, page_tokens, lanes]
        tail = [_p(blob), blob.shape[1], _p(bad)]
        rc = (
            lib.kvz_rans_decode_grouped(*head, _p(dt), *tail, group)
            if group
            else lib.kvz_rans_decode(*head, _p(fc), _p(s2s), *tail)
        )
        assert rc >= 0, rc
        return bad


def rans_bits() -> int:
    return _lib().kvz_rans_bits()


def rans_dt(fc: np.ndarray, s2s: np.ndarray) -> np.ndarray:
    """The grouped decoder's table from (fc, s2s):
    dt[ctx << bits | slot] = sym | freq << 8 | (slot - cum) << 20."""
    m = 1 << rans_bits()
    sym = s2s.reshape(-1, m)
    e = np.take_along_axis(fc.reshape(-1, 256), sym.astype(np.int64), 1)
    bias = np.arange(m, dtype=np.uint32)[None, :] - (e & 0xFFFF)
    return np.ascontiguousarray((sym | ((e >> 16) << 8) | (bias << 20)).reshape(-1))


def _rans_args(rans: Optional["RansTables"], table: Optional[np.ndarray]) -> tuple:
    return (_p(table), rans.page_tokens, rans.lanes) if rans else (None, 0, 0)


class RansTables:
    """Per-channel rANS tables for one page geometry (``frame`` bytes of ``page_tokens`` token
    rows per K / V), trained from the byte counts of the first pages written: context j is byte j
    of a token's K row then V row. Encoder table ``fc`` 1 KB and decoder table ``dt``
    4 << bits B per context."""

    def __init__(self, frame: int, page_tokens: int):
        row = frame // page_tokens
        self.frame, self.page_tokens, self.nctx = frame, page_tokens, 2 * row
        # lanes split a page's contexts into runs inside the K row or the V row, each long
        # enough that its 20-byte header stays small beside its words
        self.lanes = next(
            n
            for n in range(32, 0, -1)
            if 2 * row % n == 0
            and row % (2 * row // n) == 0
            and 2 * row // n >= min(256, row)
        )
        self.counts: Optional[np.ndarray] = np.zeros(self.nctx * 256, np.uint32)
        self.pages = 0
        self.fc: Optional[np.ndarray] = None
        self.dt: Optional[np.ndarray] = None

    @staticmethod
    def nbytes(nctx: int) -> int:
        return nctx * (4 * 256 * 2 + (4 << rans_bits()))

    def count(self, codec: PageCodec, k_ptrs, v_ptrs) -> None:
        rc = _lib().kvz_rans_count(
            codec._ctx,
            len(k_ptrs),
            _p(k_ptrs),
            _p(v_ptrs),
            self.frame,
            self.page_tokens,
            self.lanes,
            _p(self.counts),
        )
        assert rc == 0, rc
        self.pages += len(k_ptrs)

    def build(self) -> None:
        fc = np.empty(self.nctx * 256, np.uint32)
        dt = np.empty(self.nctx << rans_bits(), np.uint32)
        _lib().kvz_rans_build(self.nctx, _p(self.counts), _p(fc), _p(dt))
        # dt before fc: a page is coded with fc only once the decoder can read it
        self.dt = dt
        self.fc = fc
        self.counts = None