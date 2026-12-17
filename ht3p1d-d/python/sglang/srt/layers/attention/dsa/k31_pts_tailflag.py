"""K31_PTS_TAILFLAG v2.0 (K3.1 campaign, wattn lane, WATTNR168.24, 12-01; default off): in-bounds tail rows for the FlashInfer prims_ts
sparse-MLA decode kernel (throughput_2cta family, native E4M3 KV) on the R6 tree's image (prims_ts 26bb6dc9 + vendored 784bfaf5 files).

Port of K31HT_MLA_TAILFLAG v1.2 (Grace's tree, 11-23) to 26bb6dc9, where the FP8 path stages each 128-key unit's rows in shared memory
(load_sparse_quad), gathers them through gather4_uniform_quad_slices and masks scores from read_sparse_mask's bitset. Stock stages every
token past a row's live length (and every -1 hole) as 0x7FFFFFFF | tag: an out-of-bounds TMA gather (zero fill) that makes a partly filled
last unit cost more than a full one. FLAG stages it as (the row's first index | bit 30 | tag) when that index is live; the mask tests bit
30 and the gather strips it, so TMA loads a row the query row attends anyway and its score is masked (P = 0; PV adds exact zeros).
Output (BF16 out + natural-log LSE) is meant to be bitwise equal to stock; the unit (kit/ptail) checks that, with a must-differ mutant.

Words (read once at import of the adapter): K31_PTS_TAILFLAG = 0 (off, nothing imported or patched) | 1 (on).
K31_PTS_TAILFLAG_MUTANT_UNSOUND = 0 | mask | guard (tests only: 'mask' keeps the stock mask and must change tail outputs; 'guard' drops
the anchor guard). Any mutant also turns the persistent CuTe DSL cache off in that process when the image exposes the switch.
apply() refuses (DECLINED line, nothing changed) on a GPU other than cc 10.7 or when gather.py / throughput_2cta/resources.py are not the
26bb6dc9 files this port copies (md5 below). Requires every KV pool to have < 2**30 rows (check_pool, once per pool, host only).
Compile-cache salt: this module and the DSL module are added to prims_ts's _kernel_source_files (meta.json source hash), AND (build 2,
WATTNR168.25) a salt (version, mode, both files' md5) joins _compile_cache_key's extra, so every prims_ts kernel compiled after apply() has
its own artifact NAME: FLAG and stock never share a persistent artifact, and a shared cache never ping-pongs recompiles between them.
(Build 1 salted only meta.json: the logged kernel names stayed stock's, ptail run 20261201-234851-wattn-ptail-9eff INVALID.)
"""
import hashlib
import os
import sys

VERSION = "v2.0"
# md5 of the 26bb6dc9 sources the DSL module copies from (git show 26bb6dc9:<path>)
_SRC_MD5 = {
    "helpers/gather.py": "062b4ea855a2fcc1a89aea236fc55156",
    "throughput_2cta/resources.py": "daf08fd197c714bc81a1b46c620a3254",
}
_STATE = {"applied": False, "declined": None, "calls": 0, "pools": 0, "mode": None}
_CHECKED_POOLS = set()


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _say(msg):
    print(msg, file=sys.stderr, flush=True)


def apply():
    """Patch once per process before any prims_ts plan compiles. Returns True when the FLAG kernel is in force."""
    if _STATE["applied"]:
        return True
    if _STATE["declined"] is not None:
        return False
    import torch

    mutant = os.environ.get("K31_PTS_TAILFLAG_MUTANT_UNSOUND", "0").strip()
    if mutant not in ("0", "mask", "guard"):
        raise ValueError(f"K31_PTS_TAILFLAG_MUTANT_UNSOUND must be 0, mask or guard; got {mutant!r}")
    dev = torch.cuda.get_device_name() if torch.cuda.is_available() else "none"
    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else (0, 0)
    if cc != (10, 7):
        _STATE["declined"] = "cc"
        _say(f"K31_PTS_TAILFLAG DECLINED reason=cc dev={dev!r} cc={cc} pid={os.getpid()}")
        return False
    from flashinfer.attention.prims_ts.kernels.mla_decode.helpers import gather as _G
    from flashinfer.attention.prims_ts.kernels.mla_decode.throughput_2cta import resources as _R

    got = {"helpers/gather.py": _md5(_G.__file__), "throughput_2cta/resources.py": _md5(_R.__file__)}
    bad = [f"{k}={v[:8]}" for k, v in got.items() if v != _SRC_MD5[k]]
    if bad:
        _STATE["declined"] = "tree"
        _say(f"K31_PTS_TAILFLAG DECLINED reason=tree want 26bb6dc9 sources, got {' '.join(bad)} pid={os.getpid()}")
        return False
    from . import _k31_pts_tailflag_dsl as dsl  # DSL bodies live in their own file (CuTe DSL reads function source)

    mode = {"0": "flag", "mask": "mask", "guard": "guard"}[mutant]
    patched = dsl.install(mode)
    import flashinfer.attention.prims_ts._compile_cache as cc_mod

    orig_files = cc_mod._kernel_source_files
    extra = (os.path.abspath(__file__), os.path.abspath(dsl.__file__))

    def _files():
        return tuple(orig_files()) + extra

    cc_mod._kernel_source_files = _files
    orig_key = cc_mod._compile_cache_key
    salt = ("K31_PTS_TAILFLAG", VERSION, mode, _md5(__file__), _md5(dsl.__file__))

    def _key(spec, options, extra=()):  # build 2: the salt joins the artifact NAME (FlashInfer hashes (spec, options, extra))
        return orig_key(spec, options, tuple(extra) + (salt,))

    cc_mod._compile_cache_key = _key
    patched.append("compile_cache_salt")
    patched.append("kernel_name_salt")
    if mutant != "0":  # tests only: a mutant shares the FLAG files' salt, so it must not load or write a persistent artifact
        try:
            import flashinfer.jit.cute_dsl_core as cdc

            if hasattr(cdc, "cute_dsl_cache_disabled"):
                cdc.cute_dsl_cache_disabled = lambda: True
                patched.append("cache_off_for_mutant")
        except ImportError:
            pass
    _STATE["applied"] = True
    _STATE["mode"] = mode
    _say(f"K31_PTS_TAILFLAG ENGAGED form=flag {VERSION} mutant={mutant} patched={','.join(patched)} md5={_md5(__file__)[:8]} "
         f"dsl_md5={_md5(dsl.__file__)[:8]} tree=26bb6dc9 dev={dev!r} cc={cc} pid={os.getpid()}")
    return True


def check_pool(kv_rows, head_dim=576):
    """From PrimsTSSparseMLA.forward on every host-side call (eager forwards and graph captures; replays run no Python): counts calls and,
    once per pool, checks that bit 30 is free (< 2**30 rows) and prints the on-path line."""
    _STATE["calls"] += 1
    key = (kv_rows.data_ptr(), kv_rows.numel())
    if key in _CHECKED_POOLS:
        return
    rows = kv_rows.numel() * kv_rows.element_size() // head_dim
    if _STATE["applied"] and rows >= (1 << 30):
        raise RuntimeError(f"K31_PTS_TAILFLAG: KV pool has {rows} rows >= 2**30; unset K31_PTS_TAILFLAG")
    _CHECKED_POOLS.add(key)
    _STATE["pools"] += 1
    _say(f"K31_PTS_TAILFLAG PATH form=flag {VERSION} applied={int(_STATE['applied'])} mode={_STATE['mode']} pool={_STATE['pools']} "
         f"pool_rows={rows} head_dim={head_dim} calls={_STATE['calls']} pid={os.getpid()}")


def stats():
    return dict(calls=_STATE["calls"], pools=_STATE["pools"], applied=_STATE["applied"], declined=_STATE["declined"], mode=_STATE["mode"])
