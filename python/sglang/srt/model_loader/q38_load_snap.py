"""Per-rank load snapshot for unofficial (harness-only) boots: SGLANG_Q38_LOAD_SNAP=1 (TOOLS22, 12-17).

weight_utils.buffered_multi_thread_safetensors_weights_iterator hands the target model's iterator to iterate() when
the F2 key filter is bound to an allowlisted model class. The first boot with a given key runs the normal loop and, at
its end, writes every byte range the loop changed (parameters, buffers, tensors held in module attributes) to one file
per rank on node-local /raid. A later boot with the same key restores those ranges into the freshly built model at
the start of the loop and yields no checkpoint tensors. load_weights then runs its post-loop steps (in_proj fusion,
fp8d attach) and the loader runs process_weights_after_loading on the restored state, exactly as in a normal boot.

Key (directory k-<sha1[:16]>): image tag, python / torch / CUDA versions, sglang package file stats (overlays
included), checkpoint file stats and config.json, resolved server args (minus per-boot fields), SGLANG_* env (minus
load-path, A/B, path and port keys), model class and config, world size. Per rank the file must also match the rank
tuple, the tensor structure (names, dtypes, shapes, strides, storages) and the attribute-change record. Anything that
fails before the first restored byte falls back to the normal load; a restore whose read-back check fails runs the
normal loop over it. Never for scored runs: preflight --scored rejects SGLANG_Q38_LOAD_* keys and this mount.

Env: SGLANG_Q38_LOAD_SNAP_DIR (must end in yangminl-q38snap), _MODE rw|ro|wo|off, _IMG, _CLASSES, _KEEP (3),
_MAXGB (600), _RESERVE_GB (200), _THREADS (8), _CHUNK_MB (64), _SMALL (bytes, 4 MiB), _ATTR_OK (regex, ^_l71_),
_IGNORE (env keys left out of the key), _STRICT (ambiguous small ranges -> miss), _TEST_STAGE_CPU (tests only).
"""

import collections
import contextlib
import copy
import enum
import fcntl
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import struct
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

logger = logging.getLogger(__name__)

FORMAT = "q38snap-1"
MAGIC = b"Q38SNAP1"
ALIGN = 4096
SALIGN = 64
ROOT_NAME = "yangminl-q38snap"
CPU_FP_MAX = 1 << 30  # CPU ranges above this get host sums during I/O instead of torch fingerprints
CPU_PIECE = 256 << 20
_M64 = (1 << 64) - 1
_KDIR = re.compile(r"^k-[0-9a-f]{16}$")
_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_ENV_SKIP_PREFIX = ("SGLANG_Q38_AB_", "SGLANG_Q38_LOAD", "SGLANG_LOAD_POPULATE", "SGLANG_SIMULATE_ACC_",
                    "SGLANG_TORCH_PROFILER")
_ENV_SKIP_SUFFIX = ("_DIR", "_PATH", "_FILE", "_PORT", "_HOST", "_ADDR", "_URL")
_ARG_SKIP_TOKENS = frozenset(("port", "host", "addr", "url", "log", "trace", "watchdog", "timeout", "metrics", "seed",
                              "key", "token", "secret", "password"))
_ARG_SKIP_SUFFIX = ("_dir", "_file", "_path", "_folder")
_MOD_SKIP = frozenset((
    "_parameters", "_buffers", "_modules", "_non_persistent_buffers_set", "_backward_pre_hooks", "_backward_hooks",
    "_is_full_backward_hook", "_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
    "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_state_dict_hooks", "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"))
_TB = getattr(torch._C, "TensorBase", None) or torch._C._TensorBase
_COPY = _TB.copy_  # the slab loader patches torch.Tensor.copy_; snapshot copies bypass it


class Skip(Exception):
    """Expected reason not to hit or not to dump."""


def _env(k, d=""):
    return os.environ.get(k, d)


def _on(k):
    return _env(k, "0") not in ("", "0")


def _int(k, d):
    try:
        return int(_env(k, "") or d)
    except ValueError:
        return d


def _al(x, a):
    return (x + a - 1) // a * a


def _short(e):
    return ("%s: %s" % (type(e).__name__, e)).replace("\n", " ")[:200]


def enabled_for(model):
    if _env("SGLANG_Q38_LOAD_SNAP_MODE", "rw") == "off":
        return False
    names = [c.strip() for c in _env("SGLANG_Q38_LOAD_SNAP_CLASSES", "Qwen4ExpForConditionalGeneration").split(",")]
    return type(model).__name__ in names


# ---------------------------------------------------------------- context and key


def _rank_world():
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except Exception:  # noqa: BLE001
        pass
    return 0, 1


def _server_args():
    sa = None
    try:
        from sglang.srt.runtime_context import get_server_args

        sa = get_server_args()
    except Exception:  # noqa: BLE001
        sa = None
    if sa is None:
        return None
    try:
        d = sa.resolved_dict()
    except Exception:  # noqa: BLE001
        d = dict(vars(sa))
    out = {}
    for k, v in d.items():
        if k.startswith("_") or k.endswith(_ARG_SKIP_SUFFIX) or _ARG_SKIP_TOKENS & set(k.split("_")):
            continue
        if k == "served_model_name":
            continue
        out[k] = _ADDR.sub("", repr(v))
    return out


def _context():
    """rank / world / rank tuple / filtered server args (tests replace this)."""
    rank, world = _rank_world()
    ranks = {"world": rank}
    try:
        from sglang.srt.distributed import parallel_state as ps

        for nm, fn in (("tp", "get_tensor_model_parallel_rank"), ("ep", "get_moe_expert_parallel_rank")):
            try:
                ranks[nm] = int(getattr(ps, fn)())
            except Exception:  # noqa: BLE001
                ranks[nm] = None
        try:
            ranks["pp"] = int(ps.get_pp_group().rank_in_group)
        except Exception:  # noqa: BLE001
            ranks["pp"] = None
    except Exception:  # noqa: BLE001
        pass
    ranks["dev"] = torch.cuda.current_device() if torch.cuda.is_available() else -1
    args = _server_args()
    return {"rank": rank, "world": world, "ranks": ranks, "args": args, "args_err": args is None}


def _pkg_root():
    try:
        import sglang

        return os.path.dirname(os.path.abspath(sglang.__file__))
    except Exception:  # noqa: BLE001
        return None


def _tree_digest(root):
    """sha1 over (relpath, size, mtime_ns) of every file under root except __pycache__ (0.02 s for 5K files)."""
    if not root:
        return None
    h, n = hashlib.sha1(), 0
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d != "__pycache__")
        for f in sorted(fns):
            p = os.path.join(dp, f)
            try:
                s = os.stat(p)
            except OSError:
                continue
            h.update(("%s\0%d\0%d\n" % (os.path.relpath(p, root), s.st_size, s.st_mtime_ns)).encode())
            n += 1
    return "%s/%d" % (h.hexdigest(), n)


def _sha1_file(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(functools.partial(f.read, 1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _env_key():
    ign = {k.strip() for k in _env("SGLANG_Q38_LOAD_SNAP_IGNORE").split(",") if k.strip()}
    return {k: v for k, v in sorted(os.environ.items())
            if (k.startswith("SGLANG_") or k.startswith("SGL_")) and not k.startswith(_ENV_SKIP_PREFIX)
            and not k.endswith(_ENV_SKIP_SUFFIX) and k not in ign}


def _cfg_digest(model):
    cfg = getattr(model, "config", None)
    try:
        s = cfg.to_json_string(use_diff=False)
    except Exception:  # noqa: BLE001
        s = _ADDR.sub("", repr(cfg))
    return hashlib.sha1(s.encode()).hexdigest()


def key_fields(model, files, ctx):
    mf = []
    for f in sorted(files):
        s = os.stat(f)
        mf.append([os.path.basename(f), s.st_size, s.st_mtime_ns])
    cj = os.path.join(os.path.dirname(sorted(files)[0]), "config.json") if files else ""
    return {
        "format": FORMAT,
        "img": _env("SGLANG_Q38_LOAD_SNAP_IMG"),
        "py": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "torch_git": getattr(torch.version, "git_version", ""),
        "sglang": _tree_digest(_pkg_root()),
        "model_dir": os.path.dirname(sorted(files)[0]) if files else "",
        "files": mf,
        "config_json": _sha1_file(cj) if cj and os.path.exists(cj) else None,
        "args": ctx.get("args"),
        "env": _env_key(),
        "cls": "%s.%s" % (type(model).__module__, type(model).__qualname__),
        "model_config": _cfg_digest(model),
        "world": ctx.get("world"),
    }


def key_of(fields):
    return hashlib.sha1(json.dumps(fields, sort_keys=True, default=repr).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- inventory


def _ok_tensor(t):
    try:
        return (isinstance(t, torch.Tensor) and t.layout == torch.strided and t.device.type in ("cuda", "cpu")
                and t.numel() > 0)
    except Exception:  # noqa: BLE001
        return False


def _plain_obj(v):
    return (hasattr(v, "__dict__") and not isinstance(v, (type, types.FunctionType, types.MethodType, types.ModuleType,
                                                          types.BuiltinFunctionType, functools.partial, torch.Tensor,
                                                          torch.nn.Module)))


def _vars(v):
    try:
        return list(vars(v).items())
    except TypeError:
        return []


def _tensors_in(v):
    """tensors directly in v, or one level into a list / tuple / dict: [(suffix, tensor)]"""
    if isinstance(v, torch.Tensor):
        return [("", v)]
    if isinstance(v, (list, tuple)):
        return [("[%d]" % i, x) for i, x in enumerate(v) if isinstance(x, torch.Tensor)]
    if isinstance(v, dict):
        return [("[%r]" % (k,), x) for k, x in v.items() if isinstance(x, torch.Tensor)]
    return []


class Inventory:
    """Every strided CPU / CUDA tensor the model reaches: parameters (.data), buffers, tensors in module attributes
    (and one level into plain objects and containers there). Storages are deduplicated; each storage's tensor spans
    are merged into byte intervals."""

    def __init__(self, model):
        ents = [(n, "p", p.data) for n, p in model.named_parameters(remove_duplicate=False)]
        ents += [(n, "b", b) for n, b in model.named_buffers(remove_duplicate=False)]
        seen_obj = set()
        for mn, m in model.named_modules():
            pre = mn + "." if mn else ""
            for k, v in _vars(m):
                if k in _MOD_SKIP or isinstance(v, torch.nn.Parameter):
                    continue
                for suf, t in _tensors_in(v):
                    ents.append((pre + k + suf, "a", t))
                if _plain_obj(v) and id(v) not in seen_obj:
                    seen_obj.add(id(v))
                    for kk, vv in _vars(v):
                        for suf, t in _tensors_in(vv):
                            ents.append(("%s%s.%s%s" % (pre, k, kk, suf), "o", t))
        self.storages = []  # [dev type, dev index, nbytes]
        self.ptrs = []
        self.st_obj = []
        self.manifest = []
        self.skipped = self.foreign = 0
        cur_dev = torch.cuda.current_device() if torch.cuda.is_available() else None
        idx = {}
        spans = collections.defaultdict(list)
        for name, kind, t in ents:
            if not _ok_tensor(t):
                self.skipped += 1
                continue
            try:
                st = t.untyped_storage()
            except Exception:  # noqa: BLE001
                self.skipped += 1
                continue
            dev = t.device
            di = dev.index if dev.index is not None else -1
            if dev.type == "cuda" and di != cur_dev:
                self.foreign += 1  # never touch another GPU: a read would open a CUDA context on it
                continue
            k = (dev.type, di, st.data_ptr())
            sref = idx.get(k)
            if sref is None:
                sref = idx[k] = len(self.storages)
                self.storages.append([dev.type, di, st.nbytes()])
                self.ptrs.append(st.data_ptr())
                self.st_obj.append(st)
            es = t.element_size()
            a = t.storage_offset() * es
            b = a + (sum((s - 1) * d for s, d in zip(t.shape, t.stride())) + 1) * es
            spans[sref].append((a, b, kind == "p"))
            self.manifest.append([name, kind, str(t.dtype), list(t.shape), list(t.stride()), t.storage_offset(), sref])
        self.iv = []  # [sref, a, b, has_param]
        for sref in range(len(self.storages)):
            cur = None
            for a, b, isp in sorted(spans[sref]):
                if cur is not None and a <= cur[2]:
                    cur[2] = max(cur[2], b)
                    cur[3] = cur[3] or isp
                else:
                    cur = [sref, a, b, isp]
                    self.iv.append(cur)

    def view(self, i):
        """uint8 view of interval i"""
        sref, a, b, _ = self.iv[i]
        st = self.st_obj[sref]
        return torch.empty(0, dtype=torch.uint8, device=st.device).set_(st, a, (b - a,), (1,))

    def dev(self, i):
        return self.storages[self.iv[i][0]][0]


# ---------------------------------------------------------------- fingerprints and sums


def _fp_parts(v):
    """[sum, sum[1::2], sum[::3]] of the int64 words of the 8-aligned body, plus a weighted head/tail sum: 0-d int64
    tensors on v's device (no large temporaries)."""
    n = v.numel()
    h = min((-v.storage_offset()) % 8, n)
    m = (n - h) // 8 * 8
    z = torch.zeros((), dtype=torch.int64, device=v.device)
    if m:
        w = v[h:h + m].view(torch.int64)
        parts = [w.sum(), w[1::2].sum() if w.numel() > 1 else z, w[::3].sum()]
    else:
        parts = [z, z, z]
    ht = torch.cat([v[:h], v[h + m:]])
    if ht.numel():
        wt = torch.arange(1, ht.numel() + 1, dtype=torch.int64, device=v.device)
        parts.append((ht.to(torch.int64) * wt).sum())
    else:
        parts.append(z)
    return parts


def fingerprints(views):
    """list of [4 ints] (or None for CPU views above CPU_FP_MAX), one host sync per device"""
    out = [None] * len(views)
    by_dev = collections.defaultdict(list)
    for i, v in enumerate(views):
        if v.device.type == "cpu" and v.numel() > CPU_FP_MAX:
            continue
        by_dev[str(v.device)].append(i)
    for _, ids in by_dev.items():
        flat = []
        for i in ids:
            flat.extend(_fp_parts(views[i]))
        vals = torch.stack(flat).cpu().tolist()
        for j, i in enumerate(ids):
            out[i] = [int(x) & _M64 for x in vals[4 * j:4 * j + 4]]
    return out


def _wsum(a):
    """order-independent sum of the int64 words of a (numpy uint8), plus a weighted sum of the trailing bytes"""
    n = a.size
    m = n // 8 * 8
    s = int(a[:m].view(np.int64).sum(dtype=np.int64)) if m else 0
    if m < n:
        t = a[m:].astype(np.int64)
        s += int((t * np.arange(1, t.size + 1, dtype=np.int64)).sum()) * 1000003
    return s & _M64


def _small_bytes(views):
    """exact host copies (numpy uint8) of small views, one D2H per device"""
    out = [None] * len(views)
    by_dev = collections.defaultdict(list)
    for i, v in enumerate(views):
        by_dev[str(v.device)].append(i)
    for _, ids in by_dev.items():
        cat = torch.cat([views[i] for i in ids]).cpu().numpy()
        o = 0
        for i in ids:
            n = views[i].numel()
            out[i] = cat[o:o + n].copy()
            o += n
    return out


# ---------------------------------------------------------------- attributes


_SIMPLE_T = (type(None), bool, int, float, complex, str, bytes, torch.dtype, torch.device, enum.Enum)


def _simple(v, d=0):
    if isinstance(v, _SIMPLE_T):
        return True
    if d >= 3:
        return False
    if isinstance(v, (tuple, list, set, frozenset)):
        return len(v) <= 4096 and all(_simple(x, d + 1) for x in v)
    if isinstance(v, dict):
        return len(v) <= 4096 and all(_simple(k, d + 1) and _simple(x, d + 1) for k, x in v.items())
    return False


def attr_state(model):
    """{path: ('s', value) | ('i', id, type)} over module attributes (one level into plain objects) and parameter
    attributes; tensors are covered by Inventory"""
    out = {}
    seen = set()

    def rec(path, v):
        if _simple(v):
            out[path] = ("s", copy.deepcopy(v))
        else:
            out[path] = ("i", id(v), type(v).__name__)

    for mn, m in model.named_modules():
        for k, v in _vars(m):
            if k in _MOD_SKIP or _tensors_in(v) and not isinstance(v, (list, tuple, dict)):
                continue
            rec(("m", mn, k), v)
            if _plain_obj(v) and id(v) not in seen:
                seen.add(id(v))
                for kk, vv in _vars(v):
                    if not isinstance(vv, torch.Tensor):
                        rec(("o", mn, k, kk), vv)
    for pn, p in model.named_parameters(remove_duplicate=False):
        for k, v in _vars(p):
            if not isinstance(v, torch.Tensor):
                rec(("p", pn, k), v)
    return out


def _canon(v):
    if isinstance(v, (set, frozenset)):
        return "{%s}" % ",".join(sorted(_canon(x) for x in v))
    if isinstance(v, (list, tuple)):
        return "%s%s" % (type(v).__name__, [_canon(x) for x in v])
    if isinstance(v, dict):
        return "{%s}" % ",".join("%s:%s" % (_canon(k), _canon(x)) for k, x in v.items())
    return _ADDR.sub("", repr(v))


def attr_digest(state):
    """{owner: sha1[:12]} of the simple attribute values, owner = module name (or parameter name)"""
    by = collections.defaultdict(list)
    for path, val in state.items():
        if val[0] == "s":
            by[path[1]].append((path[2:], val[1]))
    return {o: hashlib.sha1("|".join(sorted("%s=%s" % (_canon(p), _canon(x)) for p, x in v)).encode()).hexdigest()[:12]
            for o, v in by.items()}


def enc(v):
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return {"f": v.hex()}
    if isinstance(v, bytes):
        return {"b": v.hex()}
    if isinstance(v, torch.dtype):
        return {"dt": str(v).replace("torch.", "")}
    if isinstance(v, torch.device):
        return {"dv": str(v)}
    if isinstance(v, tuple):
        return {"t": [enc(x) for x in v]}
    if isinstance(v, list):
        return [enc(x) for x in v]
    if isinstance(v, dict):
        return {"d": [[enc(k), enc(x)] for k, x in v.items()]}
    if isinstance(v, (set, frozenset)):
        return {"s" if isinstance(v, set) else "fs": [enc(x) for x in v]}
    raise Skip("attr value not encodable: %s" % type(v).__name__)


def dec(v):
    if isinstance(v, list):
        return [dec(x) for x in v]
    if isinstance(v, dict):
        (k, x), = v.items()
        if k == "f":
            return float.fromhex(x)
        if k == "b":
            return bytes.fromhex(x)
        if k == "dt":
            return getattr(torch, x)
        if k == "dv":
            return torch.device(x)
        if k == "t":
            return tuple(dec(y) for y in x)
        if k == "d":
            return {_hashable(dec(a)): dec(b) for a, b in x}
        if k == "s":
            return {_hashable(dec(y)) for y in x}
        if k == "fs":
            return frozenset(_hashable(dec(y)) for y in x)
    return v


def _hashable(k):
    return tuple(k) if isinstance(k, list) else k


def attr_delta(pre, post, ok):
    """(replay [(path, enc value)], bad [path]): simple values that changed or appeared are replayed; any other change
    (identity change, removal, new non-simple value) makes the dump unsafe unless the attribute name matches ok"""
    replay, bad = [], []
    for path, val in post.items():
        old = pre.get(path)
        try:
            same = old == val
        except Exception:  # noqa: BLE001
            same = False
        if same:
            continue
        name = path[2]
        if val[0] == "s" and path[0] in ("m", "o", "p"):
            replay.append([list(path), enc(val[1])])
        elif not ok.search(name):
            bad.append(path)
    for path in pre:
        if path not in post and not ok.search(path[2]):
            bad.append(path)
    return replay, bad


def apply_replay(model, replay):
    mods = dict(model.named_modules())
    params = dict(model.named_parameters(remove_duplicate=False))
    for path, v in replay:
        v = dec(v)
        if path[0] == "m":
            setattr(mods[path[1]], path[2], v)
        elif path[0] == "o":
            setattr(getattr(mods[path[1]], path[2]), path[3], v)
        elif path[0] == "p":
            setattr(params[path[1]], path[2], v)


# ---------------------------------------------------------------- slab interplay


def active_slab():
    m = sys.modules.get("sglang.srt.model_loader.slab_loader")
    s = getattr(m, "_ACTIVE", None) if m is not None else None
    if s is not None:
        return s
    for c in getattr(torch.Tensor.copy_, "__closure__", None) or ():
        try:
            v = c.cell_contents
        except ValueError:
            continue
        if type(v).__name__ == "SlabLoader":
            return v
    return None


def flush_slab():
    """write the active slab loader's staged regions and move its host-staged small params back (interception stays
    on); returns the number of partial mirrors written, -1 without a slab"""
    s = active_slab()
    if s is None:
        return -1
    if hasattr(s, "flush"):
        return s.flush()
    n = 0
    for ptr in list(s.open):  # stock slab_loader: the first half of close()
        p = s.params[ptr]
        for dst, hv in s.open[ptr][2]:
            s.orig(dst, hv)
        s.n_partial += 1
        s._retire(ptr, p)
        n += 1
    for p, d in getattr(s, "small", ()):
        s.orig(d, p.data)
        p.data = d
    if hasattr(s, "small"):
        s.small = []
    return n


# ---------------------------------------------------------------- file I/O


def _pread_full(fd, arr, off):
    mv = memoryview(arr).cast("B")
    got, n = 0, len(mv)
    while got < n:
        r = os.preadv(fd, [mv[got:]], off + got)
        if r <= 0:
            raise IOError("short read at %d (%d of %d)" % (off + got, got, n))
        got += r


def _pwrite_full(fd, arr, off):
    mv = memoryview(arr).cast("B")
    got, n = 0, len(mv)
    while got < n:
        r = os.pwritev(fd, [mv[got:]], off + got)
        if r <= 0:
            raise IOError("short write at %d" % (off + got))
        got += r


def read_header(path):
    with open(path, "rb") as f:
        head = f.read(16)
        if len(head) < 16 or head[:8] != MAGIC:
            raise Skip("bad_magic")
        (hl,) = struct.unpack("<Q", head[8:16])
        if hl > (512 << 20):
            raise Skip("bad_header_len")
        hb = f.read(hl)
    if len(hb) != hl:
        raise Skip("short_header")
    hdr = json.loads(hb)
    d = _al(16 + hl, ALIGN)
    size = os.path.getsize(path)
    if size != d + hdr["data_len"]:
        raise Skip("size %d != %d" % (size, d + hdr["data_len"]))
    hdr["_data"] = d
    return hdr


def _host_buf(n, pin):
    return torch.empty(n, dtype=torch.uint8, pin_memory=pin)


def _batches(items, chunk):
    """items: [(iv idx, file off, nbytes)] in file order -> [(file off, nbytes, [(iv idx, iv off, buf off, n)])] with
    every batch at most chunk bytes (alignment padding inside a batch is read / written as well)"""
    out = []
    cur = None
    for i, off, n in items:
        o = 0
        while o < n:
            pn = min(chunk, n - o)
            fo = off + o
            if cur is not None and fo + pn - cur[0] <= chunk and fo >= cur[0] + cur[1]:
                cur[2].append((i, o, fo - cur[0], pn))
                cur[1] = fo + pn - cur[0]
            else:
                cur = [fo, pn, [(i, o, 0, pn)]]
                out.append(cur)
            o += pn
    return [tuple(b) for b in out]


class _Pipe:
    """pinned staging ring + copy stream; H2D on restore, D2H on dump; host I/O in a thread pool"""

    def __init__(self, threads, chunk, nbatches):
        self.cuda = torch.cuda.is_available()
        self.nb = max(1, min(threads + 2, nbatches))
        self.bufs = [_host_buf(chunk, self.cuda) for _ in range(self.nb)]
        self.npb = [b.numpy() for b in self.bufs]
        self.stream = torch.cuda.Stream() if self.cuda else None

    def ctx(self):
        return torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext()

    def event(self):
        if self.stream is None:
            return None
        ev = torch.cuda.Event()
        ev.record(self.stream)
        return ev

    def restore(self, ex, fd, batches, views):
        def rd(bi, off, n, ev):
            if ev is not None:
                ev.synchronize()
            _pread_full(fd, self.npb[bi][:n], off)

        evs = [None] * self.nb
        pend = collections.deque()

        def issue(k, bi, fut):
            fut.result()
            _, _, pieces = batches[k]
            with self.ctx():
                for i, o, bo, pn in pieces:
                    _COPY(views[i][o:o + pn], self.bufs[bi][bo:bo + pn], True)
                evs[bi] = self.event()

        for k, (off, n, _) in enumerate(batches):
            bi = k % self.nb
            if len(pend) == self.nb:
                issue(*pend.popleft())
            pend.append((k, bi, ex.submit(rd, bi, off, n, evs[bi])))
        while pend:
            issue(*pend.popleft())
        if self.stream is not None:
            self.stream.synchronize()

    def dump(self, ex, fd, batches, views):
        def wr(bi, off, n, ev):
            if ev is not None:
                ev.synchronize()
            _pwrite_full(fd, self.npb[bi][:n], off)

        futs = [None] * self.nb
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream())
        for k, (off, n, pieces) in enumerate(batches):
            bi = k % self.nb
            if futs[bi] is not None:
                futs[bi].result()
            with self.ctx():
                for i, o, bo, pn in pieces:
                    _COPY(self.bufs[bi][bo:bo + pn], views[i][o:o + pn], True)
                ev = self.event()
            futs[bi] = ex.submit(wr, bi, off, n, ev)
        for f in futs:
            if f is not None:
                f.result()


def _cpu_io(ex, fd, items, write):
    """direct host I/O between file and CPU tensor memory in CPU_PIECE pieces; returns {iv idx: word sum}"""
    def task(arr, off):
        if write:
            s = _wsum(arr)
            _pwrite_full(fd, arr, off)
            return s
        _pread_full(fd, arr, off)
        return _wsum(arr)

    futs = []
    for i, off, arr in items:
        for o in range(0, arr.size, CPU_PIECE):
            futs.append((i, ex.submit(task, arr[o:o + CPU_PIECE], off + o)))
    sums = collections.defaultdict(int)
    for i, f in futs:
        sums[i] = (sums[i] + f.result()) & _M64
    return dict(sums)


def evict(root, cur, keep, maxgb):
    """keep the newest `keep` key dirs (cur always) within maxgb; remove the rest. Only k-<16 hex> dirs under a root
    named yangminl-q38snap are touched."""
    if os.path.basename(os.path.normpath(root)) != ROOT_NAME:
        return []

    def du(p):
        t = 0
        for dp, _, fns in os.walk(p):
            for f in fns:
                try:
                    t += os.lstat(os.path.join(dp, f)).st_size
                except OSError:
                    pass
        return t

    removed = []
    with open(os.path.join(root, ".lock"), "a") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            ents = []
            for d in os.listdir(root):
                p = os.path.join(root, d)
                if d == cur or not _KDIR.match(d) or not os.path.isdir(p):
                    continue
                ents.append((os.stat(p).st_mtime_ns, d, du(p)))
            ents.sort(reverse=True)
            total = du(os.path.join(root, cur)) if os.path.isdir(os.path.join(root, cur)) else 0
            kept = 1
            for _, d, sz in ents:
                if kept < keep and total + sz <= maxgb * 1e9:
                    kept += 1
                    total += sz
                    continue
                shutil.rmtree(os.path.join(root, d), ignore_errors=True)
                removed.append(d)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return removed


# ---------------------------------------------------------------- the snapshot


class Snap:
    def __init__(self, model, files, ctx=None):
        self.model = model
        self.files = list(files)
        self.root = _env("SGLANG_Q38_LOAD_SNAP_DIR")
        self.mode = _env("SGLANG_Q38_LOAD_SNAP_MODE", "rw")
        self.small_max = _int("SGLANG_Q38_LOAD_SNAP_SMALL", 4 << 20)
        self.threads = max(1, _int("SGLANG_Q38_LOAD_SNAP_THREADS", 8))
        self.chunk = max(1, _int("SGLANG_Q38_LOAD_SNAP_CHUNK_MB", 64)) << 20
        self.chunk = _int("SGLANG_Q38_LOAD_SNAP_CHUNK_BYTES", self.chunk)  # tests
        self.keep = max(1, _int("SGLANG_Q38_LOAD_SNAP_KEEP", 3))
        self.maxgb = _int("SGLANG_Q38_LOAD_SNAP_MAXGB", 600)
        self.reserve = _int("SGLANG_Q38_LOAD_SNAP_RESERVE_GB", 200)
        self.strict = _on("SGLANG_Q38_LOAD_SNAP_STRICT")
        self.stage_cpu = _on("SGLANG_Q38_LOAD_SNAP_TEST_STAGE_CPU")
        self.attr_ok = re.compile(_env("SGLANG_Q38_LOAD_SNAP_ATTR_OK", r"^_l71_"))
        self.ctx = ctx if ctx is not None else _context()
        self.rank = self.ctx["rank"]
        self.cur_dev = torch.cuda.current_device() if torch.cuda.is_available() else -1
        self.stats = {}
        self.hdr = None
        self.key = None

    # -- shared
    def _sync(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _restorable(self, inv, i):
        typ, di, _ = inv.storages[inv.iv[i][0]]
        return typ == "cpu" or di == self.cur_dev

    def _capture(self, inv):
        small_ids = [i for i, (_, a, b, _) in enumerate(inv.iv) if b - a <= self.small_max]
        big_ids = [i for i, (_, a, b, _) in enumerate(inv.iv) if b - a > self.small_max]
        sb = _small_bytes([inv.view(i) for i in small_ids]) if small_ids else []
        fp = fingerprints([inv.view(i) for i in big_ids]) if big_ids else []
        return dict(zip(small_ids, sb)), dict(zip(big_ids, fp))

    # -- decision
    def prepare(self):
        """('off'|'miss'|'hit', reason)"""
        if not self.root:
            return "off", "no_dir"
        if os.path.basename(os.path.normpath(self.root)) != ROOT_NAME:
            return "off", "bad_dir"
        if getattr(self.model, "secondary_weights", ()):
            return "off", "secondary_weights"
        if self.ctx.get("args_err"):
            return "off", "no_server_args"  # the key would not cover the server args
        t0 = time.perf_counter()
        self.stats["slab_flush"] = flush_slab()
        self._sync()
        self.fields = key_fields(self.model, self.files, self.ctx)
        self.key = key_of(self.fields)
        self.kdir = os.path.join(self.root, "k-" + self.key)
        self.path = os.path.join(self.kdir, "r%d.snap" % self.rank)
        self.inv = Inventory(self.model)
        self.stats["t_key"] = time.perf_counter() - t0
        if self.mode == "wo":
            return "miss", "mode_wo"
        if not os.path.exists(self.path):
            return "miss", "absent"
        try:
            hdr = read_header(self.path)
        except Skip as e:
            return "miss", "bad_file:%s" % e
        except (OSError, ValueError, KeyError) as e:
            return "miss", "bad_file:%s" % _short(e)
        if hdr.get("format") != FORMAT or hdr.get("key") != self.key:
            return "miss", "stale_key"
        if hdr.get("ranks") != self.ctx["ranks"]:
            return "miss", "ranks"
        if hdr["storages"] != self.inv.storages or hdr["manifest"] != self.inv.manifest:
            return "miss", "structure"
        if [iv[:3] for iv in hdr["iv"]] != [[s, a, b] for s, a, b, _ in self.inv.iv]:
            return "miss", "intervals"
        # pre-state: small ranges exact, big ranges by fingerprint (informational unless STRICT)
        sb, fp = self._capture(self.inv)
        fd = os.open(self.path, os.O_RDONLY)
        try:
            small = np.empty(hdr["small_len"], dtype=np.uint8)
            if small.size:
                _pread_full(fd, small, hdr["_data"])
        finally:
            os.close(fd)
        amb = nzdiff = zfix = bigdiff = 0
        self.zfix_ids = []
        for i, e in enumerate(hdr["iv"]):
            c = e[3]
            if c in ("c", "u"):
                pre_d = small[e[5]:e[5] + e[2] - e[1]]
                hp = sb[i]
                if c == "c":
                    post_d = small[e[6]:e[6] + e[2] - e[1]]
                    amb += int(((pre_d == post_d) & (hp != pre_d)).sum())
                elif not np.array_equal(hp, pre_d):
                    nzdiff += 1
            elif c == "z":
                if sb[i].any():
                    zfix += 1
                    self.zfix_ids.append(i)
            elif c in ("B", "x") and e[7] is not None and fp.get(i) is not None and fp[i] != e[7]:
                bigdiff += 1
        cur_dig = attr_digest(attr_state(self.model))
        adiff = sorted(o for o, d in hdr["attr_digest"].items() if cur_dig.get(o) != d)
        adiff += sorted(o for o in cur_dig if o not in hdr["attr_digest"])
        self.stats.update(amb=amb, nzdiff=nzdiff, zfix=zfix, bigdiff=bigdiff, attrdiff=len(adiff),
                          attrdiff_names=",".join(adiff[:4]))
        self.small = small
        self.hdr = hdr
        self.stats["t_prepare"] = time.perf_counter() - t0
        if self.strict and (amb or nzdiff or zfix or adiff):
            return "miss", "strict_pre"
        return "hit", "ok"

    # -- hit
    def restore(self):
        t0 = time.perf_counter()
        hdr, inv, small = self.hdr, self.inv, self.small
        D = hdr["_data"]
        stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        keep = []
        n_small = 0
        ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        with ctx:
            pin = None
            for i, e in enumerate(hdr["iv"]):
                if e[3] != "c":
                    continue
                v = inv.view(i)
                src = small[e[6]:e[6] + e[2] - e[1]]
                if v.is_cuda:
                    if pin is None:
                        pin = torch.from_numpy(small).pin_memory()
                        keep.append(pin)
                    _COPY(v, pin[e[6]:e[6] + e[2] - e[1]], True)
                else:
                    v.numpy()[:] = src
                n_small += 1
            for i in self.zfix_ids:
                inv.view(i).zero_()
        if stream is not None:
            stream.synchronize()
        staged, direct = [], []
        for i, e in enumerate(hdr["iv"]):
            if e[3] != "B":
                continue
            if inv.dev(i) == "cuda" or self.stage_cpu:
                staged.append((i, D + e[4], e[2] - e[1]))
            else:
                direct.append((i, D + e[4], inv.view(i).numpy()))
        gb_g = sum(n for _, _, n in staged) / 1e9
        gb_c = sum(a.size for _, _, a in direct) / 1e9
        fd = os.open(self.path, os.O_RDONLY)
        try:
            with ThreadPoolExecutor(self.threads, thread_name_prefix="q38snap") as ex:
                batches = _batches(sorted(staged, key=lambda x: x[1]), self.chunk)
                if batches:
                    views = {i: inv.view(i) for i, _, _ in staged}
                    _Pipe(self.threads, self.chunk, len(batches)).restore(ex, fd, batches, views)
                sums = _cpu_io(ex, fd, direct, write=False)
        finally:
            os.close(fd)
        del keep
        self._sync()
        t_io = time.perf_counter() - t0
        # read-back check: fingerprints of the restored ranges against the dump's post values
        bad = []
        ids = [i for i, e in enumerate(hdr["iv"]) if e[3] == "B" and e[8] is not None]
        fps = fingerprints([inv.view(i) for i in ids])
        for i, f in zip(ids, fps):
            if f is not None and f != hdr["iv"][i][8]:
                bad.append(i)
        for i, s in sums.items():
            if s != hdr["iv"][i][9]:
                bad.append(i)
        cids = [i for i, e in enumerate(hdr["iv"]) if e[3] == "c"]
        if cids:
            got = _small_bytes([inv.view(i) for i in cids])
            for i, g in zip(cids, got):
                e = hdr["iv"][i]
                if not np.array_equal(g, small[e[6]:e[6] + e[2] - e[1]]):
                    bad.append(i)
        if bad:
            e = hdr["iv"][bad[0]]
            raise RuntimeError("read-back mismatch on %d ranges (first: storage %d bytes %d-%d class %s)"
                               % (len(bad), e[0], e[1], e[2], e[3]))
        apply_replay(self.model, hdr["attrs"])
        empty = getattr(torch._C, "_host_emptyCache", None)
        if empty is not None and torch.cuda.is_available():
            empty()
        try:
            os.utime(self.kdir)
        except OSError:
            pass
        dt = time.perf_counter() - t0
        self.stats.update(t_restore=dt, t_io=t_io, gpu_gb=gb_g, cpu_gb=gb_c, small=n_small,
                          attrs=len(hdr["attrs"]))
        return self.stats

    # -- miss
    def capture_pre(self):
        t0 = time.perf_counter()
        self.pre = self._capture(self.inv)
        self.attrs_pre = attr_state(self.model)
        self.stats["t_pre"] = time.perf_counter() - t0

    def dump(self):
        t0 = time.perf_counter()
        flush_slab()
        self._sync()
        inv = Inventory(self.model)
        if inv.manifest != self.inv.manifest or inv.storages != self.inv.storages or inv.ptrs != self.inv.ptrs:
            raise Skip("structure_changed")
        if [x[:3] for x in inv.iv] != [x[:3] for x in self.inv.iv]:
            raise Skip("intervals_changed")
        sb1, fp1 = self._capture(inv)
        sb0, fp0 = self.pre
        replay, bad = attr_delta(self.attrs_pre, attr_state(self.model), self.attr_ok)
        if bad:
            raise Skip("attr_changed:%s" % ".".join(map(str, bad[0])))
        ivs = []
        sm_off = 0
        big = []
        n_bigcpu_x = 0
        for i, (sref, a, b, isp) in enumerate(inv.iv):
            n = b - a
            e = [sref, a, b, "x", None, None, None, None, None, None]
            if n <= self.small_max:
                p0, p1 = sb0[i], sb1[i]
                if not np.array_equal(p0, p1):
                    if not self._restorable(inv, i):
                        raise Skip("foreign_device_changed")
                    e[3] = "c"
                    e[5] = sm_off
                    e[6] = _al(sm_off + n, SALIGN)
                    sm_off = _al(e[6] + n, SALIGN)
                elif not p1.any():
                    e[3] = "z"
                else:
                    e[3] = "u"
                    e[5] = sm_off
                    sm_off = _al(sm_off + n, SALIGN)
            else:
                e[7], e[8] = fp0.get(i), fp1.get(i)
                if (isp or e[8] is None or e[8] != e[7]) and self._restorable(inv, i):
                    if isp or e[8] is not None:
                        e[3] = "B"
                        big.append(i)
                    else:
                        n_bigcpu_x += 1
                elif isp:
                    raise Skip("foreign_device_param")
            ivs.append(e)
        small_len = _al(sm_off, ALIGN)
        off = small_len
        for gpu_first in (True, False):
            for i in big:
                if (inv.dev(i) == "cuda") == gpu_first:
                    ivs[i][4] = off
                    off = _al(off + inv.iv[i][2] - inv.iv[i][1], ALIGN)
        data_len = off
        local = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
        os.makedirs(self.kdir, exist_ok=True)
        removed = evict(self.root, "k-" + self.key, self.keep, self.maxgb)
        free = shutil.disk_usage(self.root).free
        need = data_len * local
        if free - need < self.reserve * 1e9:
            raise Skip("no_space free %.0f GB need %.0f GB reserve %d GB" % (free / 1e9, need / 1e9, self.reserve))
        smallbuf = np.zeros(small_len, dtype=np.uint8)
        for i, e in enumerate(ivs):
            if e[3] in ("c", "u"):
                smallbuf[e[5]:e[5] + e[2] - e[1]] = sb0[i]
            if e[3] == "c":
                smallbuf[e[6]:e[6] + e[2] - e[1]] = sb1[i]
        staged, direct = [], []
        for i in big:
            e = ivs[i]
            if inv.dev(i) == "cuda" or self.stage_cpu:
                staged.append((i, e[4], e[2] - e[1]))
            else:
                direct.append((i, e[4], inv.view(i).numpy()))
        hdr = {
            "format": FORMAT, "key": self.key, "ranks": self.ctx["ranks"], "host": socket.gethostname(),
            "created": time.time(), "storages": inv.storages, "manifest": inv.manifest, "iv": ivs,
            "attrs": replay, "attr_digest": attr_digest(self.attrs_pre), "small_len": small_len,
            "data_len": data_len,
        }
        # the dump's post values must not move while the file is written: sums of direct CPU ranges are taken as they
        # are written and go into the header afterwards, so the header is written last
        tmp = "%s.tmp%d" % (self.path, os.getpid())
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        ok = False
        try:
            with ThreadPoolExecutor(self.threads, thread_name_prefix="q38snap") as ex:
                batches = _batches(sorted(staged, key=lambda x: x[1]), self.chunk)
                # offsets are relative to the data start D, fixed here with the widest possible sums in the header
                for i, _, _ in direct:
                    ivs[i][9] = _M64
                hb = json.dumps(hdr, separators=(",", ":")).encode()
                D = _al(16 + len(hb) + 64, ALIGN)
                if batches:
                    views = {i: inv.view(i) for i, _, _ in staged}
                    shifted = [(o + D, n, p) for o, n, p in batches]
                    _Pipe(self.threads, self.chunk, len(batches)).dump(ex, fd, shifted, views)
                sums = _cpu_io(ex, fd, [(i, o + D, a) for i, o, a in direct], write=True)
            for i, s in sums.items():
                ivs[i][9] = s
            hb2 = json.dumps(hdr, separators=(",", ":")).encode()
            if _al(16 + len(hb2), ALIGN) > D:
                raise Skip("header_grew")
            hb2 = hb2 + b" " * (D - 16 - len(hb2))  # pad with JSON whitespace so data starts at D
            _pwrite_full(fd, np.frombuffer(MAGIC + struct.pack("<Q", len(hb2)) + hb2, dtype=np.uint8), 0)
            if small_len:
                _pwrite_full(fd, smallbuf, D)
            os.ftruncate(fd, D + data_len)
            ok = True
        finally:
            os.close(fd)
            if not ok:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        os.rename(tmp, self.path)
        kj = os.path.join(self.kdir, "key.json")
        if not os.path.exists(kj):
            ktmp = "%s.tmp%d" % (kj, os.getpid())
            with open(ktmp, "w") as f:
                json.dump(self.fields, f, sort_keys=True, default=repr, indent=1)
            os.rename(ktmp, kj)
        self.stats.update(t_dump=time.perf_counter() - t0, file_gb=(D + data_len) / 1e9,
                          gpu_gb=sum(n for _, _, n in staged) / 1e9, cpu_gb=sum(a.size for _, _, a in direct) / 1e9,
                          n_c=sum(e[3] == "c" for e in ivs), n_B=len(big), n_bigcpu_x=n_bigcpu_x,
                          attrs=len(replay), evicted=len(removed))
        return self.stats


# ---------------------------------------------------------------- agreement and entry point


def agree(flag):
    """MIN over the world (CPU group if sglang's world group exists); every rank that reaches iterate() calls it"""
    try:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            return flag
    except Exception:  # noqa: BLE001
        return flag
    grp = None
    try:
        from sglang.srt.distributed.parallel_state import get_world_group

        grp = get_world_group().cpu_group
    except Exception:  # noqa: BLE001
        grp = None
    t = torch.tensor([1 if flag else 0], dtype=torch.int32,
                     device="cpu" if grp is not None else torch.device("cuda", torch.cuda.current_device()))
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=grp)
    return bool(int(t.item()))


def _fmt(st):
    return " ".join("%s=%s" % (k, ("%.2f" % v) if isinstance(v, float) else v) for k, v in sorted(st.items()))


def iterate(model, files, make_inner, ctx=None):
    """generator: on a hit, restore and yield nothing; otherwise yield from make_inner() and dump at its end"""
    t0 = time.perf_counter()
    snap, plan, reason = None, "miss", ""
    try:
        snap = Snap(model, files, ctx)
        plan, reason = snap.prepare()
    except Exception as e:  # noqa: BLE001
        plan, reason = "miss", "prepare_error:%s" % _short(e)
        logger.warning("Q38_SNAP prepare failed", exc_info=True)
    rk = snap.rank if snap is not None else _rank_world()[0]
    key = snap.key if snap is not None else None
    if plan == "off":
        logger.info("Q38_SNAP rank=%d OFF reason=%s", rk, reason)
        yield from make_inner()
        return
    hit = agree(plan == "hit")
    if plan == "hit" and not hit:
        plan, reason = "miss", "peer_miss"
    if hit:
        try:
            st = snap.restore()
            gb = st["gpu_gb"] + st["cpu_gb"]
            logger.info("Q38_SNAP rank=%d key=%s HIT", rk, key)
            logger.info("Q38_SNAP_RESTORE rank=%d gb=%.2f s=%.2f gbps=%.1f %s", rk, gb, st["t_restore"],
                        gb / max(st["t_io"], 1e-6), _fmt(st))
            logger.info("Q38_SNAP_ENGAGED mode=hit rank=%d", rk)
            logger.info("Q38_SNAP_T rank=%d total_s=%.2f", rk, time.perf_counter() - t0)
            return
        except Exception as e:  # noqa: BLE001
            # a re-dump over a partly restored state would mark restored ranges unchanged: quarantine the file instead
            plan, reason = "miss", "restore_error:%s" % _short(e)
            logger.error("Q38_SNAP_ERROR rank=%d restore failed, running the normal load over it: %s", rk, _short(e),
                         exc_info=True)
            try:
                os.rename(snap.path, snap.path + ".bad")
            except OSError:
                pass
    dump = (snap is not None and snap.mode in ("rw", "wo") and key is not None
            and not reason.startswith(("prepare_error", "peer_miss", "strict_pre", "restore_error")))
    if dump:
        try:
            snap.capture_pre()
        except Exception as e:  # noqa: BLE001
            dump = False
            reason += ";pre_error:%s" % _short(e)
    logger.info("Q38_SNAP rank=%d key=%s MISS reason=%s dump=%d", rk, key, reason, int(dump))
    yield from make_inner()
    mode = "miss"
    if dump:
        try:
            st = snap.dump()
            logger.info("Q38_SNAP_DUMP rank=%d gb=%.2f s=%.2f %s", rk, st["file_gb"], st["t_dump"], _fmt(st))
            mode = "dump"
        except Skip as e:
            logger.warning("Q38_SNAP_DUMP rank=%d skipped: %s", rk, e)
        except Exception as e:  # noqa: BLE001
            logger.error("Q38_SNAP_DUMP rank=%d failed: %s", rk, _short(e), exc_info=True)
    logger.info("Q38_SNAP_ENGAGED mode=%s rank=%d", mode, rk)


# ---------------------------------------------------------------- ovlpre self-test


def q38_preflight():
    """ovlpre hook (GPU 0, no model): dump then restore a small model with GPU / CPU params, a buffer, an attribute
    tensor, a shared storage, a non-contiguous view and a replayed attribute; restored state bitwise equal."""
    if not torch.cuda.is_available():
        return
    import tempfile

    made = [0]

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            made[0] += 1
            z = dict(device="cuda")
            self.w = torch.nn.Parameter(torch.empty(3 << 20, dtype=torch.uint8, **z), requires_grad=False)
            self.s = torch.nn.Parameter(torch.ones(64, dtype=torch.float32, **z), requires_grad=False)
            self.h = torch.nn.Parameter(torch.zeros(2 << 20, dtype=torch.int32), requires_grad=False)
            self.register_buffer("bf", torch.zeros(8, 4096, dtype=torch.bfloat16, **z))
            base = torch.zeros(5 << 20, dtype=torch.float16, **z)
            self.a = torch.nn.Parameter(base[: 2 << 20], requires_grad=False)
            self.b = torch.nn.Parameter(base[2 << 20:].view(3, 1 << 20)[:, ::2], requires_grad=False)
            self.ptrs = torch.full((16,), 1000 + made[0], dtype=torch.int64, device="cuda")  # per-boot, never loaded
            self.flag = False

    g = torch.Generator().manual_seed(3)

    def load(m):
        m.w.data.copy_(torch.randint(0, 255, (3 << 20,), generator=g, dtype=torch.uint8))
        m.s.data[5] = 2.5
        m.h.data.copy_(torch.randint(-9, 9, (2 << 20,), generator=g, dtype=torch.int32))
        m.bf[3].fill_(1.5)
        m.a.data.copy_(torch.randn(2 << 20, generator=g).half())
        m.b.data.copy_(torch.randn(3, 1 << 19, generator=g).half())
        m.flag = True

    def state(m):
        return [t.detach().cpu().clone() for t in list(m.parameters()) + list(m.buffers())] + [m.flag]

    tmp = tempfile.mkdtemp(prefix="q38snap-pf-")
    old = dict(os.environ)
    os.environ.update({"SGLANG_Q38_LOAD_SNAP_DIR": os.path.join(tmp, ROOT_NAME), "SGLANG_Q38_LOAD_SNAP_MODE": "rw",
                       "SGLANG_Q38_LOAD_SNAP_SMALL": str(64 << 10), "SGLANG_Q38_LOAD_SNAP_CHUNK_BYTES": str(1 << 20),
                       "SGLANG_Q38_LOAD_SNAP_RESERVE_GB": "0", "SGLANG_Q38_LOAD_SNAP_THREADS": "3"})
    try:
        f = os.path.join(tmp, "model-1.safetensors")
        open(f, "wb").close()
        ctx = {"rank": 0, "world": 1, "ranks": {"world": 0}, "args": None}
        g.manual_seed(3)
        ref = M()
        list(iterate(ref, [f], lambda: iter([("x", None)] if load(ref) is None else []), ctx))
        want = state(ref)
        got = M()
        n = list(iterate(got, [f], lambda: (_ for _ in ()).throw(AssertionError("hit expected")), ctx))
        assert n == [], n
        have = state(got)
        assert have[-1] is True
        for x, y in zip(want[:-1], have[:-1]):
            assert torch.equal(x.view(torch.uint8) if x.dtype != torch.bool else x,
                               y.view(torch.uint8) if y.dtype != torch.bool else y)
        assert int(got.ptrs[0]) == 1002, int(got.ptrs[0])
        logger.info("Q38_SNAP preflight ok: dump + restore bitwise equal (%d tensors)", len(want) - 1)
    finally:
        os.environ.clear()
        os.environ.update(old)
        shutil.rmtree(tmp, ignore_errors=True)
