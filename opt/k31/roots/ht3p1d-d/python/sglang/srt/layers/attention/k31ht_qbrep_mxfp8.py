# K31HT_QBREP_MXFP8 (default off): MXFP8 W8A8 for the replicated decode q_b (--dcp-replicate-q-proj with a BF16 q_b_proj).
# At load, the full-head q_b weight that the replicate path gathers is cast once to MXFP8 (E4M3 values, one UE8M0 scale per 32
# along K) by the K3.1 basis-B load-time cast (mxfp8_quantize_modelopt, ModelOpt MXFP8QTensor numerics), and the decode q_b runs
# through the same Fp8LinearMethod MXFP8 path as the basis-B linears: FlashInfer MXFP8 activation quantize + FlashInfer mm_mxfp8,
# BF16 out. The module this file builds is installed as the attention layer's q_b_proj_qrep, so the existing replicated forward
# (q_b_proj_replicated_forward: quant_method.apply, then the head view) takes it unchanged, on the same stream and at the same
# place in the decode chain. The BF16 full-head copy is not kept.
# Word: K31HT_QBREP_MXFP8=1 (served form) | rig (rigs only) | 0 / unset (off); anything else raises at import. Gate: the word AND
# compute capability 10.7, one ENGAGED / DECLINED line with the device name and cc; the draft model's runner is never cast
# (model_runner). Path proof: 'K31HT_QBREP_MXFP8 prepared ...' once at load (model_runner) and the per-forward counter
# 'K31HT_QBREP_MXFP8 stats rank=<r> pid=<p> tick=<n>: mx_calls=<forwards>' (k31ht_word_stats; one 1-element add on the q_b stream
# after the anchor layer's GEMM).
# One model (v1.1; campaign rule 7, MUSTREAD P-1): the prefill serves q_b as K31PO_BBX token qb, i.e. the basis-B MXFP8 cast of the
# checkpoint q_b, and a decode with K31PO_BBX token qb:w holds exactly those values in BF16. Under '1' every replicated q_b_proj must
# carry the qb:w tag AND its gathered full-head values must lie on the MXFP8 grid (dequant(cast(W)) == W bitwise, which the replica's
# bytes then decode to), else load raises: the replica holds the prefill's weight values. 'rig' skips that requirement (no one-model
# claim; prints a RIG ONLY line) for rigs on the plain checkpoint.
# Precision: dense linear in MXFP8 (W8A8, dynamic per-32 activation scales); weights stay BF16 in the checkpoint.
# SGLANG_K31_QB_MAXCTA (v0.2, default off; wattn WATTNR172.17, 12-02; rig evidence wattn qcap1 / qcap2) and SGLANG_K31_QB_MAXCLUST
# (v0.1, default off; WATTNR172.16): under K31HT_QBREP_MXFP8, cap the persistent grid of the replica's FlashInfer SM107 CuTe DSL GEMM
# by row band, so the q_b leaves SMs to the DSA select / merge it overlaps. MAXCTA caps CTAs (= SMs; the cluster count becomes
# min(hardware, cap // cluster size), at least 1), so every tactic (startup autotune picks 1-, 2-, 4-, 8- or 16-CTA clusters) gets
# the same SM footprint; MAXCLUST caps clusters (v0.1). Set at most one (both set raises at import). Values: unset / 0 = off (the
# code before these words); 1 = the default map (_CTA_DEFAULT / _CAP_DEFAULT); or 'R1:C1,R2:C2,...,*:Cn' = rows <= R1 -> cap C1,
# ..., any other rows -> Cn (rows ascending; cap 0 = uncapped). Mechanism: a capped call swaps FlashInfer
# gemm_base._CUTE_DSL_MM_MXFP8_SM107_KERNEL_CACHE for a per-cap cache, and flashinfer.cute_dsl.utils.get_max_active_clusters returns
# the capped count only while that per-cap cache compiles a miss. Kernel source, tactic, tiles and launch arguments are FlashInfer's
# own, so the output bytes are the served bytes (only which persistent CTA takes which tile changes). FlashInfer's own cache (every
# other linear) is never written under a cap, and AutoTuner profiling (is_in_profile_measurement) reads and writes FlashInfer's own
# cache, so the tuned tactic is the served one. Path proof: one '<word> compiled' line per capped compile (tactic key, the
# max_active_clusters it got, CTAs, the cap) and one '<word> ENGAGED' line per (rows, cap).
import contextlib
import os

import torch

_WORD = "K31HT_QBREP_MXFP8"
_v = os.environ.get(_WORD, "").strip()
if _v not in ("", "0", "1", "rig"):
    raise ValueError(f"{_WORD} must be unset, 0, 1 or rig, got {_v!r}")
_ON = _v in ("1", "rig")
_RIG = _v == "rig"
_FIELDS = ("mx_calls",)
_SAID = set()
_CLS = [None]

_CAPW = "SGLANG_K31_QB_MAXCLUST"  # v0.1: caps in clusters
_CTAW = "SGLANG_K31_QB_MAXCTA"  # v0.2: caps in CTAs (SMs)
_CAP_DEFAULT = "224:0,288:32,408:80,*:64"  # wattn qcap2 band map in clusters (rig, E16 DCP4 group, rows = requests x 8, (2,1) tactic)
_CTA_DEFAULT = "224:0,288:64,408:160,*:128"  # the same map in CTAs (qcap2's tactic had 2-CTA clusters)

# QBPRE v0.1 (wattn WATTNR313.4, 12-05 PST, Claude Code; internal only, rule 25; default off). Modified by NVIDIA.
# SGLANG_K31_QB_PRE=1: at the rows where the QPIN1 table (SGLANG_K31_QKVG_PIN=1, SGLANG_K31_QKVG_PIN_TABLE) pins a tactic for the
# replica's (N, K) (the QBPIN v2 row: 289-408 rows on ((256,192),(4,1),swap,256)), the replica's GEMM runs on k31_pre's Mxfp8PreGemm
# (sglang.kernels.ops.gemm.k31_pre.cutedsl.gemm.sm107.prewait): the vendored FlashInfer sm_107 CuTe DSL persistent block-scaled kernel
# on the same tactic, launched with PDL, its TMA warp issuing the weight operand and scales of the first 4 k-blocks before
# griddepcontrol.wait; under SGLANG_K31_QB_MAXCTA / _MAXCLUST with the served call's grid cap (qb_cap, _capped_mac). The activation
# quantize is the served one (fp8_utils.flashinfer_mxfp8_quantize, 128x4 swizzled scales). Every output tile sums K in the same k-block
# order, so the output is the served bytes (unit gate wattn qbpre1). Why: the served CuTe launch has no PDL, so the q_b starts only after
# its quantize ends; with PDL its CTAs launch and its weight bytes stream during the quantize's tail (wattn fpin4 Q4, rig, uncapped:
# -1.10 / -1.39 us a layer at 320 / 352 rows). Sync (wattn DESIGN_INPROJ_SP_1205.md s13): the activation is read only after
# griddepcontrol.wait; before it only load-time weights are read; the kernel releases its dependents after its last TMA issue, before
# its epilogue stores, so a PDL-launched consumer of q_b must read it after its own griddepcontrol.wait (as for k31_pre's KDA use).
# Word off, a row count with no pin row or above _PRE_MAX_ROWS, a bias, a non-CuTe-DSL backend, torch.compile, a call at or above
# mxfp8_prefill_autotune_min_tokens, a build failure, or a row count not built before CUDA-graph capture: the code before QBPRE.
# The GEMMs of every pinned row count are built at replica build (pre_warm), so capture only launches. Path proof: one
# 'SGLANG_K31_QB_PRE prepared' line a process and (N, K), one 'SGLANG_K31_QB_PRE PATH pre' line per row count; QB_PRE_STATS counts eager
# and capture calls (replays do not count).
_PREW = "SGLANG_K31_QB_PRE"
_vpre = os.environ.get(_PREW, "").strip()
if _vpre not in ("", "0", "1"):
    raise ValueError(f"{_PREW} must be unset, 0 or 1, got {_vpre!r}")
_PRE_ON = _vpre == "1"
_PRE_PREWAIT = 4  # weight k-blocks before griddepcontrol.wait (wattn fpin4 Q4; K 1536 has 12)
_PRE_MAX_ROWS = 512
_PRE_GEMMS = {}  # (device index, N, K, rows, tactic, grid clusters) -> Mxfp8PreGemm, or None (build failed: served path)
QB_PRE_STATS = {"pre_calls": 0, "served_calls": 0, "not_warm": 0, "build_failed": 0}


# wcore QBW4 v0.1 (WCORER332.2, 12-07 PST, Claude Code; K3.1 campaign, internal only). Word SGLANG_K31_QB_W4 (0 / unset = off, the code
# before QBW4; 1 = on; anything else raises at import; 1 needs K31HT_QBREP_MXFP8 on, else raises). At rows in SGLANG_K31_QB_W4_ROWS (default
# 128-192, the rows rig qbw1 measured; 'LO-HI', 1 <= LO <= HI, at most 512 rows) the replica's q_b runs as one W4A8 GEMM: MXFP4 weights
# (k31_pre w4.mxfp4_cast of the replica's BF16 weight, cast at make_replica before the MXFP8 cast consumes it; K is zero-padded to the
# cast's K multiple and the padding sliced off, which leaves every 32-block of the real K unchanged) x the served MXFP8 activation quantize
# (fp8_utils.flashinfer_mxfp8_quantize, 128x4 swizzled, alignment 32) on the OPW4 / FOLDW4 kernel (prewait_w4.W4PreGemm, act mxfp8,
# push 0, swap tactic ((256, 64), (2, 1), True, 256), prewait 2 k-blocks). It runs before QBPRE and the capped / served MXFP8 call; the
# MXFP8 replica stays for rows outside the window and for declines (counted in QBW4_STATS). Every window row's GEMM is built at
# make_replica (outside any capture); a call never builds one. Sync: the same call site and PDL launch as QBPRE (the activation is read
# after griddepcontrol.wait; before it only load-time weights). Path proof: one 'SGLANG_K31_QB_W4 PREP' line at the first replica, one
# 'SGLANG_K31_QB_W4 ENGAGE' line per row count; a failed prepare prints one 'SGLANG_K31_QB_W4 DECLINED' line and keeps the MXFP8 replica.
_QBW4W = "SGLANG_K31_QB_W4"
_vqb4 = os.environ.get(_QBW4W, "").strip()
if _vqb4 not in ("", "0", "1"):
    raise ValueError(f"{_QBW4W} must be unset, 0 or 1, got {_vqb4!r}")
_QBW4_ON = _vqb4 == "1"
if _QBW4_ON and not _ON:
    raise ValueError(f"{_QBW4W}=1 needs {_WORD}=1 (or rig): QBW4 runs on the MXFP8 replica's call site")


def _qbw4_rows():
    v = os.environ.get(_QBW4W + "_ROWS", "128-192").strip()
    parts = v.split("-")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"{_QBW4W}_ROWS={v!r}: use LO-HI")
    lo, hi = int(parts[0]), int(parts[1])
    if not 1 <= lo <= hi or hi - lo >= 512:
        raise ValueError(f"{_QBW4W}_ROWS={v!r}: need 1 <= LO <= HI, at most 512 rows")
    return lo, hi


_QBW4_ROWS = _qbw4_rows()
_QBW4_TACTIC = ((256, 64), (2, 1), True, 256)
_QBW4_PREWAIT = 2
_QBW4_GEMMS = {}  # (n, k, rows) -> prewait_w4.W4PreGemm, built at make_replica for every row in the window
_QBW4_ENGAGED = set()
QBW4_STATS = {"prep": 0, "prep_failed": 0, "runs": 0, "decline_noprep": 0, "decline_rows": 0, "decline_in": 0, "decline_unbuilt": 0,
              "decline_q": 0}


def _qbw4_cast(w: torch.Tensor):
    """BF16 [n, k] -> (packed MXFP4 uint8 [n, k / 2], 128x4-swizzled UE8M0 scales, flat) with k31_pre w4.mxfp4_cast numerics."""
    from sglang.kernels.ops.gemm.k31_pre import w4 as _w4

    n, k = w.shape
    step = 32 * _w4.GROUPS
    kp = -(-k // step) * step
    if kp == k:
        src = w.contiguous()
    else:
        src = torch.zeros((n, kp), dtype=w.dtype, device=w.device)
        src[:, :k] = w
    q, sl = _w4.mxfp4_cast(src, swizzle=False)
    del src
    return q[:, : k // 2].contiguous(), _w4.swizzle_scales(sl[:, : k // 32].contiguous())


def _qbw4_prepare(w: torch.Tensor, key):
    """{q, s, n, k} of the replica's BF16 weight (+ every window row's GEMM in _QBW4_GEMMS), or None (one DECLINED line; MXFP8 serves)."""
    try:
        import importlib

        from sglang.srt.layers.communication.k3_vllm_boundary import _ROOT

        pw4 = importlib.import_module(_ROOT + ".gemm.sm107.prewait_w4")
        if w.dim() != 2 or w.dtype != torch.bfloat16:
            raise RuntimeError(f"weight {tuple(w.shape)} {w.dtype}")
        n, k = w.shape
        if k % pw4.W4_TILE_K or n % 128 or (k // 32) % 4 or _QBW4_PREWAIT > k // pw4.W4_TILE_K:
            raise RuntimeError(f"weight {n} x {k}: needs K % {pw4.W4_TILE_K}, N % 128, (K / 32) % 4")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare inside a graph capture")
        q, s = _qbw4_cast(w.detach())
        for m in range(_QBW4_ROWS[0], _QBW4_ROWS[1] + 1):
            if (n, k, m) not in _QBW4_GEMMS:
                _QBW4_GEMMS[(n, k, m)] = pw4.W4PreGemm(n, k, m, _QBW4_TACTIC, act="mxfp8", prewait=_QBW4_PREWAIT, push=0,
                                                       device=w.device)
    except Exception as e:  # noqa: BLE001  (a failed prepare keeps the MXFP8 replica for this layer; loud once a message)
        QBW4_STATS["prep_failed"] += 1
        _once(f"{_QBW4W} DECLINED: replica {key}: {type(e).__name__}: {str(e)[:300]}; the MXFP8 q_b serves")
        return None
    QBW4_STATS["prep"] += 1
    if QBW4_STATS["prep"] == 1:
        _once(
            f"{_QBW4W} PREP: replica {key} N {n} K {k} window {_QBW4_ROWS[0]}-{_QBW4_ROWS[1]} tactic {_QBW4_TACTIC} prewait "
            f"{_QBW4_PREWAIT} mxfp4_bytes {q.numel() + s.numel()} gemms {len(_QBW4_GEMMS)}"
        )
    return {"q": q, "s": s, "n": n, "k": k}


def _qbw4_run(layer, x, rows: int, bias):
    """The replica's W4A8 output, or None (the caller runs QBPRE / the served MXFP8 path)."""
    st = getattr(layer, "_k31_qbw4", None)
    if st is None:
        QBW4_STATS["decline_noprep"] += 1
        return None
    if not _QBW4_ROWS[0] <= rows <= _QBW4_ROWS[1]:
        QBW4_STATS["decline_rows"] += 1
        return None
    k, n = st["k"], st["n"]
    if (bias is not None or not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.shape[-1] != k or not x.is_contiguous()
            or torch.compiler.is_compiling()):
        QBW4_STATS["decline_in"] += 1
        return None
    g = _QBW4_GEMMS.get((n, k, rows))
    if g is None:
        QBW4_STATS["decline_unbuilt"] += 1
        return None
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    xq, xs = flashinfer_mxfp8_quantize(x.view(rows, k), is_sf_swizzled_layout=True, alignment=32)
    if xq.dtype == torch.uint8:
        xq = xq.view(torch.float8_e4m3fn)
    if not (xq.dtype == torch.float8_e4m3fn and tuple(xq.shape) == (rows, k) and xq.is_contiguous()):
        QBW4_STATS["decline_q"] += 1
        return None
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    g(xq, xs, st["q"], st["s"], out)
    QBW4_STATS["runs"] += 1
    if rows not in _QBW4_ENGAGED:
        _QBW4_ENGAGED.add(rows)
        _once(f"{_QBW4W} ENGAGE: rows {rows} N {n} K {k} window {_QBW4_ROWS[0]}-{_QBW4_ROWS[1]} prewait {_QBW4_PREWAIT}")
    out = out.view(*x.shape[:-1], n)
    nout = layer.output_size_per_partition
    return out if n == nout else out[..., :nout]


def _parse_capmap(v: str, w: str, dflt: str):
    v = v.strip()
    if v in ("", "0"):
        return []
    if v == "1":
        v = dflt
    out, last = [], 0
    for part in v.split(","):
        r, sep, c = part.strip().partition(":")
        r = r.strip()
        if not sep or not c.strip().isdigit():
            raise ValueError(f"{w}: bad entry {part!r} in {v!r} (want 'rows:cap', last '*:cap')")
        if out and out[-1][0] is None:
            raise ValueError(f"{w}: entries after '*' in {v!r}")
        if r == "*":
            out.append((None, int(c)))
            continue
        if not r.isdigit() or int(r) <= last:
            raise ValueError(f"{w}: rows must be ascending positive integers, got {r!r} in {v!r}")
        last = int(r)
        out.append((last, int(c)))
    if not out or out[-1][0] is not None:
        raise ValueError(f"{w}: {v!r} must end with '*:cap'")
    return out


_vclu = os.environ.get(_CAPW, "").strip()
_vcta = os.environ.get(_CTAW, "").strip()
if _vclu not in ("", "0") and _vcta not in ("", "0"):
    raise ValueError(f"{_CTAW} ({_vcta!r}) and {_CAPW} ({_vclu!r}) are both set; set one (CTA caps or cluster caps)")
if _vcta not in ("", "0"):
    _UNIT, _CAPWN, _CAPMAP = "cta", _CTAW, _parse_capmap(_vcta, _CTAW, _CTA_DEFAULT)
else:
    _UNIT, _CAPWN, _CAPMAP = "cluster", _CAPW, _parse_capmap(_vclu, _CAPW, _CAP_DEFAULT)
_ARMED = [None]  # (unit, cap) the next get_max_active_clusters call applies (set by a per-cap cache miss, cleared by its store)
_CAPCACHES = {}
_GMAC = [None]
_PROF = [None]
CAP_STATS = {"capped_calls": 0, "compiles": 0}


def qb_cap(rows: int) -> int:
    """The cap (in _UNIT: CTAs or clusters) for a q_b call of this many rows (0 = uncapped, also when the words are off)."""
    for r, c in _CAPMAP:
        if r is None or rows <= r:
            return c
    return 0


def _capped_mac(m: int, cluster_size: int, unit: str, cap: int) -> int:
    """max_active_clusters under a cap: CTAs -> min(hardware, cap // cluster size), at least 1; clusters -> min(hardware, cap)."""
    if unit == "cta":
        return max(1, min(m, cap // max(1, int(cluster_size))))
    return min(m, cap)


def _profiling() -> bool:
    if _PROF[0] is None:
        try:
            from flashinfer.autotuner import is_in_profile_measurement as f
        except ImportError:
            from flashinfer.autotuner.autotuner import is_in_profile_measurement as f
        _PROF[0] = f
    return bool(_PROF[0]())


def _key_cs(k):
    """Cluster size of a FlashInfer SM107 cache key (device, (tiler, cluster_shape_mn, swap_ab, inst_m, dtype)); None if unknown."""
    try:
        ck = k[1] if isinstance(k, tuple) and len(k) == 2 and isinstance(k[1], tuple) else k
        return int(ck[1][0]) * int(ck[1][1])
    except Exception:  # noqa: BLE001
        return None


class _CapCache:
    """Stand-in for gemm_base._CUTE_DSL_MM_MXFP8_SM107_KERNEL_CACHE during a capped q_b call: compiled kernels of this (unit, cap) live
    in their own dict; AutoTuner profiling uses FlashInfer's own dict (base)."""

    def __init__(self, unit: str, cap: int, base: dict):
        self.unit, self.cap, self.base, self.own = unit, cap, base, {}

    def _d(self):
        return self.base if _profiling() else self.own

    def __contains__(self, k):
        d = self._d()
        hit = k in d
        if not hit and d is self.own:
            _ARMED[0] = (self.unit, self.cap)
        return hit

    def __getitem__(self, k):
        return self._d()[k]

    def __setitem__(self, k, v):
        d = self._d()
        if d is self.own:
            CAP_STATS["compiles"] += 1
            mac = v[1] if isinstance(v, tuple) and len(v) > 1 else None
            cs = _key_cs(k)
            ctas = mac * cs if isinstance(mac, int) and cs else None
            _once(f"{_CAPWN} compiled: key {k!r} max_active_clusters {mac} ({ctas} CTAs) (cap {self.cap} {self.unit}s)")
        _ARMED[0] = None
        d[k] = v

    def get(self, k, default=None):
        return self[k] if k in self else default


def _install_gmac() -> None:
    if _GMAC[0] is not None:
        return
    import flashinfer.cute_dsl.utils as fu

    orig = fu.get_max_active_clusters

    def get_max_active_clusters(cluster_size):
        m = orig(cluster_size)
        a = _ARMED[0]
        return _capped_mac(m, cluster_size, a[0], a[1]) if a else m

    get_max_active_clusters.__wrapped__ = orig
    fu.get_max_active_clusters = get_max_active_clusters
    _GMAC[0] = orig


@contextlib.contextmanager
def _cap_scope(cap: int, rows: int):
    import flashinfer.gemm.gemm_base as gb

    _install_gmac()
    name = "_CUTE_DSL_MM_MXFP8_SM107_KERNEL_CACHE"
    base = getattr(gb, name, None)
    if not isinstance(base, dict):
        raise RuntimeError(f"{_CAPWN}: flashinfer.gemm.gemm_base.{name} is {type(base).__name__}, not the SM107 kernel cache dict")
    ck = (_UNIT, cap)
    cc = _CAPCACHES.get(ck)
    if cc is None or cc.base is not base:
        cc = _CAPCACHES[ck] = _CapCache(_UNIT, cap, base)
    _once(f"{_CAPWN} ENGAGED: rows {rows} -> cap {cap} {_UNIT}s (map {_CAPMAP})")
    CAP_STATS["capped_calls"] += 1
    setattr(gb, name, cc)
    try:
        yield
    finally:
        setattr(gb, name, base)
        _ARMED[0] = None


def _once(msg: str) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        from sglang.srt.layers.attention import k31ht_word_stats as _ws

        head, sep, tail = msg.partition(":")
        print(f"{head} {_ws.rank_pid()}{sep}{tail}", flush=True)


def enabled() -> bool:
    return _ON


def gate(device) -> bool:
    """The word AND compute capability 10.7 on this device; logs one ENGAGED / DECLINED line."""
    if not _ON:
        return False
    cc = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    if tuple(cc) != (10, 7):
        _once(f"{_WORD} DECLINED: device {name} cc {cc[0]}.{cc[1]} (needs 10.7); the replicated q_b stays BF16")
        return False
    _once(f"{_WORD} ENGAGED: device {name} cc 10.7: the replicated q_b runs as an MXFP8 W8A8 GEMM")
    return True


def _method_cls():
    if _CLS[0] is None:
        from sglang.srt.layers.attention import k31ht_word_stats as _ws
        from sglang.srt.models.kimi_k3_basisb import _BasisBMxfp8LinearMethod

        class _QbRepMxfp8Method(_BasisBMxfp8LinearMethod):
            """The basis-B MXFP8 linear method plus the word's per-forward counter (anchor layer only)."""

            def apply(self, layer, x, bias=None):
                rows = x.numel() // x.shape[-1]
                if _QBW4_ON:  # wcore QBW4 v0.1 (word off: the code before QBW4)
                    out = _qbw4_run(layer, x, rows, bias)
                    if out is not None:
                        _ws.bump(_WORD, layer.k31_stats_key, 0, _FIELDS)
                        return out
                if _PRE_ON:  # QBPRE v0.1 (word off: the code before QBPRE)
                    out = _pre_apply(self, layer, x, rows, bias)
                    if out is not None:
                        _ws.bump(_WORD, layer.k31_stats_key, 0, _FIELDS)
                        return out
                cap = qb_cap(rows) if _CAPMAP else 0  # SGLANG_K31_QB_MAXCTA / _MAXCLUST (off: 0, the code before the words)
                if cap:
                    with _cap_scope(cap, rows):
                        out = super().apply(layer, x, bias=bias)
                else:
                    out = super().apply(layer, x, bias=bias)
                _ws.bump(_WORD, layer.k31_stats_key, 0, _FIELDS)
                return out

        _CLS[0] = _QbRepMxfp8Method
    return _CLS[0]


def make_replica(weight: torch.Tensor, prefix: str, key) -> torch.nn.Module:
    """weight: the full-head BF16 q_b weight [N, K] on this device (consumed: its storage is replaced by the MXFP8 copy).
    Returns the module the replicated forward takes (quant_method.apply(module, x) -> [rows, N] BF16)."""
    from sglang.srt.models.kimi_k3_basisb import _BasisBMxfp8Config

    if weight.dim() != 2 or weight.dtype != torch.bfloat16:
        raise ValueError(f"{_WORD}: expected a 2-D BF16 weight, got {tuple(weight.shape)} {weight.dtype}")
    n, k = weight.shape
    if k % 32 or n < 128:
        raise ValueError(f"{_WORD}: weight {n} x {k} needs K % 32 == 0 and N >= 128")
    m = torch.nn.Module()
    m.weight = torch.nn.Parameter(weight.contiguous(), requires_grad=False)
    m.orig_dtype = weight.dtype
    m.input_size_per_partition = k
    m.output_size_per_partition = n
    m.deepgemm_mxfp8_input = False
    m.keep_plain_weight_layout = False
    m.prefix = prefix
    m.k31_stats_key = key
    m.quant_method = _method_cls()(_BasisBMxfp8Config())
    # wcore QBW4 v0.1: the MXFP4 copy is cast from the BF16 weight before the MXFP8 cast below consumes it
    m._k31_qbw4 = _qbw4_prepare(m.weight.data, key) if _QBW4_ON else None
    m.quant_method.process_weights_after_loading(m)
    if m.weight.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"{_WORD}: the post-load step left the weight as {m.weight.dtype}")
    if _PRE_ON:
        pre_warm(m)  # QBPRE v0.1: build the PDL GEMMs of the pinned row counts before CUDA-graph capture
    return m


def _pre_spec(n: int, k: int, rows: int):
    """QBPRE: (tactic, grid clusters) for an R-row call of weight [n, k], or None (QPIN1 off or no pin row at these rows). The grid is
    the hardware cluster count, or the served call's capped count under SGLANG_K31_QB_MAXCTA / _MAXCLUST (same rule as _capped_mac)."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.quantization import fp8_utils as fu

    if not envs.SGLANG_K31_QKVG_PIN.get() or not 0 < rows <= _PRE_MAX_ROWS:
        return None
    t = fu.k31_qkvg_pin_tactic(n, k, rows, "cute-dsl")
    if t is None:
        return None
    tac = ((int(t[0][0]), int(t[0][1])), (int(t[1][0]), int(t[1][1])), bool(t[2]), int(t[3]))
    from sglang.kernels.ops.gemm.k31_pre.cutedsl.gemm.sm107.prewait import _max_active_clusters

    cs = tac[1][0] * tac[1][1]
    hw = _max_active_clusters(cs)
    cap = qb_cap(rows) if _CAPMAP else 0
    return tac, (_capped_mac(hw, cs, _UNIT, cap) if cap else hw)


def _pre_build(key, device):
    """Build (or fetch) the Mxfp8PreGemm of key = (device index, n, k, rows, tactic, grid clusters); None when the build fails."""
    if key in _PRE_GEMMS:
        return _PRE_GEMMS[key]
    _, n, k, rows, tac, grid = key
    try:
        from sglang.kernels.ops.gemm.k31_pre.cutedsl.gemm.sm107.prewait import Mxfp8PreGemm

        g = Mxfp8PreGemm(n, k, rows, tac, use_pdl=True, prewait=_PRE_PREWAIT, device=device, max_clusters=grid)
    except Exception as e:  # noqa: BLE001  (a build failure keeps the served path for this key; loud once)
        QB_PRE_STATS["build_failed"] += 1
        _once(f"{_PREW} DECLINED: build failed for rows {rows} tactic {tac} grid {grid}: {type(e).__name__}: {str(e)[:300]}")
        g = None
    _PRE_GEMMS[key] = g
    return g


def pre_warm(m: torch.nn.Module) -> int:
    """QBPRE: build the GEMM of every row count the QPIN1 table pins for this replica's (N, K) (eager, before capture). Returns
    the number of row counts built."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.quantization import fp8_utils as fu

    if not _PRE_ON or not envs.SGLANG_K31_QKVG_PIN.get():
        _once(f"{_PREW} prepared: nothing (SGLANG_K31_QKVG_PIN off: no pinned rows, every call stays on the served path)")
        return 0
    n, k = m.weight.shape
    dev = m.weight.device
    rows = sorted({r for lo, hi, _ in fu._k31_qkvg_table().get((n, k), ()) for r in range(lo, min(hi, _PRE_MAX_ROWS) + 1)})
    built, specs = 0, set()
    for r in rows:
        spec = _pre_spec(n, k, r)
        if spec is None:
            continue
        if _pre_build((dev.index, n, k, r) + spec, dev) is not None:
            built += 1
            specs.add(spec)
    _once(
        f"{_PREW} prepared: [{n}, {k}] {built} of {len(rows)} pinned row counts"
        f"{(' ' + str(rows[0]) + '-' + str(rows[-1])) if rows else ''} on (tactic, grid clusters) {sorted(specs)}, prewait {_PRE_PREWAIT}"
    )
    return built


def _pre_apply(method, layer, x, rows: int, bias):
    """QBPRE: the replica's output through Mxfp8PreGemm, or None (the caller runs the served path)."""
    if bias is not None or not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or torch.compiler.is_compiling():
        QB_PRE_STATS["served_calls"] += 1
        return None
    backend = getattr(method, "mxfp8_dense_backend", None)
    mt = getattr(method, "mxfp8_prefill_autotune_min_tokens", None)
    if backend is None or not backend.is_flashinfer_cutedsl() or (mt is not None and rows >= mt):
        QB_PRE_STATS["served_calls"] += 1
        return None
    w = layer.weight
    n, k = w.shape
    spec = _pre_spec(n, k, rows)
    if spec is None:
        QB_PRE_STATS["served_calls"] += 1
        return None
    key = (x.device.index, n, k, rows) + spec
    if key not in _PRE_GEMMS and torch.cuda.is_current_stream_capturing():
        QB_PRE_STATS["not_warm"] += 1
        QB_PRE_STATS["served_calls"] += 1
        _once(f"{_PREW} NOT_WARM: rows {rows} {spec} first seen under CUDA-graph capture: this graph keeps the served q_b there")
        return None
    g = _pre_build(key, x.device)
    if g is None:
        QB_PRE_STATS["served_calls"] += 1
        return None
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    xq, xs = flashinfer_mxfp8_quantize(x.view(-1, x.shape[-1]), is_sf_swizzled_layout=True, alignment=32)
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    g(xq, xs, w, layer.weight_scale_inv_swizzled, out)
    QB_PRE_STATS["pre_calls"] += 1
    _once(f"{_PREW} PATH pre: rows {rows} N {n} K {k} (tactic, grid clusters) {spec} prewait {_PRE_PREWAIT}")
    out = out.view(*x.shape[:-1], n)
    nout = layer.output_size_per_partition
    return out if out.shape[-1] == nout else out[..., :nout]


def mode() -> str:
    return "RIG" if _RIG else "one-model"


def off_grid_cells(w: torch.Tensor, rows_per_chunk: int = 4096) -> int:
    """Cells of a 2-D BF16 weight that the basis-B MXFP8 cast does not reproduce: dequant(cast(w)) != w, bitwise."""
    from sglang.srt.layers.quantization.fp8_utils import mxfp8_quantize_modelopt

    n, k = w.shape
    bad = 0
    for r0 in range(0, n, rows_per_chunk):
        blk = w[r0 : r0 + rows_per_chunk]
        q, s = mxfp8_quantize_modelopt(blk)
        d = q.float().view(-1, k // 32, 32) * torch.exp2(s.float() - 127.0).unsqueeze(-1)
        d = d.view(-1, k).to(torch.bfloat16)
        bad += int((d.view(torch.int16) != blk.contiguous().view(torch.int16)).sum().item())
    return bad


def check_one_model(qp: torch.nn.Module, full: torch.Tensor, name: str) -> int:
    """Rule 7 one model (see the header). Returns the off-grid cell count of the gathered full-head weight; under '1' raises unless
    qp carries K31PO_BBX qb:w and that count is 0."""
    if full.dim() != 2 or full.dtype != torch.bfloat16:
        raise ValueError(f"{_WORD}: {name}: expected a 2-D BF16 full-head q_b, got {tuple(full.shape)} {full.dtype}")
    tag = getattr(qp, "k31po_bbx_w", None)
    bad = off_grid_cells(full)
    if _RIG:
        _once(
            f"{_WORD} RIG ONLY: the replicated q_b is cast without the one-model check (qb:w tag {tag!r}, {name} "
            f"off-grid cells {bad}); not for served or booked kits"
        )
        return bad
    if tag != "qb:w":
        raise ValueError(
            f"{_WORD}=1 needs K31PO_BBX qb:w (or mla:w) on this decode: {name} q_b_proj has tag {tag!r}. Rule 7 one model: the "
            "prefill serves q_b as K31PO_BBX qb (MXFP8), so the decode replica must hold the same values. Set K31PO_BBX with qb:w "
            f"here and qb on the prefill, or use {_WORD}=rig in rigs"
        )
    if bad:
        raise ValueError(
            f"{_WORD}=1: {name}: {bad} cells of the gathered q_b are off the MXFP8 grid although tagged qb:w (the ':w' values "
            "did not load, or the cast differs): the replica would not hold the prefill's values"
        )
    return 0


def backend_name(m: torch.nn.Module) -> str:
    b = getattr(m.quant_method, "mxfp8_dense_backend", None)
    return getattr(b, "name", str(b))
