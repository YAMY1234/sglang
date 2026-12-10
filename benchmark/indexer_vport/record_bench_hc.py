"""bench_hc.py OUTDIR (k31-kroof1, lead kr18 item 1(b), REG HC77): his selective MXFP4 prefill indexer chain, from the
vLLM record overlay that the 12-09 capture ran (dh-43e3b7ef61, mounted read-only at /k31ov and imported; nothing of it is
copied), at that capture's ragged shapes: rank 13's 14 forwards (pfonly1 C9 bded9a31b5ab4965), one layer each. One VR200
at the 2,300 W cap, kc1 read method (idle 20 s; per read: warm 10 s, 20 synced timed loops with clock and reasons, then
30 s back to back under the NVML energy counter); kernel names and calls by torch.profiler over 3 loops.
Per layer, as his per-layer driver (indexer_step.layer_topk) runs it: his own layout (indexer_step._layout, fed chunk
stand-ins carrying the fields it reads), then per group mqa_logits_mx_inputs + thresholds + publish + cand_select +
recover per recovery group (one-publish layout) or selective_topk (regular layout). Not run: the key gather
(cp_gather_indexer_k_quant_cache, 0.04 ms per layer in the capture); keys are written once at the layout's key bases."""
import collections, hashlib, json, os, sys, time

import torch

OUTDIR = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
WANT_SHA = {"indexer.py": "99f1d10dacf74019", "indexer_step.py": "ba59a90ace76f364"}  # the capture's overlay
WARM_S, READ_S, TIMED, IDLE_S, NPROF = 10.0, 30.0, 20, 20.0, 3
TOPK, H, D = 2048, 32, 128
# rank 13's forwards, chunk new:computed (C9-KEYS-PER-NEW.txt bded9a31b5ab4965, lines "LIST rank 13 fwd 1..14")
C9 = ["768:97536;2688:103808;8171:21;4640:4448", "8192:98304;8192:8192", "8192:16384;8192:98304",
      "8192:24576;8064:98304;70:98304", "8192:32768;128:106368;7866:98374;128:98304", "8192:40960;256:106240;7936:98432",
      "8192:49152;128:106368;8064:98304", "8192:57344;128:106368;8064:98304",
      "8192:65536;128:106368;7680:98304;52:98304", "8192:73728;384:105984;7244:98356;37:98304",
      "8192:81920;128:106368;896:105600;6363:98341;84:98304", "8192:90112;1792:104704;5676:98388;50:98304",
      "8192:98304;2432:104064;5070:98354;60:98304", "3072:103424;8004:98364;4736:98304;19:98304"]
SHAPES = {f"f{i + 1:02d}": [tuple(int(x) for x in c.split(":")) for c in s.split(";")] for i, s in enumerate(C9)}
SHAPES["L1"] = [(8192, 98304), (8192, 98304)]  # our arm e's L1 form: 98,304 cached + 8,192 new per request
SHAPES["n136"] = [(16384, 136000 - 16384)]  # 12-02 LS-IDX-SCORER l16k_n136 (old overlay): the version bridge
MIX = [f"f{i:02d}" for i in range(1, 15)]
# read order: KA (L1 random) first and last; the mix per key kind; the bridge on random keys
ORDER = [("L1", "random"), ("mix", "random"), ("n136", "random"), ("mix", "meanheavy"), ("L1", "meanheavy"), ("L1", "random")]
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
os.makedirs(OUTDIR, exist_ok=True)
LOG = open(os.path.join(OUTDIR, "hc.jsonl"), "w")


def emit(**kw):
    line = json.dumps({"t": round(time.time(), 3), **kw}, default=str)
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
pairs_of = lambda segs: sum(r * c + r * (r + 1) // 2 for r, c in segs)

import pynvml as nv  # noqa: E402

nv.nvmlInit()
_tu = str(torch.cuda.get_device_properties(dev).uuid).replace("GPU-", "")
NVH = next(h for h in (nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount()))
           if _tu in (lambda u: u.decode() if isinstance(u, bytes) else u)(nv.nvmlDeviceGetUUID(h)))
mhz = lambda: nv.nvmlDeviceGetClockInfo(NVH, nv.NVML_CLOCK_SM)
_reasons = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons
energy = lambda: nv.nvmlDeviceGetTotalEnergyConsumption(NVH)  # mJ

from vllm.models.kimi_k3.nvidia.specialized_prefill import indexer as pidx  # noqa: E402  (his, /k31ov, read-only)
from vllm.models.kimi_k3.nvidia.specialized_prefill import indexer_step as istep  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops.dsa_indexer_mxfp4 import mxfp4_q_quant  # noqa: E402
from vllm.utils.deep_gemm import mqa_logits_mx_inputs  # noqa: E402
import importlib.metadata as im  # noqa: E402
import vllm  # noqa: E402


def _ver(d):
    try:
        return im.version(d)
    except im.PackageNotFoundError:
        return None


VLLM_FILE = os.path.realpath(vllm.__file__)
H = pidx.HEADS  # his kernels' head count; his applicable() requires q heads == HEADS
got = {"indexer.py": sha(pidx.__file__), "indexer_step.py": sha(istep.__file__)}
emit(part="env", gpu=torch.cuda.get_device_name(dev), host=os.uname().nodename, claim=os.environ.get("GPOOL_CLAIM"),
     cvd=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__, nsm=torch.cuda.get_device_properties(dev).multi_processor_count,
     his=got, his_files=[pidx.__file__, istep.__file__], words={k: os.environ.get(k) for k in
     ("K31_PIDX_SAMPLES", "K31_PIDX_TIESEG", "K31_PIDX_ONE_PUBLISH")}, samples_mode=pidx._SAMPLES_ENV,
     one_publish=istep.ONE_PUBLISH, tie_seg=pidx.TIE_SEG, vllm_file=VLLM_FILE, heads=H,
     dists={d: _ver(d) for d in ("nvidia-cutlass-dsl", "flashinfer-python", "torch", "triton")},
     bench={f: sha(os.path.join(HERE, f)) for f in sorted(os.listdir(HERE)) if f.endswith((".py", ".sh", ".sha256"))})
emit(part="nvml", power_limit_w=nv.nvmlDeviceGetPowerManagementLimit(NVH) / 1000,
     enforced_w=nv.nvmlDeviceGetEnforcedPowerLimit(NVH) / 1000, mhz=mhz(), reasons=_reasons(NVH))
if got != WANT_SHA or not VLLM_FILE.startswith("/k31ov/"):
    emit(part="void", why="his indexer files are not the capture's, or vllm is not the overlay's", got=got, want=WANT_SHA)
    sys.exit(3)


class Chunk:
    """Stand-in for one prefill chunk of his attention metadata, one request per chunk: the fields _layout reads."""

    def __init__(self, token_start, rows, computed, req):
        n = computed + rows
        self.token_start, self.token_end = token_start, token_start + rows
        self.cu_seqlen_ks = torch.zeros(rows, dtype=torch.int32, device=dev)
        self.cu_seqlen_ke = torch.arange(computed + 1, n + 1, dtype=torch.int32, device=dev)
        self.local_cu_seq_lens = torch.tensor([0, n], dtype=torch.int32, device=dev)
        self.block_table = torch.full((1, 1), req, dtype=torch.int32, device=dev)
        self.logits_inputs, self.pcp_deinterleave_idx = {}, None


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)


def mxfp4(k):
    """[n, 128] fp32 -> (uint8 [n, 64] two E2M1 codes per byte, low nibble first; uint8 [n, 4] UE8M0 per 32 values)."""
    n = k.shape[0]
    b = k.view(n, 4, 32)
    e = torch.ceil(torch.log2(b.abs().amax(-1).clamp_min(1e-30) / 6.0)).clamp(-127, 127)
    x = b / torch.exp2(e)[..., None]
    mag = (x.abs()[..., None] - E2M1).abs().argmin(-1).to(torch.uint8)
    code = (mag | ((x < 0).to(torch.uint8) << 3)).view(n, 128)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous(), (e + 127).to(torch.uint8).contiguous()


def keys_for(g, segs_by_req, kind, gen, mu):
    """Keys of group g (his layout's gathers: one per request at its 128-aligned base), written once."""
    keys = torch.zeros((g.nk, 64), dtype=torch.uint8, device=dev)
    scales = torch.zeros((g.nk, 4), dtype=torch.uint8, device=dev)
    for ci, b, n, base, cu in g.gathers:
        for i in range(0, n, 65536):
            m = min(65536, n - i)
            k = torch.randn(m, D, device=dev, generator=gen)
            if kind == "meanheavy":
                k = mu + 0.16 * k
            a, s = mxfp4(k)
            keys[base + i: base + i + m], scales[base + i: base + i + m] = a, s
    return keys, scales.view(torch.int32).view(g.nk)


def build(name, kind, seed=1209):
    segs = SHAPES[name]
    gen = torch.Generator(device=dev).manual_seed(seed + sorted(SHAPES).index(name) + (100 if kind == "meanheavy" else 0))
    mu = torch.randn(D, device=dev, generator=gen)
    T = sum(r for r, _ in segs)
    chunks, t0 = [], 0
    for i, (r, c) in enumerate(segs):
        chunks.append(Chunk(t0, r, c, i + 1))
        t0 += r
    lay = istep._layout(chunks, dev)  # his layout: _OnePublish or a list of _Group
    one = isinstance(lay, istep._OnePublish)
    groups = [lay.pub] if one else list(lay)
    kk = {id(g): keys_for(g, segs, kind, gen, mu) for g in groups}
    iq = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16, generator=gen)
    iw = torch.randn(T, H, device=dev, dtype=torch.bfloat16, generator=gen)  # bf16 as his wkv_index split gives it
    q, q_scale, w = mxfp4_q_quant(iq, iw, (D ** -0.5) * (H ** -0.5), H)
    del iq, iw
    out = torch.full((T, TOPK), -1, dtype=torch.int32, device=dev)

    def layer():  # one DSA layer of this forward, in his driver's order
        for g in groups:
            rows = slice(g.r0, g.r1)
            _, w16 = mqa_logits_mx_inputs(q[rows].view(torch.int8), q_scale[rows], w[rows])
            w16 = w16.contiguous()
            q8, qs = q[rows].contiguous().view(torch.uint8), q_scale[rows].contiguous()
            keys, ksf = kk[id(g)]
            o = out[rows]
            args = (g.sp, q8, qs, keys, ksf, w16)
            if one:
                pidx.thresholds(*args)
                cand = pidx.publish(*args)
                pidx.cand_select(g.sp, cand, o)
                del cand
                for r in lay.recs:
                    a, b = r.r0 - g.r0, r.r1 - g.r0
                    r.sp.row_bin[: 3 * (b - a)].copy_(g.sp.row_bin[3 * a: 3 * b])
                    pidx.recover(r.sp, q8[a:b], qs[a:b], keys, ksf, w16[a:b], o[a:b])
            else:
                pidx.selective_topk(*args, o)

    info = dict(shape=name, kind=kind, segs=segs, rows=T, pairs=pairs_of(segs), layout="one_publish" if one else "regular",
                groups=len(groups), rec_groups=len(lay.recs) if one else 0, samples=[g.sp.samples for g in groups],
                nk=[g.nk for g in groups])
    return layer, groups, info


def flagged(groups):
    return sum(int((g.sp.row_bin[1:3 * g.sp.t:3] != 0).sum()) for g in groups)


def read(seq, name, kind, fn, parts, pairs):
    """kc1 read: warm, TIMED synced loops (per-part events inside a loop), then READ_S back to back under the energy counter."""
    t_end = time.time() + WARM_S
    while time.time() < t_end:
        fn()
    torch.cuda.synchronize()
    ts, cm, cr, per = [], [], [], collections.defaultdict(list)
    for _ in range(TIMED):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(len(parts) + 1)]
        ev[0].record()
        for i, (pn, pf) in enumerate(parts):
            pf()
            ev[i + 1].record()
        ev[-1].synchronize()
        for i, (pn, _) in enumerate(parts):
            per[pn].append(ev[i].elapsed_time(ev[i + 1]))
        ts.append(ev[0].elapsed_time(ev[-1])); cm.append(mhz()); cr.append(int(_reasons(NVH)))
    ts.sort()
    nb = max(5, int(READ_S * 1000 / ts[len(ts) // 2]))
    j0 = energy()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(nb):
        fn()
    e.record(); e.synchronize()
    j1 = energy()
    med = lambda v: sorted(v)[len(v) // 2]
    emit(part="read", seq=seq, shape=name, kind=kind, layers=len(parts), pairs=pairs, med_ms=med(ts), min_ms=ts[0], max_ms=ts[-1],
         part_med_ms={k: round(med(v), 4) for k, v in per.items()}, clk=cm, clk_med=med(cm),
         cap_frac=sum(1 for r in cr if r & 0x4) / len(cr), hw_n=sum(1 for r in cr if r & 0xE8),
         bb_n=nb, bb_ms=s.elapsed_time(e) / nb, mj_loop=(j1 - j0) / nb, w_bb=(j1 - j0) / s.elapsed_time(e),
         mem_gb=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2))


def names(name, kind, fn, layers):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(NPROF):
            fn()
        torch.cuda.synchronize()
    ms, calls = collections.Counter(), collections.Counter()
    for ev in p.key_averages():
        us = getattr(ev, "self_device_time_total", None) or getattr(ev, "self_cuda_time_total", 0)
        if us > 0:
            ms[ev.key] += us / NPROF / layers / 1000
            calls[ev.key] += ev.count / NPROF / layers
    emit(part="names", shape=name, kind=kind, layers=layers, ms_per_layer={k: round(v, 4) for k, v in ms.most_common(60)},
         calls_per_layer={k: round(calls[k], 3) for k, _ in ms.most_common(60)}, kern_ms_per_layer=round(sum(ms.values()), 4))


# ---------------------------------------------------------------- idle
torch.cuda.synchronize()
j0, t0 = energy(), time.time()
time.sleep(IDLE_S)
j1, t1 = energy(), time.time()
emit(part="idle", w=(j1 - j0) / 1000 / (t1 - t0), mhz=mhz(), reasons=_reasons(NVH))

built = {}
rc = 0
for seq, (name, kind) in enumerate(ORDER):
    try:
        for nm in (MIX if name == "mix" else [name]):
            if (nm, kind) not in built:
                tb = time.time()
                layer, groups, info = build(nm, kind)
                tf = time.time()
                layer(); torch.cuda.synchronize()
                emit(part="build", **info, build_s=round(tf - tb, 2), first_s=round(time.time() - tf, 2),
                     flagged=flagged(groups))
                built[(nm, kind)] = (layer, groups, info)
        parts = [(nm, built[(nm, kind)][0]) for nm in (MIX if name == "mix" else [name])]
        fn = lambda parts=parts: [pf() for _, pf in parts]
        read(seq, name, kind, fn, parts, sum(built[(nm, kind)][2]["pairs"] for nm, _ in parts))
        if seq < len(ORDER) - 1 and (name, kind) not in [o for o in ORDER[:seq]]:
            names(name, kind, fn, len(parts))
        emit(part="flags", seq=seq, shape=name, kind=kind,
             flagged={nm: flagged(built[(nm, kind)][1]) for nm, _ in parts})
        need = {(nm, k) for n, k in ORDER[seq + 1:] for nm in (MIX if n == "mix" else [n])}
        for key in [k for k in built if k not in need]:  # drop builds no later read uses (mix x 2 kinds held at most once each)
            del built[key]
        torch.cuda.empty_cache()
    except Exception as ex:  # noqa: BLE001
        import traceback
        emit(part="read_error", seq=seq, shape=name, kind=kind, err=repr(ex)[:1500], tb=traceback.format_exc()[-2500:])
        rc = 1
        torch.cuda.empty_cache()
emit(part="done", rc=rc)
sys.exit(rc)
