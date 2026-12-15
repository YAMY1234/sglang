"""dv2 DMGLUE check and plant v0.1 (DV2R332.22, 12-05 PST; Claude Code; VR200 internal; RIG ONLY; plain ASCII).

Imported only when SGLANG_DV2_DMGLUE=1 and SGLANG_DV2_DMGLUE_CHECK=1 (trtllm_mla_backend.glue_draft_metadata calls install()); the served
form (SGLANG_DV2_DMGLUE=1 alone) never imports it.

CHECK (SGLANG_DV2_DMGLUE_CHECK=1): every draft glue-graph replay on a DMGLUE backend is followed by the stock eager prep on the same step's
replay view (the word-off path, init_forward_metadata_out_graph), and the metadata the glue graph wrote (global_seq_lens_k, seq_lens_k,
block_kv_indices[:bs] full width, seq_lens_q, cu_seqlens_q and the python ints) is compared bitwise with what the eager prep writes into the
same buffers. Each replay goes through MetadataGlueGraph.run with a fresh replay view (is_captured() answers False for a DMGLUE glue), so
the reference reads this step's inputs. The eager prep runs last, so the draft graph always reads the stock metadata in this mode.
Log lines: 'DV2_DMGLUE CHECK checked <n> mismatch <m> keys <bs list> first <name:count,..>' every SGLANG_DV2_DMGLUE_LOG_EVERY checks
(default 20) and on the first 3 mismatches 'DV2_DMGLUE MISMATCH bs <bs> <name>:<differing elements>,..'.

PLANT (SGLANG_DV2_DMGLUE_PLANT=stale, needs CHECK=1; must-fail control): the glue capture reads a copy of seq_lens frozen at the key's last
warm-up instead of the replay view's static buffer, so every later replay of that key writes stale lengths and page tables. The CHECK must
report mismatches; a check that reads 0 under this plant is blind.
"""

import logging
import os

import torch

from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph

logger = logging.getLogger(__name__)

LOG_EVERY = max(1, int(os.environ.get("SGLANG_DV2_DMGLUE_LOG_EVERY", "20")))
TENSORS = ("global_seq_lens_k", "seq_lens_k", "block_kv_indices", "seq_lens_q", "cu_seqlens_q")
INTS = ("max_seq_len_k", "max_seq_len_q", "sum_seq_lens_q")
_PHASE = [None]  # 'warmup' | 'capture' | None while MetadataGlueGraph.run serves a DMGLUE backend
_INSTALLED = [False]


def _leaves(attn_backend):
    return [b for b in MetadataGlueGraph._leaves(attn_backend) if getattr(b, "_dv2_dmglue", False)]


def _snapshot(leaves, bs):
    snap = []
    for b in leaves:
        md = getattr(b, "decode_cuda_graph_metadata", {}).get(bs)
        if md is None:
            continue
        for name in TENSORS:
            t = getattr(md, name, None)
            if isinstance(t, torch.Tensor):
                snap.append((name, md, t.clone()))
        for name in INTS:
            snap.append((name, md, getattr(md, name, None)))
    return snap


def _check(glue, leaves, attn_backend, fb_view, key):
    bs = int(key[0])
    snap = _snapshot(leaves, bs)
    attn_backend.init_forward_metadata_out_graph(fb_view)  # the stock eager prep (word-off path) on this step's view
    bad = []
    for name, md, before in snap:
        now = getattr(md, name, None)
        if isinstance(before, torch.Tensor):
            if not isinstance(now, torch.Tensor) or now.shape != before.shape:
                bad.append((name, -1))
            elif not torch.equal(before, now):
                bad.append((name, int((before != now).sum().item())))
        elif before != now:
            bad.append((name, -2))
    st = glue.__dict__.setdefault("_dv2_dmglue_stats", {"checked": 0, "mismatch": 0, "keys": set(), "names": {}})
    st["checked"] += 1
    st["keys"].add(bs)
    if not snap:
        bad.append(("no_metadata", -3))  # nothing to compare is a failed check, never a pass
    if bad:
        st["mismatch"] += 1
        for name, _n in bad:
            st["names"][name] = st["names"].get(name, 0) + 1
        if st["mismatch"] <= 3:
            logger.info("DV2_DMGLUE MISMATCH bs %d %s", bs, ",".join("%s:%d" % (n, c) for n, c in bad))
    if st["checked"] % LOG_EVERY == 0 or st["mismatch"] == 1 and bad:
        logger.info(
            "DV2_DMGLUE CHECK checked %d mismatch %d keys %s first %s",
            st["checked"],
            st["mismatch"],
            ",".join(str(k) for k in sorted(st["keys"])),
            ",".join("%s:%d" % kv for kv in sorted(st["names"].items())) or "-",
        )


def _install_plant():
    from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend

    orig = TRTLLMMLABackend._apply_cuda_graph_metadata

    def _apply_cuda_graph_metadata(self, plan, bs, req_pool_indices, seq_lens, forward_mode):
        if getattr(self, "_dv2_dmglue", False) and _PHASE[0] is not None:
            stash = self.__dict__.setdefault("_dv2_dmglue_stash", {})
            k = (int(bs), str(forward_mode))
            if _PHASE[0] == "warmup":
                stash[k] = seq_lens.clone()  # outside any capture: a fresh tensor holding this warm-up's lengths
            elif k in stash:
                seq_lens = stash[k]  # the capture reads the frozen copy: every replay of this key is stale
                logger.info("DV2_DMGLUE PLANT stale: bs %d capture reads a frozen seq_lens copy (must-fail control)", int(bs))
        return orig(self, plan=plan, bs=bs, req_pool_indices=req_pool_indices, seq_lens=seq_lens, forward_mode=forward_mode)

    TRTLLMMLABackend._apply_cuda_graph_metadata = _apply_cuda_graph_metadata


def install():
    """CHECK (and the PLANT when set). Idempotent; called from glue_draft_metadata at runner init, before any replay."""
    if _INSTALLED[0]:
        return
    check = os.environ.get("SGLANG_DV2_DMGLUE_CHECK", "0") == "1"
    plant = os.environ.get("SGLANG_DV2_DMGLUE_PLANT", "")
    if plant not in ("", "stale"):
        raise RuntimeError("dv2 DMGLUE: SGLANG_DV2_DMGLUE_PLANT=%r (only 'stale')" % plant)
    if plant and not check:
        raise RuntimeError("dv2 DMGLUE: the stale plant needs SGLANG_DV2_DMGLUE_CHECK=1")
    if not check:
        return
    _INSTALLED[0] = True
    orig_run = MetadataGlueGraph.run
    orig_is_captured = MetadataGlueGraph.is_captured

    def is_captured(self, key):
        if getattr(self, "_dv2_dmglue_seen", False):
            return False  # CHECK: no view-free replay; run() gets this step's replay view
        return orig_is_captured(self, key)

    def run(self, attn_backend, fb_view, key):
        leaves = _leaves(attn_backend)
        if not leaves:
            return orig_run(self, attn_backend, fb_view, key)
        self._dv2_dmglue_seen = True
        st = self._states.get(key)
        ready = st is not None and st["graph"] is not None and not self.disabled
        if not ready and not self.disabled:
            _PHASE[0] = "warmup" if st is None or st["warmups"] < self.NUM_WARMUP else "capture"
        try:
            orig_run(self, attn_backend, fb_view, key)
        finally:
            _PHASE[0] = None
        if ready:
            _check(self, leaves, attn_backend, fb_view, key)

    MetadataGlueGraph.is_captured = is_captured
    MetadataGlueGraph.run = run
    if plant == "stale":
        _install_plant()
    logger.info("DV2_DMGLUE CHECK installed (log every %d checks; plant %s)", LOG_EVERY, plant or "-")
