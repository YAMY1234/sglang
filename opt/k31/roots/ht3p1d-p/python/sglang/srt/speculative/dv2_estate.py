# dv2 V2PORT K5 (plan critic K5): the corrector window E-state recorder. TEST ONLY. VR200 / K3.1 campaign internal.
"""Records what the corrector window was built from and what it holds, so an offline checker (dv2kit/estate_check.py) can compare
the window against the window contract with expected values computed from the recorded inputs (never from the ring).

Armed by SGLANG_DV2_ESTATE_DIR=<dir> (off: no recorder object, no code path change). SGLANG_DV2_ESTATE_TRACK=N (default 12) tracks
the first N requests seen in extend batches, in arrival order, whose rid starts with SGLANG_DV2_ESTATE_RID_PREFIX (default '': any rid;
the dry client sends 'estate-NN', so warm-up and bootstrap requests are never tracked). SGLANG_DV2_ESTATE_MUTANTS='-,-,a,b,...' assigns a planted ring bug to
tracked request i ('-' = clean): a = no verify append, b = floor re-recorded on every extend, c = floor never re-recorded on slot
reuse (stale rows), d = window rows older than anchor - window / 2 masked. Mutants act on EVERY rank (the ring is replicated and the ranks
must draft the same tokens); only TP rank 0 writes files.

Files (TP rank 0): estate_meta.json; rec_<seq>.pt per event: kind 'extend' / 'verify' (rid, slot, generation, prefix_len, positions,
committed mask, ctx_hidden rows of the committed positions, BF16 as written) and kind 'window' (rid, slot, anchor, gathered window
[W, blocks, 2D] BF16, valid [W], min_pos), the window dumped at the start of a decode round after every queued window write.
"""
import json
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class EStateRecorder:
    def __init__(self, out_dir: str, tp_rank: int, *, ntrack: int, mutants: list, rid_prefix: str = ""):
        self.dir = out_dir
        self.rid_prefix = rid_prefix
        self.rank = int(tp_rank)
        self.ntrack = int(ntrack)
        self.mutants = list(mutants)
        self.tracked: dict = {}  # rid -> tracking index
        self.seq = 0
        self.rounds = 0
        self.every = int(os.environ.get("SGLANG_DV2_ESTATE_EVERY", "1") or 1)
        # slot -> mutant letter, for live tracked requests (rank-uniform: built from batch.reqs on every rank)
        self.slot_mut: dict = {}
        # gather-side mutant d: a static device tensor of slots (graph-safe, updated in place), -1 = unused
        self.mut_d_slots: Optional[torch.Tensor] = None
        if self.rank == 0:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "estate_meta.json"), "w") as f:
                json.dump({"ntrack": self.ntrack, "mutants": self.mutants, "every": self.every, "rid_prefix": self.rid_prefix}, f)
        logger.info("DV2 ESTATE armed tp_rank=%d dir=%s track=%d mutants=%s", self.rank, out_dir, self.ntrack, ",".join(self.mutants))

    @classmethod
    def maybe_make(cls, tp_rank: int) -> Optional["EStateRecorder"]:
        d = os.environ.get("SGLANG_DV2_ESTATE_DIR", "")
        if not d:
            return None
        muts = [m.strip() for m in os.environ.get("SGLANG_DV2_ESTATE_MUTANTS", "").split(",") if m.strip()]
        return cls(d, tp_rank, ntrack=int(os.environ.get("SGLANG_DV2_ESTATE_TRACK", "12") or 12), mutants=muts,
                   rid_prefix=os.environ.get("SGLANG_DV2_ESTATE_RID_PREFIX", ""))

    # ---- bookkeeping (every rank)
    def _mut_of(self, idx: int) -> str:
        m = self.mutants[idx] if idx < len(self.mutants) else "-"
        return m if m in ("a", "b", "c", "d") else "-"

    def _track(self, reqs) -> None:
        for r in reqs:
            if r.rid not in self.tracked and len(self.tracked) < self.ntrack and str(r.rid).startswith(self.rid_prefix):
                self.tracked[r.rid] = len(self.tracked)

    def refresh_slots(self, reqs, device) -> None:
        """Update slot -> mutant from the requests of this batch (called before the ring calls of an extend and at every draft
        start): a slot's entry follows its CURRENT occupant, so a slot a mutant request left is clean again for the next one."""
        for r in reqs:
            i = self.tracked.get(r.rid)
            m = self._mut_of(i) if i is not None else "-"
            slot = int(r.kv.req_pool_idx)
            if m == "-":
                self.slot_mut.pop(slot, None)
            else:
                self.slot_mut[slot] = m
        if self.mut_d_slots is None:  # set_estate allocates it before any graph capture; this is a fallback
            self.mut_d_slots = torch.full((16,), -1, dtype=torch.int64, device=device)
        d = sorted(s for s, m in self.slot_mut.items() if m == "d")[:16]
        host = torch.full((16,), -1, dtype=torch.int64)
        if d:
            host[: len(d)] = torch.tensor(d, dtype=torch.int64)
        self.mut_d_slots.copy_(host.to(device))

    def slots_with(self, letter: str) -> list:
        return [s for s, m in self.slot_mut.items() if m == letter]

    def _save(self, obj: dict) -> None:
        if self.rank != 0:
            return
        p = os.path.join(self.dir, f"rec_{self.seq:07d}.pt")
        torch.save(obj, p + ".tmp")
        os.replace(p + ".tmp", p)
        self.seq += 1

    # ---- events
    def on_extend(self, worker, batch, positions: torch.Tensor, target_hidden: torch.Tensor, req_generation) -> None:
        """After the extend window write: the extend rows of tracked requests (all extended positions are committed)."""
        self._track(batch.reqs)
        ext = [int(x) for x in batch.extend_lens]
        pre = [int(x) for x in batch.prefix_lens]
        if not any(r.rid in self.tracked for r in batch.reqs):
            return
        ch = self._project(worker, target_hidden)  # every rank (the fc may all-reduce)
        if self.rank != 0:
            return
        pos = positions.reshape(-1).to("cpu", torch.int64)
        off = 0
        for i, r in enumerate(batch.reqs):
            n = ext[i]
            if r.rid in self.tracked:
                slot = int(r.kv.req_pool_idx)
                self._save({
                    "kind": "extend", "rid": r.rid, "idx": self.tracked[r.rid], "slot": slot,
                    "generation": int(req_generation[slot]), "prefix_len": pre[i],
                    "positions": pos[off:off + n].clone(), "committed": torch.ones(n, dtype=torch.bool),
                    "ctx_hidden": ch[off:off + n].to("cpu").clone(), "round": self.rounds,
                })
            off += n

    def on_verify(self, worker, batch, positions_2d: torch.Tensor, target_hidden: torch.Tensor, commit_lens: torch.Tensor) -> None:
        """After the verify window write was queued: the committed rows of tracked requests."""
        if not any(r.rid in self.tracked for r in batch.reqs):
            return
        ch = self._project(worker, target_hidden)
        if self.rank != 0:
            return
        bs, blk = int(positions_2d.shape[0]), int(positions_2d.shape[1])
        cl = commit_lens.to("cpu", torch.int64).tolist()
        pos = positions_2d.to("cpu", torch.int64)
        ch = ch.view(bs, blk, -1)
        for i, r in enumerate(batch.reqs):
            if r.rid not in self.tracked:
                continue
            slot = int(r.kv.req_pool_idx)
            steps = torch.arange(blk)
            self._save({
                "kind": "verify", "rid": r.rid, "idx": self.tracked[r.rid], "slot": slot,
                "generation": int(worker.model_runner.req_to_token_pool.req_generation[slot]),
                "positions": pos[i].clone(), "committed": steps < int(cl[i]),
                "ctx_hidden": ch[i].to("cpu").clone(), "round": self.rounds,
            })

    def on_draft_start(self, worker, batch, positions_2d: torch.Tensor) -> None:
        """Start of a decode round, after the window writes of the previous round were queued: dump the tracked windows."""
        self.rounds += 1
        if self.rounds % self.every:
            return
        live = [(i, r) for i, r in enumerate(batch.reqs) if r.rid in self.tracked]
        if not live:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # every stream: the window writes (aux graph on a side stream) are complete
        ctx = worker.corrector_context
        rows = torch.tensor([i for i, _ in live], dtype=torch.int64, device=positions_2d.device)
        slots = batch.req_pool_indices.index_select(0, rows)
        anchors = positions_2d[:, 0].index_select(0, rows)
        with torch.inference_mode():
            kv, valid = ctx.gather(slots, anchors)
            mp = ctx.ring.min_pos.index_select(0, slots)
        if self.rank != 0:
            return
        kv, valid, mp = kv.to("cpu"), valid.to("cpu"), mp.to("cpu")
        sl, an = slots.to("cpu").tolist(), anchors.to("cpu").tolist()
        for k, (i, r) in enumerate(live):
            self._save({
                "kind": "window", "rid": r.rid, "idx": self.tracked[r.rid], "slot": int(sl[k]), "anchor": int(an[k]),
                "kv": kv[k].clone(), "valid": valid[k].clone(), "min_pos": int(mp[k]), "round": self.rounds,
            })

    @staticmethod
    def _project(worker, target_hidden: torch.Tensor) -> torch.Tensor:
        from sglang.srt.speculative.spec_utils import draft_tp_context  # the worker's own import

        with torch.inference_mode(), draft_tp_context(worker.draft_parallel_layout):
            return worker._project_target_hidden(target_hidden)
