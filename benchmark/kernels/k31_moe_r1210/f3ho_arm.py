"""Bench-only adapter for the existing, default-off K3.1 F3ho runner.

Build only after served ``ensure_tuned`` and workspace allocation. Explicit
split arms temporarily override K31PF_F3HO_BSMS during serial construction and
restore its exact prior value or absence immediately, including on failure.
The process environment is preserved outside construction. This module does
not change a4w4 globals, tactic tables, or runtime code. bench.py enables these
separate arms only with explicit --with-f3ho.

Example integration, after restoring the ordinary ``served`` variant::

    arm = build(W, 16, 16384, a4w4._workspace)
    arm.run(x, ids, route_weights, output)
    # Smoke only: fill_sentinel before run, snapshot after run.
    arm.fill_sentinel()
    arm.run(x, ids, route_weights, output)
    snapshot = arm.fc1_snapshot(x.shape[0])
    arm.close()

This adapter retains the existing flag path's eligible range [12288,16384].
T=8192 and T>16384 are unsupported here; they must not silently fall back and
then be reported as F3ho. CUDA graph capture is unsupported by the runner.

Snapshot row mapping follows kern-moe3/bench/quad/km3q.py real_arm; scale
unswizzling follows kern-prefill/m3-real/bin/kp_m2.py fc1_snapshot. Those are
historically validated helpers, not a new correctness result for this adapter.
"""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _temporary_b_sm_count(count):
    """Select an existing constructor option without leaving process state."""
    key = "K31PF_F3HO_BSMS"
    previous = os.environ.get(key)
    if count is None:
        yield previous
        return
    if not isinstance(count, int) or count <= 0 or count % 2:
        raise ValueError("F3ho B-group count must be a positive even integer")
    try:
        os.environ[key] = str(count)
        yield str(count)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


class F3hoArm:
    """Own one runner; use serially with the served path and its workspace."""

    def __init__(self, model_weights, runner, a4w4_module, f3ho_module, served_workspace,
                 arm_name="f3ho", b_sms_env=None, b_sm_count_override=None):
        self.model_weights = model_weights
        self.runner = runner
        self.a4w4 = a4w4_module
        self.f3ho = f3ho_module
        self.served_workspace = served_workspace
        self.arm_name = arm_name
        self.b_sms_env = b_sms_env
        self.b_sm_count_override = b_sm_count_override

    def run(self, x, ids, weights, out):
        """Run token quantization, hybrid sort/scatter, both FCs and combine.

        ``weights`` here means FP32 routing weights [T,top-k]. Model expert
        weights are the unchanged prepared object passed to build(). No sync,
        host read of device values, or profiling is inserted into this call.
        """
        if not self.runner.accepts(self.model_weights, x.shape[0], ids.shape[1]):
            raise ValueError(
                f"F3ho accepts T={self.runner.min_rows}..{self.runner.max_rows}, "
                f"top-k={self.runner.top_k}, matching expert shape, outside CUDA graph capture; "
                f"received T={x.shape[0]}, top-k={ids.shape[1]}"
            )
        x_fp4, x_sf = self.a4w4._quantize_tokens(self.model_weights, x)
        return self.runner.run(self.model_weights, x_fp4, x_sf, ids, weights, out)

    def fill_sentinel(self):
        """Smoke-only: caller must snapshot the other arm before shared writes."""
        self.runner.bufs.fc1.fill_(0x5A)
        self.runner.bufs.fc1_sf.fill_(0x5A)

    def fc1_snapshot(self, tokens):
        """Return the bench's FC1 snapshot schema in expanded token/top-k order.

        The stock sort map refers to old 128-row tiles. new_tile maps each old
        tile to [B tiles, S tiles]; B is compact at row 0 and S starts at
        s_offset. Merely indexing the hybrid buffers with the old map is wrong.
        This function synchronizes and reads plan counts; never call it inside
        a measured or profiled forward.
        """
        import torch

        runner, b = self.runner, self.runner.bufs
        torch.cuda.synchronize(self.model_weights.w13.device)
        expanded = tokens * runner.top_k
        old = b.expanded_to_permuted[:expanded].long().clone()
        new_tile = b.new_tile[old // 128].long()
        b_tiles = int(b.counts[2].item())
        physical = torch.where(
            new_tile < b_tiles,
            new_tile * 128,
            b.s_offset + (new_tile - b_tiles) * 128,
        ) + old % 128
        if int(physical.min()) < 0 or int(physical.max()) >= b.rows:
            raise RuntimeError("F3ho physical FC1 map is outside its allocated rows")
        inverse = b.permuted_to_expanded_h[physical].long()
        if not torch.equal(inverse, torch.arange(expanded, device=physical.device)):
            raise RuntimeError("F3ho physical map does not invert the expanded route IDs")
        data = b.fc1[: b.rows * runner.inter // 2].view(b.rows, runner.inter // 2)
        cols = runner.fc1_sf_cols
        # 128x4 scale atoms, K atoms inner. s_offset is 256-row aligned, so the
        # two separately launched group segments share this flat atom layout.
        sf = b.fc1_sf[: b.rows * cols].view(b.rows // 128, cols // 4, 32, 4, 4)
        sf = sf.permute(0, 3, 2, 1, 4).reshape(b.rows, cols)
        return dict(
            e2p=physical.clone(),
            data=data[physical].clone(),
            sf=sf[physical].clone(),
            padded_rows=int(b.total_padded.item()),
            hybrid_rows=b.rows,
            hybrid_b_pairs=int(b.counts[0].item()),
            hybrid_s_tiles=int(b.counts[1].item()),
        )

    def describe(self):
        """Small provenance/shape record; call outside measurement."""
        runner, b = self.runner, self.runner.bufs
        files = [self.a4w4.__file__, self.f3ho.__file__]
        vendor = Path(self.f3ho.__file__).parent
        files.extend(str(vendor / name) for name in (
            "fi072_gather_act_fusion.py", "fi072_rubin_gather_swiglu_fusion.py", "fi072_finalize_fusion.py"
        ))
        return dict(
            arm=self.arm_name, integration="direct existing runner; runtime env/global dispatch unchanged",
            min_tokens=runner.min_rows, max_tokens=runner.max_rows,
            experts=runner.num_experts, hidden=runner.hidden, intermediate=runner.inter, top_k=runner.top_k,
            b_clusters=runner.b_clusters, s_clusters=runner.s_clusters,
            alt_b_clusters=runner.alt_b_clusters, alt_s_clusters=runner.alt_s_clusters,
            b_sms_env=self.b_sms_env, b_sm_count_override=self.b_sm_count_override,
            grid_budget_note="B uses two CTAs per cluster; S uses one; these are grid budgets, not SM affinity",
            b_gemm=self.f3ho._B_GEMM, s_gemm=self.f3ho._S_GEMM,
            own_buffer_bytes=b.nbytes_own, hybrid_rows=b.rows, s_offset=b.s_offset,
            fc1_shares_served=b.fc1.data_ptr() == self.served_workspace.fc1.data_ptr(),
            fc1_sf_shares_served=b.fc1_sf.data_ptr() == self.served_workspace.fc1_sf.data_ptr(),
            files={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
        )

    def close(self):
        """Synchronize this benchmark's GPU work and destroy its own side stream."""
        import torch

        torch.cuda.synchronize(self.model_weights.w13.device)
        self.runner.close()


def build(weights, topk, maxT, servedworkspace, *, b_sm_count=None, arm_name="f3ho"):
    """Build an isolated existing runner after ordinary served tuning.

    Requires the served FlashInfer 0.7.2 file hashes and SM107, as checked by
    f3ho.unsupported_reason. With b_sm_count=None, honors an explicitly supplied
    K31PF_F3HO_BSMS or uses the original 150-B-SM split when it is absent. An
    explicit b_sm_count temporarily overrides that variable while the existing
    constructor runs, then restores it. Both vendored FC cache keys include max_active_clusters,
    so runners with different grid budgets have distinct compiled entries.
    Construct and run benchmark arms serially; this is not a concurrent API.
    """
    from sglang.srt.layers.moe.k31_vendor import f3ho
    from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill as a4w4

    minT = a4w4._F3HO_DEFAULT_MIN_ROWS
    if not minT <= maxT <= f3ho.MAX_ROWS:
        raise ValueError(f"F3ho adapter maxT must be {minT}..{f3ho.MAX_ROWS}; received {maxT}")
    if not (a4w4._table and a4w4._table.tactics):
        raise ValueError("Build F3ho only after the served tactic table is initialized")
    reason = f3ho.unsupported_reason(weights.w13.device)
    if reason is not None:
        raise RuntimeError(f"F3ho unsupported: {reason}")
    with _temporary_b_sm_count(b_sm_count) as constructor_env:
        runner = f3ho.build(
            num_experts=weights.num_experts, hidden=weights.hidden, inter=weights.inter,
            top_k=topk, min_rows=minT, max_rows=maxT,
            fc1_sf_cols=a4w4._fc1_sf_cols(weights.inter), device=weights.w13.device,
            served_fc1=servedworkspace.fc1, served_fc1_sf=servedworkspace.fc1_sf,
        )
    return F3hoArm(weights, runner, a4w4, f3ho, servedworkspace,
                   arm_name=arm_name, b_sms_env=constructor_env, b_sm_count_override=b_sm_count)
