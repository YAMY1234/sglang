"""GPU regressions for immutable state plus native-size ReplaySSM rings.

The physical read slot is deliberately beyond the logical ring pool. Compare
the remapped run with the same kernel's existing indexing, including every
untouched ring row and persistent state byte. No cross-kernel tolerance hides
an addressing change.
"""

import importlib

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _inputs():
    torch.manual_seed(712)
    n, t, h, k, slots = 2, 6, 2, 128, 8
    dim = 3 * h * k

    def rand(*shape, fp32=False):
        return torch.randn(
            *shape, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16
        )

    return {
        "n": n,
        "t": t,
        "h": h,
        "k": k,
        "dim": dim,
        "mixed": rand(n * t, dim),
        "a": rand(1, n * t, h, k),
        "b": rand(1, n * t, h),
        "w": rand(dim, 4, fp32=True) * 0.1,
        "conv": rand(slots, 3, dim),
        "state": rand(slots, h, k, k, fp32=True),
        "alog": rand(h, fp32=True),
        "dtb": rand(h * k, fp32=True),
        "onorm": rand(1, n * t, h, k),
        "onw": rand(k, fp32=True),
        "physical": torch.tensor([6, 7], dtype=torch.int32, device="cuda"),
        "logical": torch.tensor([1, 2], dtype=torch.int32, device="cuda"),
        "scratch": torch.arange(n, dtype=torch.int32, device="cuda"),
        "cu": torch.arange(0, (n + 1) * t, t, dtype=torch.int32, device="cuda"),
    }


def _run(which, inp, *, separate):
    n, t, h, k = (inp[x] for x in ("n", "t", "h", "k"))
    ring_slots = 3 if separate else 8
    rings = {
        "replayssm_rawv": torch.full(
            (ring_slots, h, 16, k), 42, device="cuda", dtype=torch.bfloat16
        ),
        "replayssm_rawk": torch.full(
            (ring_slots, h, 16, k), 42, device="cuda", dtype=torch.bfloat16
        ),
        "replayssm_g": torch.full(
            (ring_slots, h, 16, k), 42, device="cuda", dtype=torch.float32
        ),
        "replayssm_beta": torch.full(
            (ring_slots, h, 16), 42, device="cuda", dtype=torch.float32
        ),
    }
    ring_args = dict(rings, ring_state_indices=inp["logical"] if separate else None)
    win = torch.zeros(n, t, 3, inp["dim"], device="cuda", dtype=torch.bfloat16)
    conv, state = inp["conv"].clone(), inp["state"].clone()
    if which == "triton_fused":
        from sglang.kernels.ops.attention.linear.fused_kda_conv_recurrent_verify import (
            fused_kda_conv_gating_verify,
        )

        out = fused_kda_conv_gating_verify(
            mixed_qkv=inp["mixed"],
            conv_weight=inp["w"],
            conv_bias=None,
            conv_state=conv.transpose(-1, -2),
            conv_state_indices=inp["physical"],
            intermediate_conv_window=win.transpose(-1, -2),
            intermediate_state_indices=inp["scratch"],
            a=inp["a"].reshape(n * t, h * k),
            b=inp["b"].reshape(n * t, h),
            A_log=inp["alog"],
            dt_bias=inp["dtb"],
            ssm_states=state,
            cache_indices=inp["physical"],
            intermediate_states_buffer=None,
            scale=k**-0.5,
            T=t,
            num_q_heads=h,
            num_v_heads=h,
            head_k_dim=k,
            head_v_dim=k,
            lower_bound=-5.0,
            cache_ring=True,
            **ring_args,
        )
    elif which == "triton_unfused":
        from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

        mixed = (
            causal_conv1d_update(
                inp["mixed"].view(n, t, -1).transpose(1, 2),
                conv.transpose(-1, -2),
                inp["w"],
                activation="silu",
                conv_state_indices=inp["physical"],
                intermediate_conv_window=win.transpose(-1, -2),
                intermediate_state_indices=inp["scratch"],
                write_conv_state=False,
            )
            .transpose(1, 2)
            .reshape(n * t, -1)
        )
        q, key, v = [x.reshape(1, n * t, h, k) for x in mixed.chunk(3, dim=-1)]
        out = fused_sigmoid_gating_delta_rule_update(
            A_log=inp["alog"],
            a=inp["a"],
            dt_bias=inp["dtb"],
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=key,
            v=v,
            b=inp["b"],
            initial_state_source=state,
            initial_state_indices=inp["physical"],
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=inp["cu"],
            is_kda=True,
            lower_bound=-5.0,
            disable_state_update=True,
            cache_steps=t,
            cache_ring=True,
            **ring_args,
        )
    else:
        if which == "fvr":
            from sglang.srt.layers.attention.linear.kda_fvr import fvr_try as fn
        else:
            mod = "kda_decode_mtp" if which == "cute_v1" else "kda_decode_mtp_v2"
            fn = importlib.import_module(
                "sglang.kernels.ops.attention." + mod
            ).fused_kda_decode_mtp_dspark
        q, key, v = [x.reshape(1, n * t, h, k) for x in inp["mixed"].chunk(3, dim=-1)]
        wq, wk, wv = inp["w"].chunk(3, dim=0)
        cq, ck, cv = [x.transpose(-1, -2) for x in conv.chunk(3, dim=-1)]
        iq, ik, iv = [x.transpose(-1, -2) for x in win.chunk(3, dim=-1)]
        out = fn(
            x_q=q,
            x_k=key,
            x_v=v,
            w_q=wq,
            w_k=wk,
            w_v=wv,
            cs_q=cq,
            cs_k=ck,
            cs_v=cv,
            g=inp["a"],
            beta=inp["b"],
            A_log=inp["alog"],
            dt_bias=inp["dtb"],
            recurrent_state=state,
            intermediate_ssm=None,
            intermediate_state_indices=inp["scratch"],
            intermediate_conv_q=iq,
            intermediate_conv_k=ik,
            intermediate_conv_v=iv,
            ssm_state_indices=inp["physical"],
            cu_seqlens=inp["cu"],
            lower_bound=-5.0,
            onorm_gate=inp["onorm"],
            onorm_weight=inp["onw"],
            onorm_eps=1e-6,
            **ring_args,
        )
        assert out is not None, "FVR must engage under the served LAT8 configuration"
    assert torch.equal(conv, inp["conv"]), "verify mutated persistent conv state"
    assert torch.equal(state, inp["state"]), "verify mutated persistent temporal state"
    return out, win, rings


@pytest.mark.parametrize(
    "which", ["triton_fused", "triton_unfused", "cute_v1", "cute_v2", "fvr"]
)
def test_verify_uses_physical_state_and_logical_rings(which, monkeypatch):
    cc = torch.cuda.get_device_capability()
    if which.startswith("cute") and cc[0] != 10:
        pytest.skip("CuTe verify requires SM10x")
    if which == "fvr":
        if cc != (10, 7):
            pytest.skip("served FVR requires VR200 SM107")
        monkeypatch.setenv("K31HT_KDA_FVR", "1")
        monkeypatch.setenv("K31HT_KDA_FVR_LAT", "8")
    inp = _inputs()
    old_out, old_win, old_rings = _run(which, inp, separate=False)
    new_out, new_win, new_rings = _run(which, inp, separate=True)
    assert torch.equal(new_out, old_out)
    assert torch.equal(new_win, old_win)
    for name in old_rings:
        expected = torch.full_like(new_rings[name], 42)
        expected[inp["logical"]] = old_rings[name][inp["physical"]]
        assert torch.equal(new_rings[name], expected), name


def test_conv_readonly_keeps_outputs_and_candidate_windows():
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    inp = _inputs()
    outputs, windows = [], []
    for write in (True, False):
        conv = inp["conv"].clone()
        win = torch.zeros(
            inp["n"], inp["t"], 3, inp["dim"], device="cuda", dtype=torch.bfloat16
        )
        outputs.append(
            causal_conv1d_update(
                inp["mixed"].view(inp["n"], inp["t"], -1).transpose(1, 2),
                conv.transpose(-1, -2),
                inp["w"],
                activation="silu",
                conv_state_indices=inp["physical"],
                intermediate_conv_window=win.transpose(-1, -2),
                intermediate_state_indices=inp["scratch"],
                write_conv_state=write,
            )
        )
        windows.append(win)
        assert torch.equal(conv, inp["conv"]) is (not write)
    assert torch.equal(outputs[0], outputs[1])
    assert torch.equal(windows[0], windows[1])


def test_replay_metadata_keeps_logical_ring_ids_and_padding():
    from sglang.kernels.ops.mamba.mamba_state_indices_triton import (
        fused_replay_state_indices,
    )

    mapping = torch.tensor([0, 2, 1], dtype=torch.int32, device="cuda")
    v2p = torch.tensor([0, 7, 6], dtype=torch.int64, device="cuda")
    req = torch.tensor([1, 2, 1], dtype=torch.int64, device="cuda")
    physical = torch.full((4,), 99, dtype=torch.int32, device="cuda")
    logical = physical.clone()
    destination = physical.clone()
    write_map = torch.tensor([0, 8, 9], dtype=torch.int64, device="cuda")
    fused_replay_state_indices(
        req_pool_indices=req,
        mamba_index_mapping=mapping,
        out_state_indices=physical,
        valid_bs=2,
        total_bs=3,
        v2p=v2p,
        out_ring_indices=logical,
        out_write_indices=destination,
        write_map=write_map,
    )
    assert physical.tolist() == [6, 7, -1, 99]
    assert logical.tolist() == [2, 1, -1, 99]
    assert destination.tolist() == [9, 8, -1, 99]
    assert req.tolist() == [1, 2, 0]
