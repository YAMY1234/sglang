"""Row-parallel linear of a sequence-parallel pass by moving its input, not its partials.

Each rank holds every token's input for its own K block (the attention output of its
heads) and owns a contiguous slice of the output rows. Instead of a full-width partial
per rank and a reduce-scatter, each rank quantizes its input to MXFP8 once, the peers
pull the rows they own by copy engine, and each rank runs one MXFP8 GEMM on the full K.

Per call, rank r:
  1. one Triton pass writes its own rows into column block r of its GEMM input and the
     other rows into a symmetric source buffer (two, alternating), with the 128x4 scale
     swizzle of ``mxfp8_quantize(..., is_sf_swizzled_layout=True)``;
  2. after each peer's shard, sets its flag slot on that peer to 1 (cuStreamWriteValue32,
     which fences the stream's earlier writes);
  3. one copy stream per peer waits for that peer's slot (cuStreamWaitValue32 EQ 1),
     clears it and pulls the block (cuMemcpy2DAsync into column block p);
  4. the main stream waits for the pulls and runs ``mm_mxfp8`` on [rows, world * K].
Source buffers and flag slots alternate with the call's parity. A producer sets a
slot and rewrites a buffer again two calls later, after its own GEMM of the call in
between waited for every consumer's flag of that call, which each consumer sets after
its GEMM of this call, i.e. after it cleared the slot and its pull ended: no barrier,
and only constants are written, so a captured graph of an even number of calls replays.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_epilogue import ue8m0_scale

_workspaces = {}


@triton.jit
def _quant_place_kernel(
    X,
    Q,
    S,
    rows,
    ldq,
    g4: tl.constexpr,
    goff: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    BK: tl.constexpr,
):
    # [rows, K] BF16 -> E4M3 rows at Q (row stride ldq) and their UE8M0 scales in the
    # 128x4 swizzle of a matrix with g4 4-group blocks per 128 rows, from group goff.
    pid_r = tl.program_id(0)
    pid_k = tl.program_id(1)
    r = pid_r * BR + tl.arange(0, BR)
    c = pid_k * BK + tl.arange(0, BK)
    rmask = r < rows
    x = tl.load(X + r[:, None] * K + c[None, :], rmask[:, None], other=0.0)
    GP: tl.constexpr = BK // 32
    v = tl.reshape(x.to(tl.float32), (BR, GP, 32))
    amax = tl.max(tl.abs(v), 2)
    sf, inv = ue8m0_scale(amax)
    q = tl.minimum(tl.maximum(v * inv[:, :, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Q + r[:, None] * ldq + c[None, :], tl.reshape(q, (BR, BK)), rmask[:, None])
    g = goff + pid_k * GP + tl.arange(0, GP)
    lane = (r // 128) * (g4 * 512) + ((r % 32) * 4 + ((r // 32) % 4)) * 4
    off = lane[:, None] + (g // 4)[None, :] * 512 + (g % 4)[None, :]
    tl.store(S + off, sf.to(tl.uint8), rmask[:, None])


def _quant_place(x_shard, q, ldq, s, g4, goff, rows):
    k = x_shard.shape[1]
    br, bk = 32, 512
    _quant_place_kernel[(triton.cdiv(rows, br), k // bk)](
        x_shard, q, s, rows, ldq, g4=g4, goff=goff, K=k, BR=br, BK=bk, num_warps=4
    )


class HeadsToTokensWorkspace:
    """Symmetric source buffers (2, MXFP8 or BF16), per-peer flags, the local GEMM input
    and one copy stream per peer, for passes of up to `rows_cap` rows per rank."""

    def __init__(self, group, rows_cap: int, k: int, device, bf16: bool = False):
        import torch.distributed._symmetric_memory as symm_mem

        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.k = k
        self.rows_cap = -(-rows_cap // 128) * 128
        src_rows = self.world * self.rows_cap
        self.q_bytes = src_rows * k * (2 if bf16 else 1)
        self.slot = self.q_bytes + (0 if bf16 else src_rows * k // 32)
        self.src = symm_mem.empty((2 * self.slot,), dtype=torch.uint8, device=device)
        self.handle = symm_mem.rendezvous(self.src, group)
        self.flags = symm_mem.empty((2, self.world), dtype=torch.int32, device=device)
        self.flags.zero_()
        self.flag_handle = symm_mem.rendezvous(self.flags, group)
        self.src_ptrs = list(self.handle.buffer_ptrs)
        self.flag_ptrs = list(self.flag_handle.buffer_ptrs)
        self.dst_q = torch.empty(
            (self.rows_cap, self.world * k),
            dtype=torch.bfloat16 if bf16 else torch.float8_e4m3fn,
            device=device,
        )
        self.dst_s = None
        if not bf16:
            self.dst_s = torch.empty(
                (self.rows_cap * self.world * k // 32,),
                dtype=torch.uint8,
                device=device,
            )
        self.streams = [torch.cuda.Stream(device=device) for _ in range(self.world - 1)]
        self.calls = 0
        self.flag_handle.barrier(channel=0)


def heads_to_tokens_workspace(group, rows: int, k: int, device, bf16: bool = False):
    """The cached workspace; a collective when it is made or grows (boot time)."""
    key = (group, k, device, bf16)
    ws = _workspaces.get(key)
    if ws is None or rows > ws.rows_cap:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("heads-to-tokens workspace must exist before capture")
        if ws is not None:
            ws.flag_handle.barrier(channel=0)
            torch.cuda.current_stream().synchronize()
        ws = HeadsToTokensWorkspace(group, rows, k, device, bf16)
        _workspaces[key] = ws
    return ws


def _check(status, what):
    import cuda.bindings.driver as cuda

    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"heads-to-tokens {what} failed: {status}")


def _copy2d(cuda, stream, src, src_pitch, dst, dst_pitch, width, height):
    p = cuda.CUDA_MEMCPY2D()
    p.srcMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
    p.srcDevice = cuda.CUdeviceptr(src)
    p.srcPitch = src_pitch
    p.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
    p.dstDevice = cuda.CUdeviceptr(dst)
    p.dstPitch = dst_pitch
    p.WidthInBytes = width
    p.Height = height
    (status,) = cuda.cuMemcpy2DAsync(p, stream)
    _check(status, "peer copy")


def heads_to_tokens_matmul_mxfp8(
    x, weight, weight_scale, group, *, chunks: int = 1, pull_stream: str = "peer"
):
    """This rank's rows of sum_p x_p @ W[:, p-block].T, where `x` [world * rows, K]
    is this rank's K block of every token (shard s = rows [s * rows, (s + 1) * rows)),
    `weight` the full [N, world * K] E4M3 weight and `weight_scale` its swizzled UE8M0
    scales. Returns [rows, N] BF16. `pull_stream`: the pulls run on one side stream
    per peer ("peer"), one side stream ("one"), or the current stream ("main")."""
    import cuda.bindings.driver as cuda
    from flashinfer import mm_mxfp8

    t, k = x.shape
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if t % world or k % 128 or weight.shape[1] != world * k:
        raise ValueError("heads-to-tokens: x must be [world * rows, K], K % 128 == 0")
    rows = t // world
    rows_pad = -(-rows // 128) * 128
    ws = heads_to_tokens_workspace(group, rows, k, x.device)
    parity = ws.calls & 1
    ws.calls += 1
    slot = parity * ws.slot
    flag = 4 * parity * world
    main = torch.cuda.current_stream()
    start = torch.cuda.Event()
    start.record(main)
    src = ws.src[slot : slot + ws.q_bytes].view(torch.float8_e4m3fn)
    s_src = ws.src[slot + ws.q_bytes : slot + ws.slot]
    x = x.contiguous()
    main_h = cuda.CUstream(main.cuda_stream)
    # Peers' shards first, each flagged to its consumer as soon as it is written, so
    # the pulls start while the rest is quantized; this rank's own rows last.
    for step in range(1, world + 1):
        shard = (rank + step) % world
        xs = x[shard * rows : (shard + 1) * rows]
        if shard == rank:
            _quant_place(
                xs,
                ws.dst_q[:, rank * k :],
                world * k,
                ws.dst_s,
                world * k // 128,
                rank * k // 32,
                rows,
            )
            continue
        _quant_place(
            xs,
            src[shard * rows_pad * k :],
            k,
            s_src[shard * rows_pad // 32 * k :],
            k // 128,
            0,
            rows,
        )
        (status,) = cuda.cuStreamWriteValue32(
            main_h, cuda.CUdeviceptr(ws.flag_ptrs[shard] + flag + 4 * rank), 1, 0
        )
        _check(status, "flag write")
    g4 = k // 128 * 512
    bounds = [rows_pad * c // chunks // 128 * 128 for c in range(chunks + 1)]
    bounds[-1] = rows
    done = [[] for _ in range(chunks)]
    for step in range(1, world):
        peer = (rank + step) % world
        if pull_stream == "main":
            stream = main
        else:
            stream = ws.streams[0 if pull_stream == "one" else step - 1]
            stream.wait_event(start)
        h = cuda.CUstream(stream.cuda_stream)
        mine = cuda.CUdeviceptr(ws.flags.data_ptr() + flag + 4 * peer)
        (status,) = cuda.cuStreamWaitValue32(
            h, mine, 1, cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ
        )
        _check(status, "flag wait")
        (status,) = cuda.cuStreamWriteValue32(h, mine, 0, 0)
        _check(status, "flag clear")
        base = ws.src_ptrs[peer] + slot
        for c in range(chunks):
            r0, r1 = bounds[c], bounds[c + 1]
            if r1 <= r0:
                continue
            _copy2d(
                cuda,
                h,
                base + (rank * rows_pad + r0) * k,
                k,
                ws.dst_q.data_ptr() + r0 * world * k + peer * k,
                world * k,
                k,
                r1 - r0,
            )
            _copy2d(
                cuda,
                h,
                base + ws.q_bytes + (rank * rows_pad + r0) // 128 * g4,
                g4,
                ws.dst_s.data_ptr() + r0 // 128 * world * g4 + peer * g4,
                world * g4,
                g4,
                -(-(r1 - r0) // 128),
            )
            if stream is not main:
                ev = torch.cuda.Event()
                ev.record(stream)
                done[c].append(ev)
    out = x.new_empty((rows, weight.shape[0]))
    for c in range(chunks):
        r0, r1 = bounds[c], bounds[c + 1]
        if r1 <= r0:
            continue
        for ev in done[c]:
            main.wait_event(ev)
        mm_mxfp8(
            ws.dst_q[r0:r1],
            weight.t(),
            ws.dst_s[r0 // 128 * world * g4 : -(-r1 // 128) * world * g4],
            weight_scale,
            out=out[r0:r1],
            out_dtype=torch.bfloat16,
            use_8x4_sf_layout=False,
            backend="cutlass",
        )
    return out


def heads_to_tokens_matmul(x, weight, group):
    """`heads_to_tokens_matmul_mxfp8` on BF16: the peers pull BF16 rows and one GEMM on
    the full K sums every K block in FP32 before it rounds. `weight` is [N, world * K]."""
    import cuda.bindings.driver as cuda

    t, k = x.shape
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if t % world or weight.shape[1] != world * k:
        raise ValueError("heads-to-tokens: x must be [world * rows, K]")
    rows = t // world
    ws = heads_to_tokens_workspace(group, rows, k, x.device, bf16=True)
    parity = ws.calls & 1
    ws.calls += 1
    slot = parity * ws.slot
    flag = 4 * parity * world
    main = torch.cuda.current_stream()
    start = torch.cuda.Event()
    start.record(main)
    src = ws.src[slot : slot + ws.slot].view(torch.bfloat16)
    main_h = cuda.CUstream(main.cuda_stream)
    for step in range(1, world + 1):
        shard = (rank + step) % world
        xs = x[shard * rows : (shard + 1) * rows]
        if shard == rank:
            ws.dst_q[:rows, rank * k : (rank + 1) * k].copy_(xs)
            continue
        src[shard * rows * k : (shard + 1) * rows * k].view(rows, k).copy_(xs)
        (status,) = cuda.cuStreamWriteValue32(
            main_h, cuda.CUdeviceptr(ws.flag_ptrs[shard] + flag + 4 * rank), 1, 0
        )
        _check(status, "flag write")
    done = []
    for step in range(1, world):
        peer = (rank + step) % world
        stream = ws.streams[step - 1]
        stream.wait_event(start)
        h = cuda.CUstream(stream.cuda_stream)
        mine = cuda.CUdeviceptr(ws.flags.data_ptr() + flag + 4 * peer)
        (status,) = cuda.cuStreamWaitValue32(
            h, mine, 1, cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ
        )
        _check(status, "flag wait")
        (status,) = cuda.cuStreamWriteValue32(h, mine, 0, 0)
        _check(status, "flag clear")
        _copy2d(
            cuda,
            h,
            ws.src_ptrs[peer] + slot + rank * rows * k * 2,
            k * 2,
            ws.dst_q.data_ptr() + peer * k * 2,
            world * k * 2,
            k * 2,
            rows,
        )
        done.append(stream.record_event())
    for ev in done:
        main.wait_event(ev)
    return torch.nn.functional.linear(ws.dst_q[:rows], weight)
