# K3.1 C16 package v0.12d (wattn WATTNR301.20, 12-08 PST, Claude Code; RIG ONLY until gated) = v0.12c (2c5467d7) + the RARE counter
# hookup in _build, rare_counts / rare_copy_async / rare_text (mk_rarepy.py v2); sources without g_c16rare run as under v0.12c. v0.12c header follows.
# K3.1 C16 package v0.12c (wattn WATTNR325.1, 12-05 PST, Claude Code; VR200 internal; the served r4 form once kit/x2r4c passes) = v0.12b
# (05acac4d) with 3 code lines changed (REVIEW_C16X2R4_SYNC.md R1 as corrected by REVIEW_C16X2R4_SYNC_VERIFY.md V1): the ring4 line moves
# above the x2fence line; SGLANG_K31_DCP_C16_RING4=1 alone now builds x2fence 0 (4 slot sets, no fence; cflags '-DC16X2_FENCE=0 -DC16_RING=4',
# the same list as the x2r4g2 gate, so the same cubin name and bytes), SGLANG_K31_DCP_C16_X2_FENCE_FORM=1|2|3 still overrides it (rig A/B);
# the READY line says UNSOUND only for x2fence 0 under ring 2. r4 is COMPLIANT under standing ruling R2 by REVIEW_C16 E3 facts 1-4
# (LEAD 12-05 11:00:50). v0.12b header follows.
# K3.1 C16 package v0.12b (wattn WATTNR313.1, 12-05 PST, Claude Code; VR200 internal; RIG ONLY until gated) = v0.12 (87b3667f) with the
# default x2fence 1 (kernel v4b's default; apply_v4b.py). v0.12 header follows.
# K3.1 C16 package v0.12 (wattn WATTNR313.1, 12-05 PST, Claude Code; VR200 internal; RIG ONLY until gated). Python = v0.11 (61fa5850)
# + kernel v4 (apply_v4.py): the C16x2 E-PAIR-WAR fence is compiled in by default (LEAD 12-05 05:06:46). Words (not agreed; a fence
# has no protocol effect): SGLANG_K31_DCP_C16_X2_UNSOUND_NOFENCE=1 builds -DC16X2_FENCE=0 (PTX does not promise that form: rig only,
# never in a booked number); SGLANG_K31_DCP_C16_X2_FENCE_FORM=1|2|3 (rig A/B). SGLANG_K31_DCP_C16_RING4=1 (rig arm, agreed: every
# rank must address the same slot sets) builds -DC16_RING=4 and allocates 4 slot sets. The cubin name carries the flags. READY line
# adds 'x2fence <form>' and 'ring <2|4>'. Package v0.11 header follows.
# K3.1 C16 package v0.11 (wattn WATTNR303.2, 12-05 PST, Claude Code; VR200 internal; RIG ONLY until gated). Python = v0.10 (15b04550)
# + C16x2 fill: an x2 call launches min(rows, cap) CTAs; kernel v3 (apply_x2fill.py) runs the 2 cap - rows longest rows alone and pairs
# the rest as Form A. SGLANG_K31_DCP_C16_X2_HALF=1 keeps v0.10's ceil(rows / 2) grid (rig A/B); group-agreed (MIN) at init, since the
# grid sets the pair map. READY line adds 'x2grid fill|half'. Package v0.10 header follows.
# K3.1 C16 package v0.10 (wattn WATTNR303.1, 12-05 PST, Claude Code; VR200 internal; RIG ONLY until gated). Python = v0.9 (c013e047)
# + C16x2 Form A (opt-in SGLANG_K31_DCP_C16_X2=1, group-agreed at init; DESIGN_C16X2_1204.md eec102e0): a call of cap < rows <= 2 cap
# whose caller passes global_lens (merge_pushed does) runs ONE cooperative launch of ceil(rows / 2) CTAs; CTA i runs the row ranked i and
# then the row ranked rows - 1 - i by (global length bucket of 4,096 keys desc, index asc), ranked inside the kernel from global_lens
# (identical on the 4 DCP ranks; O(rows): bucket count, scan, member bitmaps), on hop slot i with epochs e0 + 1 then e0 + 2. Kernel k31_c16.cu = C16x2 (apply_c16x2.py on v30h8 8011f185): the v30h8 body as a
# device function of (data row, slot) plus two trailing arguments (glens, nrows); glens null = the v0.9 launch forms, row = slot. X2 takes
# precedence over SPLIT2 where both apply. Package v0.9 header follows.
# K3.1 C16 package v0.9 (wattn WATTNR290.2, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until gated). Python = v0.8 (1e57e51a)
# + C16S2 (opt-in SGLANG_K31_DCP_C16_SPLIT2=1, group-agreed at init): a call of cap < rows <= 2 cap runs as two launches of the same
# kernel on row halves (ceil(rows / 2), then the rest) into row views of one output pair. Kernel k31_c16.cu unchanged (8011f185). Slot
# reuse: each half's row r uses slot r and ep[r]; the second half's slots are a subset of the first's; per-slot epochs alternate parity
# per use, and a rank's next launch waits (griddepcontrol.wait) for its previous one, which needs every peer's words of that launch, so
# no rank is two uses of a slot ahead (same argument as consecutive layers). Package v0.8 header follows.
# K3.1 C16 package v0.8 (wattn WATTNR218.36, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until gated). Python = v0.7 (452ce3d8)
# with these header lines and one launch-form default changed: the size-2 cluster is now OFF unless SGLANG_K31_DCP_C16_CLUSTER=1 (v0.7:
# on unless =0). Reason (rig rph5, gpool rhea 20261204-140558-wattn-rph5-67de, M): in the C16 -> core chain at 80 / 88 / 96 / 104 rows, one
# CTA a row is 0.74 / 0.83 / 0.78 / 0.82 us a call faster than the cluster form on every rank, although C16 alone is 2.0-3.3 us slower
# (rph4: the cluster form's boundary to the core is +5.8 us at 88 rows). Kernel k31_c16.cu unchanged (8011f185). The v0.4 header line
# below that names =0 as the A/B knob and the cluster as the default is history: under v0.8, =1 is the A/B knob. Package v0.7 header follows.
# K3.1 C16 package v0.7 (wattn WATTNR218.30, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until gated). Python = v0.6 (fffa182f)
# with these header lines only. Kernel k31_c16.cu = C16 v30h8 (8011f185) = v26eL (4f28b44c) where the kernel checks once whether its row is
# lean (n > 32,768 local keys and n >= 2,048) and runs a copy of the body specialised for that row class (lean = lng = true, or
# lean = lng = false and one chunk), both inline (the lean body in the then-branch); the rare overflow paths (short walk emit, lean walk emit, lean fallback passes
# and step 4) run out of line. Statements are moved or constant-folded on the row class, not edited. Same launch, SMEM and
# arguments as v0.6. Rig c16x13 / c16x14 timed it under a 256 MB L2 flush. Package v0.6 header follows.
# K3.1 C16 package v0.6 (wattn WATTNR218.28, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until gated). Python = v0.5 (ce8c7c7e)
# with these header lines only. Kernel k31_c16.cu = C16 v26eL (4f28b44c) = v26e (bc507944) LEAN: after the init probe's exit (stop 6)
# the kernel clears every mode bit and the stamp pointer, so the rig-only paths (stops, stamps, legacy receive, MUTANTs, forced miss,
# ablation bits) are removed at compile time; the served call (mode 0, no stamps) computes the same thing. Rig c16x9: v26eL - v26e
# -1.10 (srt) / -0.80 (srv) us a call, exact on 11 cells. Same launch, SMEM and arguments as v0.5. Package v0.5 header follows.
# K3.1 C16 package v0.5 (wattn WATTNR218.25, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until gated). Python = v0.4 (f168c0b2)
# with these header lines only. Kernel k31_c16.cu = C16 v26e (bc507944) = v22e + v25e (ep[row] loaded at kernel start) + v26s (lean
# rows' post-stream select by a code bitmap + ranks) + v26e (the lean emit's block scan as a warp shuffle scan). Same launch, SMEM
# 231,136 B and arguments as v0.4; rig v26e - v22e -1.02 (srt) / -0.67 (srv) us a call (c16x5). Package v0.4 header follows.
# K3.1 C16 package v0.4 (wattn WATTNR218.22, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until gated). For midx R34 (ask 07:30:26).
# Kernel k31_c16.cu = C16 v22e (0e975a26, kit/c16b2: v0.10 + the pT stream bound + a size-2 cluster split of lean rows (leader + DSMEM
# helper) + the lean slots pre-walked between the hop's sends and its receive). Dynamic SMEM 231,136 B (one CTA an SM).
# Launch = the measured rig launch (kit/c16t22 / c16b2 cluster_launcher): grid rows x 2 with cluster dims (2, 1, 1) for calls whose rows
# fit the group's max active size-2 clusters (106 on VR200 at this SMEM, M), else one CTA a row (the same kernel's non-cluster path); PDL
# and the cooperative attribute on every launch (review R1; DESIGN_SELECT s98 E6). Never a non-cooperative fallback: a refused cluster
# probe falls back to the plain cooperative launch; a refused plain probe declines the word.
# Init (collective over the DCP group): plain cooperative probe (required), occupancy query + cluster cooperative probe, then ok / cluster
# size / max clusters agreed as the MIN over the group's CPU group, so every rank takes the same launch form on every call and all ranks
# decline together (review R3 at init). SGLANG_K31_DCP_C16_CLUSTER=0: one CTA a row on every call (rig A/B; the cluster is the default).
# READY line: 'K31 DCP C16 READY rank <r>: ..., cluster <2|1> (rows <= <max clusters>; <probe notes>)'. Package v0.3 header follows.
# K3.1 C16 package v0.3 (wattn WATTNR218.10, 12-04 PST, Claude Code): k31_c16.cu v0.10 (row class as a template parameter: short /
# mid rows with chunk 1 in SMEM / long rows), dynamic SMEM 208,960 B, per-object smem / max_local (rig A/B of kernel variants), span < 256
# declines (the staged page-table sizes assume span >= 256), and the cooperative knob renamed SGLANG_K31_DCP_C16_UNSOUND_NOCOOP (C16
# review R1: the non-cooperative form is not promised by the CUDA model; rig only). Package v0.2 header follows.
# K3.1 C16: one-kernel exact DCP4 top-k of BF16 index logits (wattn WATTNR218.8, 12-03 PST, Claude Code; K3.1 campaign, VR200 internal;
# RIG ONLY until gated). Default off: SGLANG_K31_DCP_C16=1 makes DcpTopKMerge.merge_pushed run k31_c16.cu (C16 v0.9s, package v0.2:
# v0.6 compaction + v0.7 shift slot math + a -1 fill of out_slots + an in-kernel long-row path for rows over 32,768 local keys; wattn
# WATTNR218.9) instead of the push top-k + merge pair, for calls that fit (see C16.try_select); every other call keeps the served pair. Value-exact top-k (every key above the k-th score, the right count equal to it); WHICH equal keys enter is not fixed (rules file
# rule 7: serving runs the fastest correct top-k). Rigs that compare outputs bitwise keep it off.
# Sync: one cross-GPU Lamport hop (tagged 64-bit words, epoch parity double buffer, 20 s trap); audit DESIGN_SELECT_1202.md s78.
# Launch: PDL (programmatic stream serialization) + cooperative (all CTAs of a call co-resident; s78 E7); the cooperative attribute is
# tried once at init and refused -> the word declines (logged), never a silent non-cooperative launch.
# Group agreement: every condition that decides engage vs decline is the same on all DCP ranks (rows, dtype, page-table width, page
# size); per-rank layout faults (alignment) raise instead of declining, so no rank can take the other path alone.
import ctypes
import hashlib
import os
import subprocess

import torch

KTOP, NRK, CAP = 2048, 4, 2048
SLOT64 = 2 + CAP
MAX_LOCAL = 1 << 20                     # local keys a row (v0.9s: rows over 32,768 run the kernel's chunked long-row path; served
                                        # context_len 1,048,576 / 4 ranks = 262,144 plus page slack stays under it)
SMEM = (32768 + 2048 + 520) * 4 + 4 * (48 + 17920 + 4480)  # v0.4: 231,136 B = v0.10's histogram / list / page-table words + the lean
                                        # rows' words (48 lean words, CAPE 17,920 entries, CAPE chunk bytes / 4) of k31_c16.cu v22e
NCL = 2                                 # v0.4: cluster size of the lean-row split (leader + helper)
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "k31_c16.cu")


def _drv():
    from cuda.bindings import driver as cu
    return cu


def _check(res, what):
    err = res[0] if isinstance(res, tuple) else res
    cu = _drv()
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"K31 C16 {what}: {err}")
    return res[1] if isinstance(res, tuple) and len(res) == 2 else res


class C16:
    @classmethod
    def create(cls, group, topk: int, page_size_hint: int = 0):
        """Collective over the DCP group (all ranks call it). None (logged) when the form does not apply."""
        from sglang.srt.utils import print_info_once

        why = None
        if group.world_size != NRK:
            why = f"DCP size {group.world_size} (C16 is DCP4 only)"
        elif topk != KTOP:
            why = f"top-k {topk} (C16 is top-2048 only)"
        if why:
            print_info_once(f"K31 DCP C16 DECLINED at init: {why}")
            return None
        obj = cls(group)
        return obj if obj.ok else None

    def __init__(self, group):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem
        from sglang.srt.utils import print_info_once

        self.rank = group.rank_in_group
        dev = group.device
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        self.cap = self.nsm  # rows a call: one co-resident CTA a row (a cluster call: two CTAs a row, rows <= max active clusters)
        self.x2nofence = os.environ.get("SGLANG_K31_DCP_C16_X2_UNSOUND_NOFENCE", "0") == "1"  # v0.12: UNSOUND rig form only
        _ff = os.environ.get("SGLANG_K31_DCP_C16_X2_FENCE_FORM", "")  # v0.12: rig A/B of the compliant forms (v0.12b default: the kernel's 1)
        self.ring4 = os.environ.get("SGLANG_K31_DCP_C16_RING4", "0") == "1"  # v0.12 rig arm r4 (agreed below)
        self.x2fence = 0 if (self.x2nofence or (self.ring4 and _ff not in ("1", "2", "3"))) else (int(_ff) if _ff in ("1", "2", "3") else 1)
        self.cflags = ([] if self.x2fence == 1 else [f"-DC16X2_FENCE={self.x2fence}"]) + (["-DC16_RING=4"] if self.ring4 else [])
        self.fn = self._build(dev)
        words = (4 if self.ring4 else 2) * self.cap * NRK * SLOT64
        self.buf = symm_mem.empty(words, dtype=torch.int64, device=dev)
        self.buf.zero_()
        torch.cuda.synchronize(dev)
        dist.barrier(group=group.cpu_group)
        hdl = symm_mem.rendezvous(self.buf, group.device_group.group_name)
        self.peers = torch.tensor(list(hdl.buffer_ptrs), dtype=torch.int64, device=dev)
        self.ep = torch.zeros(self.cap, dtype=torch.int32, device=dev)
        self.dbg = torch.zeros((self.cap, 8), dtype=torch.int32, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group.cpu_group)
        self.coop = os.environ.get("SGLANG_K31_DCP_C16_UNSOUND_NOCOOP", "0") != "1"  # R1: default cooperative; 1 = rig-only unsound form
        self.split2 = os.environ.get("SGLANG_K31_DCP_C16_SPLIT2", "0") == "1"  # v0.9 C16S2 (opt-in; agreed below)
        self.split2_calls = 0
        self.x2 = os.environ.get("SGLANG_K31_DCP_C16_X2", "0") == "1"  # v0.10 C16x2 Form A (opt-in; agreed below)
        self.x2_calls = 0
        self.x2half = os.environ.get("SGLANG_K31_DCP_C16_X2_HALF", "0") == "1"  # v0.11: 1 = v0.10's ceil(rows / 2) grid (agreed below)
        self.max_local = MAX_LOCAL  # v0.3: per object (rigs A/B kernel variants with their own bounds)
        self._declined = set()
        self.ncl, self.maxcl, self.cl_note = 1, 0, []  # v0.4: launch form, set by _probe and agreed below
        ok = self._probe(dev)
        # v0.4: one launch form for the whole group (MIN over ranks); every rank reaches this collective, whatever its probes gave
        agree = torch.tensor([int(ok), self.ncl, self.maxcl, int(self.split2), int(self.x2), int(self.x2half), int(self.ring4), -int(self.ring4)], dtype=torch.int64)
        dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=group.cpu_group)
        self.ok = bool(int(agree[0]))
        if int(agree[1]) != self.ncl:
            self.cl_note.append(f"group cluster {int(agree[1])} (this rank {self.ncl})")
        self.ncl = int(agree[1])
        self.maxcl = int(agree[2]) if self.ncl > 1 else 0
        if int(agree[3]) != int(self.split2):
            self.cl_note.append(f"group split2 {int(agree[3])} (this rank {int(self.split2)})")
        self.split2 = bool(int(agree[3]))
        if int(agree[4]) != int(self.x2):
            self.cl_note.append(f"group x2 {int(agree[4])} (this rank {int(self.x2)})")
        self.x2 = bool(int(agree[4]))
        if int(agree[5]) != int(self.x2half):
            self.cl_note.append(f"group x2half {int(agree[5])} (this rank {int(self.x2half)})")
        self.x2half = bool(int(agree[5]))
        if int(agree[6]) != -int(agree[7]):  # v0.12: ring disagreement (MIN != MAX): every rank declines (slot addresses would differ)
            self.cl_note.append(f"group ring disagrees (this rank {4 if self.ring4 else 2})")
            self.ok = False
        if not self.ok:
            print_info_once(f"K31 DCP C16 DECLINED at init rank {self.rank}: a probe launch failed on {'this rank' if not ok else 'a peer rank'} ({'; '.join(self.cl_note)})")
            return
        print_info_once(f"K31 DCP C16 READY rank {self.rank}: rows <= {self.cap}, BF16, local keys <= {self.max_local}, smem {self.smem}, src {self.src_tag}, cooperative {int(self.coop)}, cluster {self.ncl} (rows <= {self.maxcl}; {'; '.join(self.cl_note)}), split2 {int(self.split2)}, x2 {int(self.x2)} (rows <= {self.lim}), x2grid {'half' if self.x2half else 'fill'}, x2fence {self.x2fence}{' UNSOUND' if self.x2fence == 0 and not self.ring4 else ''}, ring {4 if self.ring4 else 2}")

    @property
    def lim(self):
        return 2 * self.cap if (self.split2 or self.x2) else self.cap  # x2 also needs the caller's global_lens (try_select)

    def _build(self, dev):
        cu = _drv()
        src = open(_SRC, "rb").read()
        tag = hashlib.md5(src).hexdigest()[:12]
        self.src_tag, self.smem = tag[:8], SMEM  # v0.3: per object (module globals read once, here)
        cdir = os.environ.get("SGLANG_K31_C16_CACHE", os.path.join(os.environ.get("SGLANG_CACHE_DIR", os.path.expanduser("~/.cache")), "k31_c16"))
        os.makedirs(cdir, exist_ok=True)
        ftag = ("_" + hashlib.md5(" ".join(self.cflags).encode()).hexdigest()[:6]) if self.cflags else ""  # v0.12: flags in the name
        cub = os.path.join(cdir, f"k31_c16_{tag}{ftag}_sm100f.cubin")
        if not os.path.exists(cub):
            nvcc = "/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else "nvcc"
            tmp = f"{cub}.{os.getpid()}.tmp"
            r = subprocess.run([nvcc, _SRC, "--cubin", "--gpu-architecture=sm_100f", "-O3", *self.cflags, "-o", tmp], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("K31 C16 nvcc failed: " + r.stderr[-1500:])
            os.replace(tmp, cub)
        torch.cuda.current_device()  # a current context
        data = open(cub, "rb").read()
        mod = _check(cu.cuModuleLoadData(data), "cuModuleLoadData")
        fn = _check(cu.cuModuleGetFunction(mod, b"c16s_select"), "cuModuleGetFunction")
        _check(cu.cuFuncSetAttribute(fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem), "smem attribute")
        self._mod = mod
        self.rare = None  # v0.12d RARE (wattn WATTNR301.20): g_c16rare of mk_rare.py sources (rare-path rows by path); None for other sources
        r = cu.cuModuleGetGlobal(mod, b"g_c16rare")
        if r[0] == cu.CUresult.CUDA_SUCCESS:
            from sglang.srt.utils import print_info_once

            self.rare = r[1]
            self._rare_host = torch.zeros(8, dtype=torch.int64).pin_memory()  # the 8 uint32 counters land in the first 32 bytes
            self._rare_reported = [0] * 6
            print_info_once(f"K31 DCP C16 RARE src {tag[:8]}: rare-path row counters on (read on the DSA DCP top-k merge line)")
        return fn

    def rare_counts(self):
        """v0.12d RARE: this object's 8 g_c16rare counters (rows by path), or None. Synchronous: rigs and tests only."""
        if self.rare is None:
            return None
        cu = _drv()
        buf = (ctypes.c_uint32 * 8)()
        torch.cuda.synchronize()
        _check(cu.cuMemcpyDtoH(ctypes.addressof(buf), self.rare, 32), "rare read")
        return [int(v) for v in buf]

    def rare_copy_async(self):
        """v0.12d RARE: enqueue the counters' copy to pinned host memory on the current stream (the caller records an event after it)."""
        if self.rare is not None:
            cu = _drv()
            _check(cu.cuMemcpyDtoHAsync(self._rare_host.data_ptr(), self.rare, 32, cu.CUstream(torch.cuda.current_stream().cuda_stream)), "rare copy")

    def rare_text(self):
        """v0.12d RARE: rows by path since the previous text, from the last completed copy (no sync); '' without counters."""
        if self.rare is None:
            return ""
        b = self._rare_host.numpy().view("<u4")
        now = [int(v) for v in b[:6]]
        d = [x - y for x, y in zip(now, self._rare_reported)]
        self._rare_reported = now
        return ("; C16 rare rows (F3e, miss recompute, overflow, group pass, group miss, short walk) " + " ".join(f"+{v}" for v in d)
                + " (totals " + " ".join(str(v) for v in now) + ")")

    def _probe(self, dev):
        """Rows-1 launches in stop mode 6 (zero fill and row load only; no hop, no epoch change; a cluster helper exits at once): the plain
        cooperative launch (required), then the cluster launch (cooperative + cluster dims) when the occupancy query places clusters."""
        z = torch.zeros(64, dtype=torch.int32, device=dev)
        x = torch.zeros(64, dtype=torch.bfloat16, device=dev)
        I = ctypes.c_int
        args = [x.data_ptr(), I(64), z.data_ptr(), I(self.rank), self.peers.data_ptr(), self.buf.data_ptr(), I(self.cap), self.ep.data_ptr(),
                z.data_ptr(), I(1), I(256), z.data_ptr(), z.data_ptr(), z.data_ptr(), self.dbg.data_ptr(), I(6), ctypes.c_void_p(0),
                ctypes.c_void_p(0), I(1)]  # v0.10: glens null, nrows
        stream = torch.cuda.current_stream(dev).cuda_stream
        try:
            self._launch_cl(1, args, stream, 1)
            torch.cuda.synchronize(dev)
        except RuntimeError as e:
            self.cl_note.append(f"plain probe failed: {e}"[:200])
            return False
        if os.environ.get("SGLANG_K31_DCP_C16_CLUSTER", "0") != "1":  # v0.8: off by default; =1 turns the size-2 cluster on (A/B)
            self.cl_note.append("cluster off (v0.8 default; SGLANG_K31_DCP_C16_CLUSTER=1 turns it on)")
            return True
        cu = _drv()
        r = cu.cuOccupancyMaxActiveClusters(self.fn, self._cfg(1, stream, NCL, False))
        mx = int(r[1]) if r[0] == cu.CUresult.CUDA_SUCCESS else 0
        if mx < 1:
            self.cl_note.append(f"max active clusters {mx} ({r[0]})")
            return True
        try:
            self._launch_cl(1, args, stream, NCL)
            torch.cuda.synchronize(dev)
        except RuntimeError as e:
            self.cl_note.append(f"cluster probe failed: {e}"[:200])
            return True
        self.ncl, self.maxcl = NCL, min(mx, self.cap)
        self.cl_note.append(f"max active clusters {mx}, cluster probe cooperative {int(self.coop)} ok")
        return True

    def _cfg(self, rows, stream, cl, coop):
        cu = _drv()
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = rows * cl, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 1024, 1, 1
        cfg.sharedMemBytes = self.smem
        cfg.hStream = cu.CUstream(stream)
        a1 = cu.CUlaunchAttribute()
        a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a1.value.programmaticStreamSerializationAllowed = 1
        attrs = [a1]
        if coop:
            a2 = cu.CUlaunchAttribute()
            a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            a2.value.cooperative = 1
            attrs.append(a2)
        if cl > 1:
            a3 = cu.CUlaunchAttribute()
            a3.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            a3.value.clusterDim.x = cl
            a3.value.clusterDim.y = 1
            a3.value.clusterDim.z = 1
            attrs.append(a3)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        return cfg

    def _launch_cl(self, rows, args, stream, cl):
        cu = _drv()
        holders = [a if isinstance(a, (ctypes.c_void_p, ctypes.c_int)) else ctypes.c_void_p(a) for a in args]
        addrs = (ctypes.c_void_p * len(holders))(*[ctypes.addressof(h) for h in holders])
        _check(cu.cuLaunchKernelEx(self._cfg(rows, stream, cl, self.coop), self.fn, ctypes.addressof(addrs), 0), "cuLaunchKernelEx")

    def _launch(self, rows, args, stream):
        """v0.4: the group-agreed form: a size-2 cluster a row when rows <= the agreed max active clusters, else one CTA a row."""
        self._launch_cl(rows, args, stream, self.ncl if (self.ncl > 1 and rows <= self.maxcl) else 1)

    def try_select(self, logits, local_lens, page_table, out, span, global_lens=None):
        """(local, lengths) after one C16 launch, or None when the call does not fit (the caller runs the served pair). The decision
        reads only group-agreed values: rows, dtype, page-table width x span / NRK (the local key bound)."""
        from sglang.srt.utils import print_info_once

        rows = out.shape[0]
        bound = page_table.shape[1] * span // NRK
        x2 = self.x2 and global_lens is not None and rows > self.cap  # v0.10: group-agreed (word, caller path, rows)
        lim = 2 * self.cap if (self.split2 or (self.x2 and global_lens is not None)) else self.cap
        why = None
        if rows < 1 or rows > lim:
            why = f"rows {rows} (cap {self.cap}, split2 {int(self.split2)}, x2 {int(self.x2)}, global_lens {int(global_lens is not None)})"
        elif logits.dtype != torch.bfloat16:
            why = f"dtype {logits.dtype}"
        elif bound > self.max_local:
            why = f"local key bound {bound} (page-table width {page_table.shape[1]} x span {span} / 4) over {self.max_local}"
        elif span < 256:
            why = f"span {span} (the kernel stages page tables sized for span >= 256)"
        elif out.shape[1] != KTOP:
            why = f"top-k width {out.shape[1]}"
        if why:
            if why not in self._declined:
                self._declined.add(why)
                print_info_once(f"K31 DCP C16 DECLINED rank {self.rank}: {why}; the served pair runs")
            return None
        # per-rank layout: raise (never a one-rank decline: the peers would wait on this rank's words)
        if not (logits.stride(1) == 1 and logits.stride(0) % 8 == 0 and logits.data_ptr() % 16 == 0):
            raise RuntimeError(f"K31 C16: logits layout stride {tuple(logits.stride())} ptr {logits.data_ptr() % 16}")
        if not (page_table.dtype == torch.int32 and page_table.stride(1) == 1 and local_lens.dtype == torch.int32 and local_lens.is_contiguous()
                and out.dtype == torch.int32 and out.is_contiguous()):
            raise RuntimeError("K31 C16: page table / lens / out layout")
        local = torch.empty_like(out)
        lengths = torch.empty(rows, dtype=torch.int32, device=out.device)
        I = ctypes.c_int
        stream = torch.cuda.current_stream().cuda_stream
        if x2:  # v0.10 C16x2 Form A: one launch, ceil(rows / 2) CTAs, two rows a CTA (no cluster: rows > cap >= max clusters)
            if global_lens.numel() < rows or global_lens.dim() != 1:
                raise RuntimeError(f"K31 C16: global_lens shape {tuple(global_lens.shape)} for {rows} rows")
            gl = global_lens if (global_lens.dtype == torch.int32 and global_lens.is_contiguous()) else global_lens.to(torch.int32).contiguous()
            args = [logits.data_ptr(), I(int(logits.stride(0))), local_lens.data_ptr(), I(self.rank), self.peers.data_ptr(),
                    self.buf.data_ptr(), I(self.cap), self.ep.data_ptr(), page_table.data_ptr(), I(int(page_table.stride(0))),
                    I(int(span)), out.data_ptr(), local.data_ptr(), lengths.data_ptr(), self.dbg.data_ptr(), I(0), ctypes.c_void_p(0),
                    ctypes.c_void_p(gl.data_ptr()), I(rows)]
            self._launch_cl((rows + 1) // 2 if self.x2half else min(rows, self.cap), args, stream, 1)  # v0.11 fill grid (kernel v3)
            self.x2_calls += 1
            return local, lengths
        n1 = rows if rows <= self.cap else (rows + 1) // 2  # v0.9 C16S2: halves; every row of a call keeps its own view offset
        for lo, hi in ((0, n1), (n1, rows)):
            if hi <= lo:
                continue
            args = [logits[lo:hi].data_ptr(), I(int(logits.stride(0))), local_lens[lo:hi].data_ptr(), I(self.rank), self.peers.data_ptr(),
                    self.buf.data_ptr(), I(self.cap), self.ep.data_ptr(), page_table[lo:hi].data_ptr(), I(int(page_table.stride(0))),
                    I(int(span)), out[lo:hi].data_ptr(), local[lo:hi].data_ptr(), lengths[lo:hi].data_ptr(), self.dbg.data_ptr(), I(0),
                    ctypes.c_void_p(0), ctypes.c_void_p(0), I(hi - lo)]  # v0.10: glens null (one CTA a row, row = slot)
            self._launch(hi - lo, args, stream)
        self.split2_calls += int(n1 < rows)
        return local, lengths
