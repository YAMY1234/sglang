"""Q10B1 CPU compile check of the SDS kernels (no GPU): triton.compile for a Blackwell target (sm_100a; the local
ptxas 12.9 has no sm_107) of every constexpr form the server and the rig launch. Catches the type and lowering
errors the interpreter cannot see (inline PTX, libdevice, uint64 hash state across runtime branches).

usage: python sds_aot.py SGLANG_PYTHON_DIR [CAP]
"""

import importlib.util
import os
import sys
import types

assert os.environ.get("TRITON_INTERPRET", "0") != "1"
SRC = sys.argv[1]
CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 100

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402


def _pkg(name):
    m = types.ModuleType(name)
    m.__path__ = []
    sys.modules[name] = m


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


for p in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.sampling", "sglang.srt",
          "sglang.srt.speculative", "sglang.srt.utils"):
    _pkg(p)
common = types.ModuleType("sglang.srt.utils.common")
common.print_info_once = print
sys.modules["sglang.srt.utils.common"] = common
environ = types.ModuleType("sglang.srt.environ")


class _E:
    def get(self):
        return False


environ.envs = types.SimpleNamespace(
    SGLANG_PERFLL_VERIFY_MC_GATHER=_E(), SGLANG_PERFLL_VERIFY_KEY_SPLIT=_E(), SGLANG_PERFLL_VERIFY_LL_KEYS=_E()
)
sys.modules["sglang.srt.environ"] = environ
_load("sglang.kernels.ops.sampling.murmur_hash", f"{SRC}/sglang/kernels/ops/sampling/murmur_hash.py")
sv = _load("sglang.srt.speculative.sharded_verify", f"{SRC}/sglang/srt/speculative/sharded_verify.py")
sds = _load("sglang.srt.speculative.q10_sds", f"{SRC}/sglang/srt/speculative/q10_sds.py")

target = GPUTarget("cuda", CAP, 32)
fails = 0
n = 0


def sig_ll(dt):
    s = {
        "logits_ptr": f"*{dt}", "stride_row": "i32", "start": "i32", "valid": "i32", "vocab_size": "i32", "span": "i32",
        "rs": "i32", "topk_ptr": "*i32", "temp_ptr": "*fp32", "temp_stride": "i32", "seed_ptr": "*i64",
        "hpos_ptr": "*i64", "col_off": "i32", "base_lo": "i32", "base_hi": "i32", "mc_addr": "i64", "uc_addr": "i64",
        "epoch_ptr": "*i32", "tokens_ptr": "*i64", "qx_ptr": "*fp32", "logz_ptr": "*fp32",
    }
    for k in ("KEY_FLOOR", "BLOCK", "NAN_MODE", "RANK", "WORLD", "MAXN", "BLOCK_N", "RMAX", "LANES", "SPIN_LIMIT",
              "SALT", "SEEDED", "HPOS_ADD", "IO", "POLL", "POLLER_LAST", "ACC", "EMU"):
        s[k] = "constexpr"
    return s


for dt in ("bf16", "fp32"):
    for io in (0, 1):
        for nan_mode in (1, 2):
            for seeded in (False, True):
                for block, emu in ((256, 0), (512, 0), (1024, 0), (2048, 0), (512, 1), (2048, 1)):
                    if block != 2048 and (seeded or dt != "bf16"):
                        continue
                    if emu and io != 1:  # EMU (all ranks in one grid) is the 1-GPU rig form, IO=1 only
                        continue
                    cx = dict(KEY_FLOOR=sv._KEY_FLOOR, BLOCK=block, NAN_MODE=nan_mode, RANK=1, WORLD=4,
                              MAXN=sds._MAXN, BLOCK_N=sds._MAXN, RMAX=sds._RMAX, LANES=sds._WARPS * 32,
                              SPIN_LIMIT=sds._SPIN_LIMIT, SALT=sds._SALT, SEEDED=seeded,
                              HPOS_ADD=0 if nan_mode == 2 else 1, IO=io, POLL=True, POLLER_LAST=False, ACC=True,
                              EMU=bool(emu))
                    tag = f"_sds_ll_kernel dt={dt} io={io} nan={nan_mode} seeded={seeded} block={block} emu={emu}"
                    n += 1
                    try:
                        k = triton.compile(triton.compiler.ASTSource(sds._sds_ll_kernel, sig_ll(dt), cx),
                                           target=target, options={"num_warps": sds._WARPS})
                        print("PASS", tag, "regs", k.n_regs if hasattr(k, "n_regs") else "-",
                              "spills", getattr(k, "n_spills", "-"), "ptx_lines", k.asm["ptx"].count("\n"), flush=True)
                    except Exception as e:
                        fails += 1
                        print("FAIL", tag, type(e).__name__, str(e)[:1500], flush=True)
for dt in ("bf16", "fp32"):
    sig = {"logits_ptr": f"*{dt}", "stride_row": "i32", "temp_ptr": "*fp32", "temp_stride": "i32", "logz_ptr": "*fp32",
           "out_ptr": "*fp32", "out_stride": "i32", "V": "i32", "BLOCK": "constexpr", "ACC": "constexpr"}
    n += 1
    try:
        triton.compile(triton.compiler.ASTSource(sds._sds_q_kernel, sig, {"BLOCK": 4096, "ACC": True}), target=target,
                       options={"num_warps": 8})
        print("PASS _sds_q_kernel", dt, flush=True)
    except Exception as e:
        fails += 1
        print("FAIL _sds_q_kernel", dt, type(e).__name__, str(e)[:1500], flush=True)
print(f"SDS_AOT_DONE target=cuda:{CAP} kernels={n} fails={fails}")
sys.exit(1 if fails else 0)
