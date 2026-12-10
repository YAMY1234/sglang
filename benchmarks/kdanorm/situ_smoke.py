"""One-process off/on SiTU+MXFP8 served-entry smoke and dispatch checks."""
import os
import json


def run_smoke(torch, device="cuda", emit=None):
    import sglang.kernels.ops.activation.kimi_k3_situ_and_mul as mod
    env = "SGLANG_R1210_KDANORM_SITU"
    old_env = os.environ.get(env)
    original = mod._jit_situ_and_mul_mxfp8_module
    launches = []
    def recorded(vec, block=256):
        launches.append((vec, block))
        return original(vec, block)
    records = []
    mod._jit_situ_and_mul_mxfp8_module = recorded
    try:
        for tokens, stride, expected in ((16384, 12288, 128), (129, 12288, 256), (512, 12304, 256)):
            torch.manual_seed(121051 + tokens)
            storage = torch.randn((tokens, stride), dtype=torch.bfloat16, device=device)
            x = storage[:, :12288]
            x[0,:4] = 0
            os.environ[env] = "0"
            reference = mod.situ_and_mul_mxfp8(x, 4.0, 25.0)
            os.environ[env] = "1"
            actual = mod.situ_and_mul_mxfp8(x, 4.0, 25.0)
            torch.cuda.synchronize()
            mismatches = [int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item()) for a,b in zip(actual,reference)]
            dispatch_ok = launches[-2:] == [(16,256), (16,expected)]
            record = dict(tokens=tokens, stride=stride, off_on_launches=launches[-2:], q_mismatch=mismatches[0],
                          scale_mismatch=mismatches[1], dispatch_ok=dispatch_ok, passed=dispatch_ok and not any(mismatches))
            records.append(record)
            if emit: emit(record)
    finally:
        mod._jit_situ_and_mul_mxfp8_module = original
        if old_env is None: os.environ.pop(env,None)
        else: os.environ[env] = old_env
    return records


def main():
    import torch
    torch.set_num_threads(4)
    rows=run_smoke(torch, emit=lambda d: print(json.dumps(dict(kind="situ_smoke", **d)), flush=True))
    passed=all(r["passed"] for r in rows)
    print(json.dumps(dict(kind="done", passed=passed, checks=len(rows))), flush=True)
    raise SystemExit(0 if passed else 1)

if __name__ == "__main__": main()
