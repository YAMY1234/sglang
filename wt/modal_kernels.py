"""Kernel microbenchmarks (kernel_bench.py) for Qwen3.8-27B on one H100, in the same SGLang image as modal_bench.py.

    cd wt
    modal run modal_kernels.py --check                    # CPU only: every import / entry point / kwarg kernel_bench uses
    modal run modal_kernels.py --label k1                 # GPU (H100!): all sections
    modal run modal_kernels.py --label k1q --quick        # fewer M / T / ctx points
    modal run modal_kernels.py --label k1g --sections gemm

Writes /results/kernels/<label>.json on the results volume and ../results/raw/kernels-<label>.json locally, and
prints a summary table.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import modal

import kernel_bench

WT_NAME = os.environ.get("WT_NAME", "wt-yangmin")
# Same tag as modal_bench.IMAGES["main"]. Duplicated rather than imported: modal_bench.py is edited concurrently and
# is not mounted in this container (it would also drag in its workload modules).
IMAGE_TAG = "lmsysorg/sglang:nightly-dev-20261204-9c511c63"  # sglang main @ 9c511c63
FP8_CKPT = "/models/Qwen/Qwen3.8-27B-FP8"

models = modal.Volume.from_name(f"{WT_NAME}-models", create_if_missing=True)
results = modal.Volume.from_name(f"{WT_NAME}-results", create_if_missing=True)
app = modal.App(f"{WT_NAME}-kernels")

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("kernel_bench")
)
_HERE = os.path.dirname(os.path.abspath(__file__))


def _free_path(path: str) -> str:
    """Never overwrite an earlier result: add a timestamp if the name is taken."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    return f"{root}-{time.strftime('%Y%m%d-%H%M%S')}{ext}"


# "H100!" pins the GPU type: plain "H100" lets Modal upgrade the request to an H200.
@app.function(image=image, gpu="H100!", volumes={"/results": results}, timeout=3 * 3600, memory=65536, cpu=8)
def run_kernels(label: str, sections: str = "gemm,gdn,attn,mem", quick: bool = False) -> dict:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print(f"[{label}] gpu={gpu}", flush=True)
    if "H100" not in gpu:  # never benchmark on a substituted GPU
        raise RuntimeError(f"expected an H100, got {gpu!r}")
    res = kernel_bench.run_all(f"/tmp/kernels-{label}.json", [s for s in sections.split(",") if s], quick)
    res.update(label=label, gpu=gpu)
    os.makedirs("/results/kernels", exist_ok=True)
    dst = _free_path(f"/results/kernels/{label}.json")
    with open(dst, "w") as fh:
        json.dump(res, fh)
    results.commit()
    res["volume_path"] = dst
    return res


@app.function(image=image, volumes={"/models": models}, cpu=2, memory=8192, timeout=900)
def check_cpu() -> str:
    """No GPU: import every kernel entry point kernel_bench calls and check the keyword arguments it passes; read
    the FP8 checkpoint's quantization config to confirm which projections are FP8."""
    r = subprocess.run(["python3", "-m", "kernel_bench", "--check"], capture_output=True, text=True,
                       cwd=os.path.dirname(kernel_bench.__file__))
    lines = [r.stdout, r.stderr[-3000:] if r.returncode else ""]
    import shutil
    import sys

    # run_all spawns sections with sys.executable; it must be the interpreter that has sglang
    probe = subprocess.run([sys.executable, "-c", "import sglang, torch; print(sglang.__file__)"],
                           capture_output=True, text=True)
    lines.append(f"sys.executable={sys.executable} which(python3)={shutil.which('python3')} "
                 f"sglang importable: {probe.returncode == 0} {probe.stdout.strip()} {probe.stderr.strip()[-300:]}")
    try:
        with open(f"{FP8_CKPT}/config.json") as fh:
            q = json.load(fh).get("quantization_config", {})
        skip = q.get("modules_to_not_convert", [])
        lines.append(f"FP8 ckpt: quant_method={q.get('quant_method')} fmt={q.get('fmt')} "
                     f"activation_scheme={q.get('activation_scheme')} weight_block_size={q.get('weight_block_size')} "
                     f"scale_fmt={q.get('scale_fmt')!r} (None -> act_scale_ue8m0=False)")
        for name, *_rest, is_fp8 in kernel_bench.GEMM_SHAPES:
            leaf = name.split(".")[-1]
            probes = {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"], "in_proj_ba": ["in_proj_a", "in_proj_b"],
                      "qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}.get(
                leaf, [leaf])
            excluded = [p for p in probes if any(s == p or s.endswith("." + p) for s in skip)]
            verdict = "bf16" if excluded else "fp8"
            flag = "OK" if (verdict == "fp8") == is_fp8 else "MISMATCH"
            lines.append(f"  {flag:<8} {name:<18} kernel_bench fp8={is_fp8}  checkpoint: {verdict} {excluded or ''}")
    except Exception as e:
        lines.append(f"FP8 config check failed: {e!r}")
    return "\n".join(lines)


@app.local_entrypoint()
def main(label: str = "", sections: str = "gemm,gdn,attn,mem", quick: bool = False, check: bool = False):
    if check:
        print(check_cpu.remote())
        return
    if not label:
        raise SystemExit("--label is required (or --check)")
    res = run_kernels.remote(label, sections, quick)
    raw = os.path.join(_HERE, "..", "results", "raw")
    os.makedirs(raw, exist_ok=True)
    path = _free_path(os.path.join(raw, f"kernels-{label}.json"))
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(kernel_bench.summarize(res))
    print(f"saved {os.path.normpath(path)} (volume: {res.get('volume_path')})")
