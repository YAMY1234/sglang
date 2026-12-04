"""Download model weights once into a Modal Volume (CPU-only container, no GPU cost).

    modal run wt/download.py --repo Qwen/Qwen3.8-27B
"""
import os

import modal

WT_NAME = os.environ.get("WT_NAME", "wt-yangmin")
models = modal.Volume.from_name(f"{WT_NAME}-models", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub[hf_xet]>=0.34")
app = modal.App(f"{WT_NAME}-download", image=image)


@app.function(volumes={"/models": models}, timeout=3 * 3600, cpu=8, memory=16384)  # unauthenticated HF is slow; reruns resume
def download(repo: str) -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo, local_dir=f"/models/{repo}", max_workers=16)
    models.commit()
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    return f"{repo}: {total / 1e9:.1f} GB at {path}"


@app.local_entrypoint()
def main(repo: str = "Qwen/Qwen3.8-27B"):
    print(download.remote(repo))
