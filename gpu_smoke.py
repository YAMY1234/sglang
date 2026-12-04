"""Minimal Modal check: can this account start an H100 container?"""
import subprocess

import modal

app = modal.App("wt-yangmin-gpu-smoke")


@app.function(gpu="H100", timeout=120)
def check() -> str:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
        capture_output=True, text=True, check=True,
    ).stdout


@app.local_entrypoint()
def main():
    print(check.remote())
