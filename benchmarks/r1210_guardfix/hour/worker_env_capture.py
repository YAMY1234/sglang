#!/usr/bin/env python3
"""Pre-window capture of the serving workers' process environment (r1210 guardfix, 12-13).

Dynamo writes <host>_config.json from os.environ, but keeps only names with its allow-listed prefixes
(dynamo/common/config_dump/environment.py:9-38, no ATRIUM_) and prints "<REDACTED>" for names containing TOKEN, API_KEY,
SECRET, PASSWORD, CREDENTIAL or AUTH (lines 41-48, 87-88). This tool reads /proc/<pid>/environ of every process of this
user whose argv runs dynamo.sglang with --dump-config-to /logs/<host>_config.json (the process that writes the dump) and
writes SHA-256 hashes only, never values: for the --keys names, for every name that host's dump shows, and for every
name with a dump prefix, so the readout can bind each process to the dump and prove the hidden settings.

Run on each serving host itself (outside the container), after the workers have written their dumps and before T0:
  srun --jobid=<holder> --overlap -w <serving hosts> --nodes=<n> --ntasks=<n> --ntasks-per-node=1 --gres=none \
       --comment="lead=<lead>;task=<task>" --job-name=<prefix>worker-env \
       /usr/bin/python3 -I -B worker_env_capture.py --logs <step logs> --keys <K1,K2,...> --out <step logs>/count-guards/worker-env
Exit 0 when at least one matching process was read, else 3. Output: <out>/<host>.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import time

DUMP_PREFIXES = ("DYN_", "CUDA_", "NCCL_", "HF_", "TRANSFORMERS_", "SGLANG_", "SGL_", "MC_", "VLLM_", "TENSORRT_", "TORCH_",
                 "UCX_", "NIXL_", "OMPI_", "LLM_", "TLLM_", "TRT_LLM_", "TRTLLM_", "NVIDIA_", "NSYS_", "GENERATE_CU_",
                 "OVERRIDE_", "TOKENIZERS_", "DISABLE_TORCH_", "PYTORCH_", "ENABLE_PERFECT_ROUTER", "FLA_", "NEMOTRON_")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def dump_keys(path):
    raw = path.read_text()
    doc, _ = json.JSONDecoder().raw_decode(raw, len(raw) - len(raw.lstrip()))
    return set((doc.get("environment") or {}).keys()), sha(path.read_bytes())


def candidates(host, uid):
    target = f"/logs/{host}_config.json".encode()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != uid:
                continue
            argv = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"dynamo.sglang" not in argv or b"--dump-config-to" not in argv:
            continue
        i = argv.index(b"--dump-config-to")
        if i + 1 < len(argv) and argv[i + 1] == target:
            yield proc, argv


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs", required=True, type=Path)
    p.add_argument("--keys", required=True)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    host = os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]  # srtctl names dumps by Slurm node name
    wanted = {k for k in a.keys.split(",") if k}
    dump = a.logs / f"{host}_config.json"
    record = dict(schema="r1210-worker-env/1", host=host, uid=os.getuid(), captured_epoch=time.time(),
                  slurm_job=os.environ.get("SLURM_JOB_ID"), slurm_step=os.environ.get("SLURM_STEP_ID"),
                  dump_file=str(dump), keys_requested=sorted(wanted), processes=[], errors=[])
    try:
        shown, record["dump_sha256"] = dump_keys(dump)
    except (OSError, ValueError) as e:
        shown = set()
        record["errors"].append(f"dump unreadable: {type(e).__name__}: {e}")
    for proc, argv in candidates(host, os.getuid()):
        try:
            environ = (proc / "environ").read_bytes()
            stat = (proc / "stat").read_text()
        except OSError as e:
            record["errors"].append(f"pid {proc.name}: {type(e).__name__}: {e}")
            continue
        env = {}
        for item in environ.split(b"\0"):
            k, sep, v = item.partition(b"=")
            if sep:
                env.setdefault(k.decode(errors="replace"), v)
        names = wanted | shown | {k for k in env if k.startswith(DUMP_PREFIXES)}
        fields = stat[stat.rindex(")") + 2:].split()
        record["processes"].append(dict(
            pid=int(proc.name), ppid=int(fields[1]), start_ticks=int(fields[19]), argv_sha256=sha(b"\0".join(argv)),
            environ_bytes=len(environ), keys={k: (sha(env[k]) if k in env else None) for k in sorted(names)}))
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / f".{host}.json.{os.getpid()}"
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    tmp.replace(a.out / f"{host}.json")
    print(f"WORKER-ENV {host} processes={len(record['processes'])} errors={len(record['errors'])}")
    return 0 if record["processes"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
