#!/usr/bin/env python3
"""Render or launch one aggregate boot inside an existing LHR two-node claim."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import time

HERE = Path(__file__).resolve().parent
HA = "/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op"
REMOTE = HA + "/r1210/v2acc-b"
BROKER = "/home/yangminl/Documents/Projects/gpu-pool/bin/gpool-exec"
SP = "/opt/sglang/lib/python3.12/site-packages"


def hosts(value):
    out = []
    for group in re.findall(r"[^,\[]+(?:\[[^\]]*\])?[^,]*", value):
        match = re.fullmatch(r"(.*?)\[(.*)\](.*)", group)
        if not match:
            out.append(group)
        else:
            for part in match[2].split(","):
                low, dash, high = part.partition("-")
                out.extend([match[1] + str(i).zfill(len(low)) + match[3] for i in range(int(low), int(high) + 1)]
                           if dash else [match[1] + low + match[3]])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("claim_json", type=Path)
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--run")
    parser.add_argument("--time-minutes", type=int, default=110)
    opt = parser.parse_args()
    claim = json.loads(opt.claim_json.read_text())
    assert re.fullmatch(r"[0-9a-f]+", claim["id"])
    assert claim.get("live", True) and not claim.get("closing") and claim["lead"] == "kimi31pro-atrium-maxtput"
    assert claim["task"].split(";")[0] in ("v2acc", "v2acc-b"), "claim belongs to another task"
    assert str(claim["job"]).isdigit()
    assert float(claim["expires"]) > time.time(), "claim expired; renew while used"
    pair = hosts(claim.get("nodelist") or claim["node"])
    assert len(pair) == len(set(pair)) == 2 and all(re.fullmatch(r"[A-Za-z0-9_.-]+", host) for host in pair)
    raw = claim["gpus"]
    raw = [int(x) for x in raw.split(",")] if isinstance(raw, str) else raw
    gpus = [0, 1, 2, 3] if not claim.get("partial") and claim.get("nnodes") == 2 and raw == list(range(8)) else raw
    assert gpus == [0, 1, 2, 3], "whole PP8 mapping must claim all four physical GPUs on both hosts"
    if claim.get("host_gpus"):
        assert set(claim["host_gpus"]) == set(pair) and all(value == gpus for value in claim["host_gpus"].values())
    run = opt.run or "v2acc-" + time.strftime("%m%d-%H%M%S", time.gmtime())
    assert re.fullmatch(r"v2acc-[A-Za-z0-9_-]+", run)
    assert 1 <= opt.time_minutes <= 360
    remote_run = REMOTE + "/runs/" + run
    container_run = "/v2acc/runs/" + run
    config = json.loads((HERE / "config.json").read_text())
    node_driver = runpy.run_path(str(HERE / "node.py"))
    render = node_driver["server_command"]
    digest = hashlib.sha256((HERE / "config.json").read_bytes()).hexdigest()
    mounts = [REMOTE + ":/v2acc", REMOTE + "/engine:/v2acc-engine:ro",
              "/scratch/fsw/portfolios/coreai/projects/coreai_kf_dev/users/alexandery/models/Kimi-K3.1-Pro:/model:ro",
              HA + "/atrium-port-gb300/packages/sgl-deep-gemm-0.2.8-eae77ab8b7e1/deep_gemm:" + SP + "/deep_gemm:ro"]
    account = claim.get("account") or "coreai_comparch_inferencex"
    argv = ["srun", "--jobid=" + str(claim["job"]), "-A", account, "--overlap", "-N2", "--ntasks-per-node=1", "-w", ",".join(pair),
            "--cpu-bind=none", "--time=" + str(opt.time_minutes), "--kill-on-bad-exit=1",
            "--comment=lead=kimi31pro-atrium-maxtput;task=v2acc-b", "--job-name=" + run,
            "--export=ALL,GPOOL_CLAIM=" + claim["id"] + ",GPOOL_GPUS",
            "--container-image=" + HA + "/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh",
            "--container-mounts=" + ",".join(mounts), "--no-container-mount-home", "--no-container-entrypoint",
            "--output=" + remote_run + "/task-%N.out", "--error=" + remote_run + "/task-%N.err",
            "python3", "-B", "/v2acc/vehicle/node.py", container_run]
    manifest = {"run": run, "claim": claim["id"], "job": str(claim["job"]), "hosts": pair, "gpus": gpus,
                "claim_gpu_slots": raw, "cluster": "lhr", "remote_run": remote_run, "config": config,
                "account": account,
                "config_sha256": digest, "srun_argv": argv,
                "task_env_overrides": node_driver["TASK_ENV"],
                "task_env_unset": node_driver["TASK_UNSET_ENV"],
                "server_argv": [render(config, rank, pair[0]) for rank in range(2)],
                "idle_exemption": {k: v for k, v in claim.items() if k.startswith("idle_exempt")},
                "dry": opt.dry, "utc": time.time()}
    q = shlex.quote
    command = "\n".join([
        "set -euo pipefail", "test -f " + q(REMOTE + "/control.json"),
        "test -f " + q(REMOTE + "/engine/python/sglang/_version.py"),
        "test -f " + q(REMOTE + "/engine/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so"),
        "printf '%s\\n' " + q(digest + "  " + REMOTE + "/vehicle/config.json") + " | sha256sum -c -",
        "mkdir -p " + q(REMOTE + "/runs"), "mkdir " + q(remote_run),
        "cp " + q(REMOTE + "/vehicle/config.json") + " " + q(remote_run + "/config.json"),
        "printf '%s\\n' " + q(json.dumps(manifest)) + " > " + q(remote_run + "/launch.json"),
        "cd " + q(remote_run), "export GPOOL_GPUS=0,1,2,3",
        "unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK",
        "(setsid nohup " + shlex.join(argv) + " > srun.log 2> srun.err < /dev/null & echo $! > srun.pid)",
        "printf '%s\\n' " + q("LAUNCHED " + run),
    ]) + "\n"
    state = HERE / "state"
    state.mkdir(exist_ok=True)
    (state / (run + ".json")).write_text(json.dumps(manifest, indent=2) + "\n")
    (state / (run + ".command.sh")).write_text(command)
    if opt.dry:
        print("DRY_READY " + str(state / (run + ".json")))
        return
    with (state / (run + ".out")).open("w") as out, (state / (run + ".err")).open("w") as err:
        result = subprocess.run([BROKER, "lhr", "--timeout", "180", "--", command], stdout=out, stderr=err)
    output = (state / (run + ".out")).read_text()
    print(output, end="")
    if result.returncode or "LAUNCHED " + run not in output:
        raise SystemExit("launch failed or uncertain; inspect receipt and remote run before retry")


if __name__ == "__main__":
    main()
