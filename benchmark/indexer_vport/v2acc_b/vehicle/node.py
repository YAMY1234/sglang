#!/usr/bin/env python3
"""One real-weight aggregate PP8 server boot; no automatic accuracy requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

TASK_ENV = {
    "SGLANG_K31_IDX_V2_GB300": "1",
    "SGLANG_K31_R1210_CTL_FILE": "/v2acc/control.json",
}
TASK_UNSET_ENV = ("SGLANG_K31_IDX_V1_GB300",)


def server_command(config, node, master, python="python3"):
    args = dict(config["args"])
    args.update({"model-path": "/model", "host": "0.0.0.0", "port": config["port"],
                 "dist-init-addr": f"{master}:{config['dist_port']}", "nnodes": 2,
                 "node-rank": node, "disaggregation-mode": "null"})
    command = [python, "-m", "sglang.launch_server"]
    for key, value in args.items():
        if value is False or value is None:
            continue
        command.append("--" + key)
        if value is not True:
            command.extend(str(x) for x in (value if isinstance(value, list) else [value]))
    return command


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def restore_cache_seed(root, host, claim, tmp=Path("/tmp")):
    seed = root / "cache-seed" / host
    restored = []
    for name, target in (("v2acc-cache-" + claim, tmp / ("v2acc-cache-" + claim)),
                         ("cutlass_python_cache", tmp / "root/cutlass_python_cache")):
        source = seed / name
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True, symlinks=True)
            restored.append({"source": str(source), "target": str(target)})
    return restored


def stop_own(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    opt = parser.parse_args()
    run = opt.run
    manifest = json.loads((run / "launch.json").read_text())
    config = json.loads((run / "config.json").read_text())
    host = socket.gethostname().split(".")[0]
    node = manifest["hosts"].index(host)
    gpu_string = ",".join(map(str, manifest["gpus"]))
    assert os.environ["GPOOL_CLAIM"] == manifest["claim"]
    assert os.environ["GPOOL_GPUS"] == gpu_string == "0,1,2,3"
    env = dict(os.environ)
    for key in list(env):
        if any(key.startswith(prefix) for prefix in config["scrub_env_prefixes"]) or key in config["unset_env"]:
            env.pop(key, None)
    env.update(config["env"])
    # Keep the frozen V1 vehicle config byte-identical; only the task's opt-in
    # indexer port and runtime-control path change for this V2 experiment.
    for key in TASK_UNSET_ENV:
        env.pop(key, None)
    env.update(TASK_ENV)
    env.update(CUDA_VISIBLE_DEVICES=gpu_string, PYTHONPATH="/v2acc-engine/python", TZ="UTC")
    restored = restore_cache_seed(run.parents[1], host, manifest["claim"])
    cache = Path("/tmp") / ("v2acc-cache-" + manifest["claim"])
    cache.mkdir(exist_ok=True)
    for key, suffix in config["cache_env"].items():
        env[key] = str(cache / suffix)
    env["PYTHONPYCACHEPREFIX"] = str(cache / "pycache")
    command = server_command(config, node, manifest["hosts"][0], sys.executable)
    identity = {"host": host, "node_rank": node, "utc": time.time(), "argv": command,
                "env": {k: env[k] for k in sorted(set(config["env"]) | set(config["cache_env"]) |
                         set(TASK_ENV) | {"PYTHONPATH", "CUDA_VISIBLE_DEVICES", "GPOOL_CLAIM", "GPOOL_GPUS"})
                        if k in env},
                "task_env_overrides": TASK_ENV, "task_env_unset": TASK_UNSET_ENV,
                "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_NODELIST")},
                "restored_cache_seed": restored,
                "config_sha256": hashlib.sha256((run / "config.json").read_bytes()).hexdigest()}
    save(run / f"launch-{host}.json", identity)
    server = sampler = None

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        with (run / f"server-{host}.log").open("w") as log, (run / f"server-{host}.err").open("w") as err, \
             (run / f"gpu-{host}.csv").open("w") as gpu_log, (run / f"gpu-{host}.err").open("w") as gpu_err:
            sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,uuid,name,pstate,clocks.sm,clocks.mem,power.draw,power.limit,utilization.gpu,memory.used,memory.total",
                                        "--format=csv,noheader,nounits", "--loop=5"], stdout=gpu_log, stderr=gpu_err,
                                       start_new_session=True, env=env)
            server = subprocess.Popen(command, stdout=log, stderr=err, stdin=subprocess.DEVNULL,
                                      start_new_session=True, env=env)
            save(run / f"processes-{host}.json", {"server_pid": server.pid, "server_pgid": server.pid,
                                                "sampler_pid": sampler.pid, "sampler_pgid": sampler.pid,
                                                "slurm": identity["slurm"]})
            start = time.monotonic()
            ready = False
            while server.poll() is None:
                if (run / "STOP").exists():
                    break
                if node == 0 and not ready:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{config['port']}/health", timeout=3) as response:
                            ready = response.status == 200
                    except OSError:
                        pass
                    if ready:
                        save(run / "HEALTHY.json", {"utc": time.time(), "url": f"http://{host}:{config['port']}",
                                                    "boot_s": time.monotonic() - start})
                    elif time.monotonic() - start > config["boot_timeout_s"]:
                        raise TimeoutError("aggregate server health timeout")
                time.sleep(3)
            if server.poll() is not None and not (run / "STOP").exists():
                raise RuntimeError(f"server exited {server.returncode}; see server-{host}.err")
    except BaseException as error:
        save(run / f"FAILED-{host}.json", {"utc": time.time(), "error": repr(error)})
        raise
    finally:
        stop_own(server)
        stop_own(sampler)
        save(run / f"STOPPED-{host}.json", {"utc": time.time(), "server_rc": server.returncode if server else None})


if __name__ == "__main__":
    main()
