#!/usr/bin/env python3
"""Four same-boot I2 collections, before timed windows; verdict never gates timing.

Runs inside the existing AK benchmark container. No scheduler or GPU operations.
Use --dry-run for a complete command/path plan without HTTP or control writes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ARMS = (("OFF1", "0"), ("OFF2", "0"), ("ON1", "1"), ("ON2", "1"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".n9tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m1-config", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--control-files", nargs=2, required=True)
    ap.add_argument("--engine-log-root", required=True)
    ap.add_argument("--budget-seconds", type=int, default=1800)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    config=json.loads(Path(a.m1_config).read_text())
    boot=config['m1']['boot']
    arms=[(name,'0') for name in config['accuracy']['collections']]
    status_path='status-'+boot+'.json'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.budget_seconds <= 0:
        ap.error("budget must be positive")
    status = {"schema": "n9-accuracy/1", "status": "RUNNING", "non_gating": True,
              "endpoint": a.endpoint, "pack": a.pack, "started": time.time(),
              "engine_log_root": a.engine_log_root, "control_files": a.control_files,
              "budget_seconds": a.budget_seconds, "collections": [],
              "rule": "I2-ROW-v3 PRIMARY and SECOND; same i2_read3 numeric functions",
              "adaptation": "same-claim M1 interleaved boots; fixed H8/indexer OFF; unique cache_salt per collection", "m1":config["m1"]}
    status["control_aliases"] = {str(p): ctl for ctl in a.control_files
                                 for p in Path(ctl).parent.glob("*.json")
                                 if p.resolve() == Path(ctl).resolve()}
    try:
        assert hashlib.sha256((HERE / "acc_tok_client.py").read_bytes()).hexdigest() == "9527459343d0c5657fec69db3a733987f369d71fe465de9610d318545473005f"
        assert hashlib.sha256((HERE / "i2_read3.py").read_bytes()).hexdigest() == "4ad0878d0ff7c59182dc86f8e7e5fbd25b995aabe06cc8477deaae413c573720"
        assert (Path(a.pack) / "prompts.json").is_file(), "pack prompts.json absent"
        expected = json.loads((HERE / "prompts.meta.json").read_text())["sha256"]
        status["expected_prompts_sha256"] = expected
        if not a.dry_run:
            with (Path(a.pack) / "prompts.json").open("rb") as prompts:
                actual = hashlib.file_digest(prompts, "sha256").hexdigest()
            assert actual == expected, "pack prompts.json checksum differs from I2 pack"
            status["verified_prompts_sha256"] = actual
        deadline = time.monotonic() + a.budget_seconds
        for arm_index, (arm, h8) in enumerate(arms):
            remain = max(0, int(deadline - time.monotonic()))
            # Reserve a fair share for later OFF/ON collections; one slow OFF
            # collection must not consume the entire non-gating check budget.
            collection_budget = max(0, remain // (len(arms) - arm_index))
            ctl = {"arm": "accuracy-" + arm, "SGLANG_DSA_PREFILL_H8": h8,
                   "SGLANG_K31_IDX_R1210": "", "SGLANG_PP_F2_STATE":"B" if config["m1"]["enabled"] else "A"}
            cmd = [sys.executable, "-I", "-B", str(HERE / "n9_client.py"), a.pack,
                   str(out / arm / "client"), a.endpoint, arm.lower(), "three", str(collection_budget), "0", "8", "0"]
            rec = {"arm": arm, "control": ctl, "start": time.time(), "command": cmd,
                   "cache_salt": "n9-" + uuid.uuid4().hex + "-" + arm,
                   "collection_budget_seconds": collection_budget}
            status["collections"].append(rec)
            if a.dry_run:
                rec["status"] = "DRY_RUN"
                continue
            if collection_budget <= 0:
                rec["status"] = "NOT_RUN_BUDGET_EXHAUSTED"
                continue
            for path in a.control_files:
                atomic_json(path, ctl)
            (out / arm).mkdir(parents=True, exist_ok=True)
            atomic_json(out / status_path, status)
            env = dict(os.environ, ACC_PASSES="T1,L,T2,T3", N9_ACCURACY_CACHE_SALT=rec["cache_salt"])
            with (out / arm / "client.stdout").open("w") as stdout, (out / arm / "client.stderr").open("w") as stderr:
                proc = subprocess.Popen(cmd, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
                try:
                    rec["returncode"] = proc.wait(timeout=collection_budget)
                    rec["status"] = "COLLECTED" if rec["returncode"] == 0 else "CLIENT_ERROR"
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    rec["status"] = "TIMEOUT_VOID"
            rec["end"] = time.time()
            atomic_json(out / status_path, status)
        status["status"] = "DRY_RUN" if a.dry_run else "COLLECTION_FINISHED"
    except Exception as exc:
        status.update(status="ERROR_VOID", error=repr(exc))
    status["finished"] = time.time()
    atomic_json(out / status_path, status)
    if not a.dry_run:
        sys.path.insert(0,str(HERE))
        sys.path.insert(0,str(HERE.parent))
        from n9_common import engine_records
        from m1_window_read import m1_records
        atomic_json(out/('engine-'+boot+'.json'),engine_records(a.engine_log_root))
        atomic_json(out/('m1-'+boot+'.json'),m1_records(a.engine_log_root))
        # No requests after this point. Statistical reading can run beside timing.
        with (out / "read.stdout").open("w") as stdout, (out / "read.stderr").open("w") as stderr:
            proc = subprocess.Popen([sys.executable, "-I", "-B", str(HERE / "n9_accuracy_read.py"),
                                     "--out", str(out), "--engine-log-root", a.engine_log_root],
                                    stdout=stdout, stderr=stderr, start_new_session=True)
            (out / "reader.pid").write_text(str(proc.pid) + "\n")
    print(json.dumps(status, indent=2))
    return 0  # Accuracy failures/VOID never gate the timed windows.


if __name__ == "__main__":
    sys.exit(main())
