#!/usr/bin/env python3
"""Collect one detached request, freeze grant-time config, prepare/stage/start AK.
Never release, cancel, or resubmit. A failure stops launch and retains/renews
its claim; there is no automatic staging retry. No messaging integrations.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import broker
import config

ROOT = Path(__file__).resolve().parents[1]
LINE = ROOT.parents[2]
G = Path.home() / "Documents/Projects/gpu-pool/bin/gpool"
SSH = G.with_name("gpool-ssh")
PY = "/home/yangminl/.local/bin/python3.12"
RESULT = LINE / "r1210/results/n9prep.md"

def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)

def json_lines(text):
    for line in text.splitlines():
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj
        except ValueError:
            pass

def grant_from(text):
    for d in json_lines(text):
        if re.fullmatch(r"[0-9a-f]{8}", str(d.get("id", ""))) and d.get("job") and d.get("node"):
            return d
    return None

class Lander:
    def __init__(self, args):
        self.a = args
        self.state = Path(args.state)
        self.state.mkdir(parents=True, exist_ok=True)
        self.data = {"pid": os.getpid(), "started": utc(), "phase": "STARTING", "claim": None}
        self.counter = 0

    def status(self, phase, **fields):
        self.data.update(phase=phase, updated=utc(), **fields)
        write_json(self.state / "status.json", self.data)
        print(utc(), phase, json.dumps(fields), flush=True)

    def remote(self, argv, label):
        self.counter += 1
        base = self.state / f"{self.counter:04d}-{label}"
        with base.with_suffix(".out").open("w") as out, base.with_suffix(".err").open("w") as err:
            p = broker.run([str(x) for x in argv], out, err)
        return p.returncode, base.with_suffix(".out").read_text(), base.with_suffix(".err").read_text()

    def collect(self):
        while True:
            path = Path(self.a.request_output)
            text = path.read_text() if path.exists() else ""
            grant = grant_from(text)
            if grant:
                return grant
            m = re.search(r"^REQUEST ([0-9]{4}T[0-9]{6}-[0-9a-f]+)\b", text, re.M)
            if m:
                rid = m.group(1)
                self.status("QUEUED", request_id=rid, config_read_at="grant")
                off = 0
                while True:
                    rc, out, err = self.remote([G, "--cluster", "rhea", "wait-status", rid, "--err-from", str(off)], "wait")
                    grant = grant_from(out)
                    if rc == 0 and grant:
                        return grant
                    pending = list(json_lines(out))
                    if rc == 10 and pending:
                        off = pending[-1].get("err", off)
                        self.status("QUEUED", request_id=rid, last_poll=utc())
                    elif rc in (1, 2):
                        raise RuntimeError(f"request {rid} ended without a grant: rc={rc}; {err[-1000:]}")
                    else:
                        self.status("WAIT_POLL_FAILED", request_id=rid, rc=rc, error=err[-1000:])
                    time.sleep(self.a.poll_seconds)
            else:
                rcfile = path.with_suffix(".rc")
                if rcfile.exists() and rcfile.read_text().strip() != "0":
                    raise RuntimeError(f"single alloc attempt failed rc={rcfile.read_text().strip()}; no resubmission")
                time.sleep(5)

    def renew(self, claim, minutes=15):
        rc, out, err = self.remote([G, "--cluster", "rhea", "renew", claim, "--minutes", str(minutes)], "renew")
        write_json(self.state / "last-renew.json", {"utc": utc(), "claim": claim, "rc": rc, "out": out, "err": err})
        return rc, out, err

    def keep(self, grant):
        """Keep even after staging/launch failure, until the holder itself ends."""
        self.status(self.data["phase"], keep_claim=True)
        while True:
            rc, out, err = self.renew(grant["id"])
            if rc != 0:
                self.status(self.data["phase"], renewal_rc=rc, renewal_message=(out + err)[-1500:])
                if any(reason in out + err for reason in (
                    "EXPIRED", "NOT_FOUND", "holder is gone", "holder of this claim is gone"
                )):
                    self.status("HOLDER_ENDED", previous_phase=self.data["phase"], released_by_lander=False)
                    return
            self.monitor_driver()
            time.sleep(600)

    def monitor_driver(self):
        """Read the native controller's state; never restart a failed driver."""
        path = self.data.get("remote_status")
        if not path or self.data.get("driver_terminal"):
            return
        rc, out, err = self.remote([SSH, "rhea", "cat " + shlex.quote(path)], "driver-status")
        if rc:
            self.status(self.data["phase"], driver_poll_error=f"rc={rc}: {err[-1000:]}")
            return
        try:
            native = json.loads(out)
            state = native["state"]
            if state not in ("STARTING", "RUNNING", "COMPLETED", "FAILED"):
                raise ValueError(f"unexpected native state {state}")
        except (ValueError, KeyError) as exc:
            self.status(self.data["phase"], driver_poll_error=str(exc))
            return
        write_json(self.state / "driver-status.json", native)
        terminal = state in ("COMPLETED", "FAILED")
        failed = state == "FAILED" or (terminal and (
            native.get("exit_code") != 0 or native.get("controller_exit_code") != 0
            or native.get("leftover_steps") != []))
        phase = ("FAILED_CLAIM_KEPT" if failed else "COMPLETED_CLAIM_KEPT") if terminal else (
            "RUNNING_CLAIM_KEPT" if state == "RUNNING" else "STARTING_DRIVER")
        self.status(phase, driver_state=state, driver_step=native.get("job_id"),
                    driver_exit_code=native.get("exit_code"), driver_terminal=terminal,
                    driver_poll_error=None, auto_retry=False)
        if terminal and not self.a.dry_run:
            with RESULT.open("a") as result:
                result.write(f"\nNative driver {utc()}: {phase}, step {native.get('job_id')}, exit {native.get('exit_code')}. Claim {self.data['claim']} remains held; see {self.state}/driver-status.json.\n")

    def failure(self, exc):
        self.status("FAILED_CLAIM_KEPT" if self.data.get("claim") else "FAILED", error=str(exc), auto_retry=False)
        if not self.a.dry_run:
            with RESULT.open("a") as out:
                out.write(f"\nLander status {utc()}: {self.data['phase']}: {exc}. Claim {self.data.get('claim')}; no release and no automatic launch retry. Details {self.state}/status.json.\n")

    def landing(self, grant):
        # Snapshot the bytes at the grant, before any staging or path checks.
        self.data["claim"] = grant["id"]
        raw = Path(self.a.config).read_bytes()
        frozen = self.state / "config-at-grant.json"
        frozen.write_bytes(raw)
        write_json(self.state / "grant.json", grant)
        self.status("GRANTED", claim=grant["id"], job=grant["job"], node=grant["node"], config_sha256=hashlib.sha256(raw).hexdigest())
        if not self.a.dry_run:
            self.renew(grant["id"])
        c = config.validate(json.loads(raw))
        if self.a.dry_run:
            nodes = self.a.fake_hosts.split(",")
        else:
            rc, out, err = self.remote([SSH, "rhea", "scontrol show hostnames " + shlex.quote(grant["node"])], "hostnames")
            if rc:
                raise RuntimeError(f"scontrol host expansion failed rc={rc}: {err[-1000:]}")
            nodes = out.splitlines()
        if len(nodes) != 9 or len(set(nodes)) != 9 or not all(re.fullmatch(r"rhea\d{4}", n) for n in nodes):
            raise ValueError(f"expected 9 distinct Rhea hosts from grant node range; got {nodes}")
        grant["hosts_expanded"] = nodes
        write_json(self.state / "grant.json", grant)
        argv = [PY, "-I", "-B", str(ROOT / "package/prepare_launch.py"), "--config", str(frozen), "--grant", str(self.state / "grant.json"), "--out", str(self.state / "package")]
        if self.a.dry_run:
            argv.append("--dry-run")
        with (self.state / "prepare.out").open("w") as out, (self.state / "prepare.err").open("w") as err:
            rc = subprocess.run(argv, stdout=out, stderr=err, check=False).returncode
        if rc:
            raise RuntimeError(f"package preparation failed rc={rc}; see prepare.err")
        planpath = self.state / "package/launch.json"
        plan = json.loads(planpath.read_text())
        self.status("PREPARED", launch_plan=str(planpath), config_tag=c["tag"])
        if self.a.dry_run:
            self.status("DRY_RUN_PASS", srun_executed=False, hosts_expanded=nodes, plan=plan)
            return
        # Each command is a local argv invoking one broker call (or a streamed tar).
        # No command comes directly from the configurable arms JSON.
        for i, cmd in enumerate(plan["commands"]):
            label = cmd.get("label", cmd.get("name", str(i)))
            if i == len(plan["commands"]) - 1:
                self.data["remote_status"] = plan["status_remote"]
            self.status("STAGING" if i < len(plan["commands"]) - 1 else "STARTING_DRIVER", command_index=i, label=label)
            rc, out, err = self.remote(cmd["argv"], "package-" + label)
            if rc:
                raise RuntimeError(f"package command {label} failed rc={rc}; {err[-2000:]}; {out[-1000:]}")
        self.status("LAUNCHED_CLAIM_KEPT", launch_plan=str(planpath))

    def run(self):
        lock = (self.state / "lander.lock").open("a+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grant = None
        try:
            grant = json.loads(Path(self.a.grant).read_text()) if self.a.grant else self.collect()
            self.landing(grant)
        except Exception as exc:
            self.failure(exc)
            if self.a.dry_run:
                return 1
        if grant and not self.a.dry_run:
            self.keep(grant)
        return 0

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(LINE / "r1210/9n-config.json"))
    p.add_argument("--request-output", default=str(ROOT / "state/request.out"))
    p.add_argument("--state", default=str(ROOT / "state/live"))
    p.add_argument("--grant")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--fake-hosts", default=",".join(f"rhea{i:04d}" for i in range(101,110)))
    p.add_argument("--poll-seconds", type=int, default=120)
    a = p.parse_args()
    if not 30 <= a.poll_seconds <= 240:
        p.error("poll seconds must be 30..240 to collect within 5 minutes")
    return Lander(a).run()

if __name__ == "__main__":
    raise SystemExit(main())
