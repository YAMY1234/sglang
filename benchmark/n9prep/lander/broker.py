"""Serialize this task's Rhea operations, at least 31 s after the previous one."""
import fcntl
import os
from pathlib import Path
import subprocess
import time

STATE = Path(__file__).resolve().parents[1] / "state"

def run(argv, stdout, stderr, stdin=None, env=None):
    STATE.mkdir(exist_ok=True)
    with (STATE / "broker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = STATE / "broker.last"
        last = float(stamp.read_text()) if stamp.exists() else 0
        while time.time() < last + 31:
            time.sleep(min(10, max(0, last + 31 - time.time())))
        try:
            return subprocess.run(argv, stdin=stdin if stdin is not None else subprocess.DEVNULL,
                                  stdout=stdout, stderr=stderr, env=env, check=False)
        finally:
            stamp.write_text(str(time.time()))

if __name__ == "__main__":
    import sys
    raise SystemExit(run(sys.argv[1:], None, None).returncode)
