"""Worker-configuration proof for the hour readout (r1210 guardfix, 12-13).

The frozen readout (rbh2 pack/hour/readout.py:416-428) read every expected setting from the Dynamo dump
<host>_config.json. That dump is written by the dynamo.sglang process from its own os.environ
(dynamo/sglang/main.py:55, common/config_dump/config_dumper.py:127) but keeps only allow-listed prefixes
(environment.py:9-38: no ATRIUM_) and redacts names containing TOKEN etc. (environment.py:41-48, 87-88). So it cannot show
the ATRIUM_* settings at all, and shows SGLANG_SIMULATE_ACC_TOKEN_MODE as "<REDACTED>".

Each expected (host, key, value) is proven from the most direct source:
- shown in the dump: the dump value must equal it;
- absent from the dump although its name has a dump prefix: MISSING (the dump proves the process did not have it);
- "<REDACTED>" in the dump or a name the dump never shows: the pre-window capture (worker_env_capture.py) of
  /proc/<pid>/environ of the processes that write that dump, SHA-256 equal to sha256(value) in every such process. The
  capture must be from this host, taken before T0 (its epoch and file mtime), and at least one captured process must be
  bound to the dump: every dump value that is not redacted equals that process's environ (keys the process added to
  os.environ itself before dumping are listed, not required), and the process has no dump-prefix name the dump lacks;
- "<REDACTED>" only, when there is no bound capture: the unredacted export in the worker's own launch command
  (srun.jsonl row for this host whose payload ends in exec ... dynamo.sglang ... --dump-config-to /logs/<host>_config.json).
Anything else is UNPROVEN. PASS needs every entry PROVEN.
"""
import hashlib
import json
from pathlib import Path
import re
import shlex

DUMP_PREFIXES = ("DYN_", "CUDA_", "NCCL_", "HF_", "TRANSFORMERS_", "SGLANG_", "SGL_", "MC_", "VLLM_", "TENSORRT_", "TORCH_",
                 "UCX_", "NIXL_", "OMPI_", "LLM_", "TLLM_", "TRT_LLM_", "TRTLLM_", "NVIDIA_", "NSYS_", "GENERATE_CU_",
                 "OVERRIDE_", "TOKENIZERS_", "DISABLE_TORCH_", "PYTORCH_", "ENABLE_PERFECT_ROUTER", "FLA_", "NEMOTRON_")
REDACTED = "<REDACTED>"
MIN_BOUND_KEYS = 10


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read_dump(path):
    raw = path.read_text()
    doc, _ = json.JSONDecoder().raw_decode(raw, len(raw) - len(raw.lstrip()))
    return doc


def bind(capture, env):
    """Processes of the capture whose environ matches every non-redacted dump value."""
    bound, notes = [], []
    for proc in capture.get("processes", []):
        keys = proc.get("keys", {})
        shown = {k: v for k, v in env.items() if v != REDACTED}
        differ = sorted(k for k, v in shown.items() if keys.get(k) is not None and keys[k] != sha(str(v)))
        added = sorted(k for k in shown if keys.get(k) is None)
        removed = sorted(k for k, h in keys.items() if h is not None and k.startswith(DUMP_PREFIXES) and k not in env)
        matched = len(shown) - len(differ) - len(added)
        ok = not differ and not removed and matched >= MIN_BOUND_KEYS
        notes.append(dict(pid=proc.get("pid"), bound=ok, matched=matched, differ=differ, added_in_process=added,
                          removed_in_process=removed))
        if ok:
            bound.append(proc)
    return bound, notes


def launch_value(trace_rows, host, key):
    """Last export of key in this host's worker launch command, or a reason it cannot be read."""
    target = f"--dump-config-to /logs/{host}_config.json"
    rows = [(i, r) for i, r in enumerate(trace_rows, 1)
            if isinstance(r, list) and "-w" in r and r[r.index("-w") + 1] == host and r and target in str(r[-1])]
    if len(rows) != 1:
        return None, f"{len(rows)} launch rows for {host}"
    line, row = rows[0]
    parts = row[-1].split(" && ")
    execs = [j for j, t in enumerate(parts) if t.startswith("exec ") and "dynamo.sglang" in t and target in t]
    if execs != [len(parts) - 1]:
        return None, f"launch row {line}: payload does not end in one exec of dynamo.sglang with {target}"
    value, mentions = None, 0
    for t in parts[:-1]:
        m = re.fullmatch(r"export ([A-Za-z_][A-Za-z0-9_]*)=(.*)", t, re.S)
        if m and m[1] == key:
            value = shlex.split(m[2])[0] if m[2] else ""
            mentions += 1
        elif re.search(rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])", t):
            return None, f"launch row {line}: {key} is used outside a plain export"
    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])", parts[-1]):
        return None, f"launch row {line}: {key} appears in the exec command"
    return (value, f"launch row {line}, {mentions} export(s)") if value is not None else (None, f"launch row {line}: no export of {key}")


def prove(logs, hosts, expected, t0, capture_dir=None, launch_trace=None):
    """hosts: [(host, role)]; expected: role -> {key: value}. Returns the proof dict."""
    rows = None
    if launch_trace is not None and Path(launch_trace).is_file():
        rows = [json.loads(x) for x in Path(launch_trace).read_text().splitlines() if x.strip()]
    out = dict(status="PASS", hosts={}, counts={})
    for host, role in hosts:
        path = Path(logs) / f"{host}_config.json"
        h = out["hosts"][host] = dict(role=role, dump=str(path), entries={})
        if not path.is_file():
            h["error"] = "dump missing"
            out["status"] = "FAIL"
            continue
        env = {k: str(v) for k, v in (read_dump(path).get("environment") or {}).items()}
        cap, bound, cap_reason = None, [], "no capture"
        cfile = Path(capture_dir) / f"{host}.json" if capture_dir else None
        if cfile is not None and cfile.is_file():
            cap = json.loads(cfile.read_text())
            if cap.get("host") != host:
                cap_reason = f"capture host {cap.get('host')}"
            elif not (cap.get("captured_epoch", float("inf")) < t0 and cfile.stat().st_mtime < t0):
                cap_reason = "capture not before T0"
            else:
                bound, h["binding"] = bind(cap, env)
                cap_reason = f"{len(bound)} bound of {len(cap.get('processes', []))} captured" if bound else "no captured process bound to the dump"
            h["capture"] = dict(file=str(cfile), sha256=hashlib.sha256(cfile.read_bytes()).hexdigest(), state=cap_reason)
        procs = [p for p in cap.get("processes", [])] if bound else []
        for key, want in expected[role].items():
            dv = env.get(key)
            if dv is not None and dv != REDACTED:
                e = dict(state="PROVEN" if dv == want else "MISMATCH", source="dump", value=dv)
            elif dv is None and key.startswith(DUMP_PREFIXES):
                e = dict(state="MISSING", source="dump (its prefix is dumped, the name is absent)")
            elif bound:
                hs = [p.get("keys", {}).get(key) for p in procs]
                state = ("PROVEN" if all(x == sha(want) for x in hs) else
                         "MISSING" if any(x is None for x in hs) else "MISMATCH")
                e = dict(state=state, source=f"node environ sha256, {len(procs)} process(es)",
                         redacted_in_dump=dv == REDACTED)
            elif dv == REDACTED and rows is not None:
                value, why = launch_value(rows, host, key)
                e = dict(state="UNPROVEN" if value is None else "PROVEN" if value == want else "MISMATCH",
                         source=f"launch command ({why})", redacted_in_dump=True)
            else:
                e = dict(state="UNPROVEN", source=cap_reason, redacted_in_dump=dv == REDACTED)
            h["entries"][key] = e
            out["counts"][e["state"]] = out["counts"].get(e["state"], 0) + 1
            if e["state"] != "PROVEN":
                out["status"] = "FAIL"
    if rows is not None:
        out["launch_trace"] = dict(path=str(launch_trace), sha256=hashlib.sha256(Path(launch_trace).read_bytes()).hexdigest())
    return out
