#!/usr/bin/env python3
"""Render future mechanism arms from integrated JSON recipes; never launch.

The u8 dry recipe deliberately contains OPEN_* values and is not accepted as
an integrated recipe. No-read is proved from zero read counters, never obtained
by disabling Atrium gen or its keeper.
"""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path


def render(dstore, native, plugin_dir, output_root, capture_start, capture_end):
    if "OPEN_" in json.dumps(dstore) or "OPEN_" in json.dumps(native):
        raise ValueError("resolve the recipe's OPEN integration seams before rendering runnable diagnostic arms")
    times = [datetime.fromisoformat(t.replace("Z", "+00:00")) for t in (capture_start, capture_end)]
    if any(t.tzinfo is None for t in times) or times[1] <= times[0]:
        raise ValueError("capture timestamps require explicit offsets and end after start")
    if dstore["roles"]["decode"]["env"].get("ATRIUM_ROLE") != "gen":
        raise ValueError("D-store decode must retain gen role")
    variants = {}
    for kind, base in (("native", native), ("dstore", dstore)):
        for policy in ("prefill_start", "early"):
            value = copy.deepcopy(base)
            name = f"{kind}-{policy}-diagnostic"
            for role in ("prefill", "decode"):
                spec = value["roles"][role]
                spec.setdefault("args", {})["disaggregation-decode-allocation-policy"] = policy
                env = spec.setdefault("env", {})
                # Register the optional plugin in D worker processes only.
                if role == "decode":
                    plugins = [p for p in env.get("SGLANG_PLUGINS", "").split(",") if p]
                    if "dstore_mechanism_probe" not in plugins:
                        plugins.append("dstore_mechanism_probe")
                    env["SGLANG_PLUGINS"] = ",".join(plugins)
                    env["PYTHONPATH"] = plugin_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
                    env["DSTORE_MECHANISM_PROBE_DIR"] = f"{output_root}/{name}"
                    env["DSTORE_MECHANISM_PROBE_START"] = capture_start
                    env["DSTORE_MECHANISM_PROBE_END"] = capture_end
                    env["DSTORE_MECHANISM_PROBE_KEEPER"] = "1" if kind == "dstore" else "0"
                if kind == "dstore":
                    env["ATRIUM_LOG_DIR"] = f"{output_root}/{name}/rank-logs"
                    env["ATRIUM_SGL_D_REQ_LOG"] = "1"
            variants[name] = value
        value = copy.deepcopy(base)
        for role in ("prefill", "decode"):
            spec = value["roles"][role]
            spec.setdefault("args", {})["disaggregation-decode-allocation-policy"] = "prefill_start"
            env = spec.setdefault("env", {})
            if any(k.startswith("DSTORE_MECHANISM_PROBE_") for k in env) or "dstore_mechanism_probe" in env.get("SGLANG_PLUGINS", ""):
                raise ValueError("timing input recipe already contains diagnostic probe; provide clean integrated source")
            if kind == "dstore":
                env["ATRIUM_LOG_DIR"] = f"{output_root}/dstore-timing/rank-logs"
        variants[kind + "-timing"] = value
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dstore-ready", required=True)
    parser.add_argument("--native-ready", required=True)
    parser.add_argument("--plugin-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--capture-start", required=True)
    parser.add_argument("--capture-end", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        values = render(json.loads(Path(args.dstore_ready).read_text()), json.loads(Path(args.native_ready).read_text()),
                        args.plugin_dir, args.output_root, args.capture_start, args.capture_end)
        target = Path(args.out)
        target.mkdir(parents=True, exist_ok=True)
        for name, value in values.items():
            (target / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
