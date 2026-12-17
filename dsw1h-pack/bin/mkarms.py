#!/usr/bin/env python3
"""dsw1h: build the decode-only arms from the HA-ES Hecate render of one partition (copied in render/). Desk, CPU only.
Every arm = HA-ES decode env + HA-ESC's cap-112 delta (4 keys, so 112 per DP is reachable; same on every arm)
+ the rig keys below; only the SWITCHES rows differ between arms.
Writes arms/batch-<PART>/: <ARM>.env (KEY=VALUE, shell-quoted), decode.args (one line), mounts.txt, ENV-DIFF.txt, manifest.json.
usage: mkarms.py PACKDIR PART      (PART = xdr | spx: render/HA-ES-hecate-<PART>-config.yaml and HA-ESC-hecate-<PART>-config.yaml)"""
import json, shlex, sys
from pathlib import Path

P, PART = Path(sys.argv[1]), sys.argv[2]
assert PART in ("xdr", "spx"), PART
ESF = P / f"render/HA-ES-hecate-{PART}-config.yaml"
ES = json.loads(ESF.read_text())
ESC = json.loads((P / f"render/HA-ESC-hecate-{PART}-config.yaml").read_text())
assert ES["slurm"]["partition"] == ESC["slurm"]["partition"] == f"batch-{PART}", (ES["slurm"], ESC["slurm"])
WEIGHTS = "/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/models-src/kimi-k3.1-pro-hf-d9e99b0"
SWITCHES = {  # verified in ht3p1d-d (README section "Switches"); B = bitwise claims, C = B + NSPLIT (sum order unverified)
    "A": {},
    "B": {"SGLANG_K31_MOE_FRONT_MPREF": "1", "SGLANG_K31_FRONT_GRAPH_HI": "1", "SGLANG_K31_FRONT_GRAPH_MAXROWS": "128",
          "SGLANG_K31_DSAMETA_HOIST": "1", "SGLANG_DV2_DROPWIDE_TV": "4", "SGLANG_DV2_DWIN16_ZERO_EMPTY": "1"},
}
SWITCHES["C"] = {**SWITCHES["B"], "SGLANG_K31_WEXP_NSPLIT": "1", "SGLANG_K31_WEXP_S4NS": "1"}
RIG_ARGS = {"random-seed": 42}  # only for the greedy check's determinism (simulated acceptance draws from torch's RNG)

dec, decc = ES["roles"]["decode"], ESC["roles"]["decode"]
assert dec["nodes"] == 4 and dec["gpus"] == 16 and dec["workers"] == 1
env0, args0 = dict(dec["env"]), dict(dec["args"])
cap = {}  # HA-ESC minus HA-ES on the decode role: must be exactly the 4 cap keys
for sec, a, b in (("args", args0, decc["args"]), ("env", env0, decc["env"])):
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            cap[(sec, k)] = b.get(k)
assert sorted(cap) == [("args", "cuda-graph-bs-decode"), ("args", "cuda-graph-max-bs-decode"), ("args", "max-running-requests"),
                       ("env", "SGLANG_K31_DCP_VALUE_TC_CAP")], sorted(cap)
assert ES["extra_mount"] == ESC["extra_mount"]
for (sec, k), v in cap.items():
    (args0 if sec == "args" else env0)[k] = v
for arm in SWITCHES.values():
    for k in arm:
        assert k not in env0 or k == "SGLANG_K31_FRONT_GRAPH_MAXROWS", ("switch already set in HA-ES", k)
assert env0["SGLANG_K31_FRONT_GRAPH"] == "1" and env0["SGLANG_K31_MOE_FRONT_SPLITK"] == "1" and env0["SGLANG_K31_MOE_FRONT_2CTA"] == "1"
assert env0["K31_IDXK4_VARLEN"] == "1" and args0["dcp-size"] == 4 and env0["SGLANG_K31_WEXP_S4A4"] == "1"
assert args0["speculative-algorithm"] == "DFLASH" and args0["speculative-draft-attention-backend"] not in ("dsa", "nsa")
assert env0["SGLANG_SIMULATE_ACC_LEN"] == "3.681" and env0["SGLANG_DV2_AUXEARLY"] == "1"


def argline(a):
    out = []
    for k, v in a.items():
        if v is True:
            out.append("--" + k)
        elif v is False or v is None:
            continue
        elif isinstance(v, list):
            out += ["--" + k] + [str(x) for x in v]
        else:
            out += ["--" + k, str(v)]
    return " ".join(shlex.quote(x) for x in out)


out = P / "arms" / f"batch-{PART}"
out.mkdir(parents=True, exist_ok=True)
args = {**args0, **RIG_ARGS, "disaggregation-mode": "decode"}
assert "disaggregation-mode" not in args0 and "random-seed" not in args0
(out / "decode.args").write_text(argline(args) + "\n")
man = {"source_es": ESF.name, "source_es_sha": __import__("hashlib").sha256(ESF.read_bytes()).hexdigest(), "partition": f"batch-{PART}",
       "image": ES["model"]["container"], "weights": WEIGHTS, "arms": {}, "cap_delta": {f"{s}:{k}": (v if not isinstance(v, list) else f"list[{len(v)}]..{v[-1]}") for (s, k), v in cap.items()},
       "rig_args": RIG_ARGS}
for name, sw in SWITCHES.items():
    e = {**env0, **sw}
    (out / f"{name}.env").write_text("".join(f"{k}={shlex.quote(str(v))}\n" for k, v in sorted(e.items())))
    man["arms"][name] = {"env_keys": len(e), "switches": sw}
mounts = list(ES["extra_mount"]) + [f"{WEIGHTS}:/model:ro"]
(out / "mounts.txt").write_text(",".join(mounts) + "\n")
lines = [f"# env/args diff of every arm vs HA-ES decode (render/{ESF.name})",
         "ALL  args  " + " ".join(f"{k}: {args0.get(k) if not isinstance(args0.get(k), list) else 'list..'+str(args0[k][-1])} (HA-ES {dec['args'].get(k) if not isinstance(dec['args'].get(k), list) else 'list..'+str(dec['args'][k][-1])})" for s, k in cap if s == "args"),
         "ALL  env   SGLANG_K31_DCP_VALUE_TC_CAP: 672 (HA-ES 640)",
         "ALL  args  +--disaggregation-mode decode (srtctl adds it for the decode role) +--random-seed 42 (rig: check determinism)",
         "ALL  launch python3 -m sglang.launch_server behind ARIA_WORKER_LAUNCHER (served: dynamo.sglang); fake KV transfer (bootstrap 2.2.2.2)"]
for name, sw in SWITCHES.items():
    lines.append(f"{name}    env   " + (" ".join(f"{k}={v}" + (f" (HA-ES {env0[k]})" if k in env0 else "") for k, v in sw.items()) or "(none)"))
(out / "ENV-DIFF.txt").write_text("\n".join(lines) + "\n")
(out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
print(f"MKARMS_PASS part=batch-{PART} " + "arms=%s env_keys=%s args=%d mounts=%d" % (",".join(SWITCHES), [man["arms"][a]["env_keys"] for a in SWITCHES],
                                                             len(shlex.split((out / "decode.args").read_text())), len(mounts)))
