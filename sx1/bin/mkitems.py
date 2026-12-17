#!/usr/bin/env python3
"""mkitems.py (SX1 12-17, desktop, stdlib): render the MOER1 SX rung 3 items on M15.

  sx1/items/sxreg2.env  2-boot slot-swapped q38_ab REGISTRATION pair (lmh2/bin/mkreg2.py form = topx-m15nlc1's M15 pair):
                        boot = topx/items/m15.env (73 keys) + FI_SO (A/B form) + SGLANG_Q38_FCE_SX=0;
                        R = {SX: 0} (= M15), C = {SX: 1}; A = [C, R, C], B = [R, C, R]; 93k x24 agentx; read pairread ON = C.
  sx1/items/sxg1c.env   +acc G1c forward-logprob item (topx/items/m15acc.env form, tp4acc3.py, real verify, one boot):
                        boot = m15.env (73 keys, no FI_SO as m15acc) + SX=0; arms [C = {SX: 1}, R = {}], MB_SEQ 0 1 0 1,
                        passkey on arm 0 (C); gate g1pm.py position-matched (pos 0 = C vs pos 1 = R).
  sx1/items/sx1m15.extra  EXTRA mounts: the 4 files of YAMY1234/sglang q38fn-rubin-sx1-m15 3363aa53 (= cde51381 + SX)
                        over MB_FOV m15fa-8150a350 (which carries cde51381's q38fce_front / q38_fce / q38_ab; q38fce_tep is
                        the image's, = cde51381's) on the M12 sqsh fff414d.
  + preflight JSONs (env + mounts as tep4ab.sh makes them) for both."""
import hashlib
import json
import re
from pathlib import Path

LANE = Path("/home/yangminl/Documents/Projects/current/q38fn-rubin-solis")
Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
FOV = f"{Y}/topx/ovl/m15fa-8150a350"
OVL = f"{Y}/sx1/ovl/sx1m15-3363aa53"
SX = "SGLANG_Q38_FCE_SX"
X4 = ["python/sglang/kernels/ops/moe/q38fce_front.py", "python/sglang/kernels/ops/moe/q38fce_tep.py",
      "python/sglang/srt/layers/moe/moe_runner/q38_fce.py", "python/sglang/srt/model_executor/runner_backend/q38_ab.py"]
# m15fa-8150a350/FILES (as lmh2/bin/mkreg2.py)
FOV_FILES = """python/sglang/kernels/ops/gemm/dense_bf16_gemm_sm100_splitk.py
python/sglang/kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py
python/sglang/kernels/ops/gemm/hcpf_ard.py
python/sglang/kernels/ops/gemm/hcpf_splitk.py
python/sglang/kernels/ops/moe/q38fce_front.py
python/sglang/kernels/ops/q38_engaged.py
python/sglang/kernels/ops/trtllm_cute/moe_decode_front.py
python/sglang/srt/layers/attention/qsa/pool_decode_e4m3_qkf.py
python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
python/sglang/srt/layers/moe/moe_runner/decode_front.py
python/sglang/srt/layers/moe/moe_runner/q38_fce.py
python/sglang/srt/layers/moe/moe_runner/q38_mtp_moe.py
python/sglang/srt/layers/moe/qwen4_decode.py
python/sglang/srt/layers/q38_hcpf.py
python/sglang/srt/layers/quantization/unquant.py
python/sglang/srt/layers/vocab_parallel_embedding.py
python/sglang/srt/model_executor/runner_backend/q38_ab.py
python/sglang/srt/models/qwen4_exp.py""".split()


def envf(p):
    out = {}
    for ln in Path(p).read_text().splitlines():
        m = re.match(r"^(\w+)='(.*)'\s*$", ln)
        if m:
            out[m[1]] = m[2]
    return out


def keys(s):
    return dict(kv.split("=", 1) for kv in s.split(";") if kv)


def write(name, head, mb, env):
    lines = [f"# {h}" for h in head] + [f"{k}='{v}'" for k, v in mb.items()]
    lines += [f"MB_ENV_{t}='" + ";".join(f"{k}={v}" for k, v in e.items()) + "'" for t, e in env.items()]
    p = LANE / "sx1/items" / name
    p.write_text("\n".join(lines) + "\n")
    print(f"wrote {p.name} md5 {hashlib.md5(p.read_bytes()).hexdigest()[:8]}")


def pf(name, env):
    xd = {f"/sgl-workspace/sglang/{f}" for f in X4}
    mounts = [f"{FOV}/{f}:/sgl-workspace/sglang/{f}:ro" for f in FOV_FILES if f"/sgl-workspace/sglang/{f}" not in xd]
    mounts += [f"{OVL}/{f}:/sgl-workspace/sglang/{f}:ro" for f in X4]
    for t, e in env.items():
        (LANE / f"sx1/items/{name}-pf{t}.json").write_text(json.dumps(dict(env=e, args={}, mounts=mounts), indent=1) + "\n")


m15 = keys(envf(LANE / "topx/items/m15.env")["MB_ENV_A"])
assert len(m15) == 73 and SX not in m15
extra = ",".join(f"{OVL}/{f}:/sgl-workspace/sglang/{f}" for f in X4)
(LANE / "sx1/items/sx1m15.extra").write_text(extra + "\n")
code = ("Code: YAMY1234/sglang q38fn-rubin-sx1-m15 3363aa53 = M15 cde51381 + SX (4 files). M12 sqsh fff414d + MB_FOV "
        "m15fa-8150a350 + EXTRA sx1m15-3363aa53 (sx1/items/sx1m15.extra; base check: FOV q38fce_front / q38_fce / q38_ab "
        "= cde51381 sha1, image q38fce_tep = cde51381).")
eng = ("Engaged (all 4 ranks, both boots, else void): SGLANG_Q38_FCE_SX_ENGAGED D=10 Gr=202 rows=4 tk=1 (pub=1), "
       "Q38_FCE_CAPTURE_MISS 0, lockstep.")

# ---- registration pair
nlc = envf(LANE / "topx/items/m15nlc1.env")
fiso = keys(nlc["MB_ENV_B"])["SGLANG_MTPENG2_FI_SO"]
R, C = {SX: "0"}, {SX: "1"}
boot = dict(m15, SGLANG_MTPENG2_FI_SO=fiso, **{SX: "0"})
env = {t: dict(boot, SGLANG_Q38_AB_ARMS=json.dumps(v, separators=(",", ":"))) for t, v in
       {"A": [C, R, C], "B": [R, C, R]}.items()}
for t, e in env.items():
    assert set(e) - set(m15) == {"SGLANG_MTPENG2_FI_SO", SX, "SGLANG_Q38_AB_ARMS"}, t
    assert all(e[k] == v for k, v in m15.items()), t
assert {k for k in env["A"] if env["A"][k] != env["B"][k]} == {"SGLANG_Q38_AB_ARMS"}
mb = {k: v for k, v in nlc.items() if not k.startswith("MB_ENV")}
mb["MB_FOV"] = FOV
assert mb["MB_ARMS"] == "g+A,g+B" and mb["MB_COLLAPSE"] == "0" and mb["MB_REPS"] == "24", mb
write("sxreg2.env", [
    "SX1 sx1-reg2 (12-17): MOER1 SX (shared gate_up on tensor cores in 10 dedicated FceFront CTAs), 2-boot slot-swapped",
    "q38_ab REGISTRATION pair on M15 (form: lmh2/bin/mkreg2.py = topx-m15nlc1).",
    code,
    "Boot = topx/items/m15.env (73 keys) + FI_SO (A/B form) + SGLANG_Q38_FCE_SX=0. Arms R = {SX: 0} (= M15), C = {SX: 1};",
    "A = [C,R,C], B = [R,C,R]; 93k x24 agentx. " + eng,
    "Read: topx/an/pairread.py (ON = C) on g_A/g_B server.log; kill if pooled C-R > -0.004 ms/step (MOER1 DESIGN 3.5).",
    "Generator: sx1/bin/mkitems.py."], mb, env)
pf("sxreg2", env)

# ---- G1c (m15acc form)
acc = envf(LANE / "topx/items/m15acc.env")
assert keys(acc["MB_ENV_A"]) == dict(m15, SGLANG_Q38_AB_ARMS='[{},{"SGLANG_MTPENG1_MOE":"0"}]')
genv = {"A": dict(m15, **{SX: "0"}, SGLANG_Q38_AB_ARMS=json.dumps([C, {}], separators=(",", ":")))}
gmb = {k: v for k, v in acc.items() if not k.startswith("MB_ENV")}
assert gmb["MB_PY"] == "tp4acc3.py" and gmb["MB_G1"] == "1" and gmb["MB_REAL"] == "1" and gmb["MB_FOV"] == FOV, gmb
gmb["MB_GATE_ARM"] = "0"
write("sxg1c.env", [
    "SX1 sx1-g1c (12-17): MOER1 SX +acc G1c forward-logprob gate (Q2: the shared gate_up partial sums change order).",
    code,
    "Form = topx/items/m15acc.env (tp4acc3.py, real verify, one boot, MB_SEQ 0 1 0 1): boot m15.env (73 keys, no FI_SO) +",
    "SGLANG_Q38_FCE_SX=0; arms [C = {SX: 1}, R = {} (= M15)]; passkey 15/15 on arm 0 (C).",
    "Gates: g1pm.py position-matched C vs R mean <= 0.026, p99 <= 0.35, first-div median >= 12 (C1 ladder bars,",
    "numerics/REPORT.md); real AL per arm within noise; 0 SIMULATE lines. " + eng,
    "Read: topx/m15/topx13/rd_m15acc.sh form (g1cmp.py + g1pm.py on RUN/results.jsonl). Generator: sx1/bin/mkitems.py."],
    gmb, genv)
pf("sxg1c", genv)
print("boot keys reg", len(env["A"]), "g1c", len(genv["A"]), "; arms A", env["A"]["SGLANG_Q38_AB_ARMS"], "B",
      env["B"]["SGLANG_Q38_AB_ARMS"], "g1c", genv["A"]["SGLANG_Q38_AB_ARMS"])
