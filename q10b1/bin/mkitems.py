#!/usr/bin/env python3
"""mkitems.py OVL_NAME [SPLITS] (desktop; Q10B1): write q10b1/items/q10g1.env (RS timing gate, tep4ab.sh one-boot
q38_ab, 2-boot slot-swapped pair) and q10b1/items/q10rs1.env (RS functional + capture, tp4acc4 f9 form via tep4ab9.sh)
from topx/items/m13.env MB_ENV_A (the C1 served keys). SPLITS sets SGLANG_Q10_SDS_SPLITS (sdsrig BAR_C best_splits)."""
import os
import re
import sys

L = "/home/yangminl/Documents/Projects/current/q38fn-rubin-solis"
Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
ovl = sys.argv[1]
splits = sys.argv[2] if len(sys.argv) > 2 else ""
base = re.search(r"^MB_ENV_A='([^']*)'", open(f"{L}/topx/items/m13.env").read(), re.M).group(1)
assert "SGLANG_Q38_AB_ARMS" not in base and "SGLANG_Q10_SDS" not in base
CFG = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/w4/gen/config-ll4tc1k1-rhea.yaml"
IMG = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh"
FOV = f"{Y}/topx/ovl/{ovl}"
sp = f";SGLANG_Q10_SDS_SPLITS={splits}" if splits else ""
on, off = '{}', '{"SGLANG_Q10_SDS":"0"}'
g1 = f"""# Q10B1 q10g1 (submit only after q10b1-sdsrig1 PASS): H1 SDS in-server timing gate at C1 under rejection sampling
# (--speculative-use-rejection-sampling, T 1 / top-k 20 / top-p 0.95 requests, synthetic AL 2.32 from tp4mb). Base = topx/items/m13.env
# MB_ENV_A (C1 served keys) + SGLANG_Q10_SDS=1{sp}; image M12 sqsh + overlay {ovl}. One-boot q38_ab, 2 boots slot-swapped:
# A [SDS, stock RS, SDS], B [stock RS, SDS, stock RS]; ISL 93000 x 24 (as q10m12). Read with abtep.py; ENGAGED: Q10B1_SDS_ENGAGED
# mode=decode rs=1 and mode=extend rs=1 on 4 ranks, Q10B1_SDS_CAPTURE_MISS 0. Generator q10b1/bin/mkitems.py.
MB_CFG='{CFG}'
MB_GRAPH_BS='1 2'
MB_ARGS='max-running-requests=1;speculative-use-rejection-sampling=true'
MB_B2='0'
MB_OSL='2048'
MB_IMG='{IMG}'
MB_COLLAPSE='0'
MB_ARMS='g+A,g+B'
MB_FOV='{FOV}'
MB_ISL='93000'
MB_REPS='24'
MB_PROF_STEPS='0'
MB_ENV_A='{base};SGLANG_Q10_SDS=1{sp};SGLANG_Q38_AB_ARMS=[{on},{off},{on}]'
MB_ENV_B='{base};SGLANG_Q10_SDS=1{sp};SGLANG_Q38_AB_ARMS=[{off},{on},{off}]'
"""
rs1 = f"""# Q10B1 q10rs1 (after q10b1-sdsrig1 PASS; P2): H1 SDS functional under rejection sampling, real verify, tp4acc4 f9 form
# (as topx/items/f9rs13.env): arms [stock RS, SDS] by q38_ab; G1c greedy across arms (pred bitwise: greedy rows keep the
# argmax), real AL on 64 sampled chat requests per arm in order 0 1 0 1 (pred SDS AL within noise of stock RS, f9rs1 2.62-2.64),
# passkey 15/15 on the SDS arm (MB_GATE_ARM 1). Capture probe SGLANG_Q10_SDS_DUMP: 512 draft points per rank of the SDS arm
# -> {Y}/q10b1/cap/rs1/r<rank>.pt for sdsrig --cap. Image M12 sqsh + overlay {ovl}. Generator q10b1/bin/mkitems.py.
MB_CFG='{CFG}'
MB_ARMS='g+A'
MB_GRAPH_BS='1 2 4'
MB_REPS='0'
MB_B2='0'
MB_ISL='93000'
MB_OSL='2048'
MB_BOOT_S='960'
MB_G1='1'
MB_REAL='1'
MB_BN=''
MB_AL_N='64'
MB_PROF_STEPS='0'
MB_ARGS='max-running-requests=4;speculative-use-rejection-sampling=true'
MB_PY='tp4acc4.py'
MB_GATE_CONC='4'
MB_AL_SEQ='0 1 0 1'
MB_GATE='pk'
MB_GATE_ARM='1'
MB_SEQ='0 1 0 1'
MB_IMG='{IMG}'
MB_FOV='{FOV}'
MB_ENV_A='{base};SGLANG_Q10_SDS=0{sp};SGLANG_Q10_SDS_DUMP={Y}/q10b1/cap/rs1;SGLANG_Q38_AB_ARMS=[{{}},{{"SGLANG_Q10_SDS":"1"}}]'
"""
os.makedirs(f"{L}/q10b1/items", exist_ok=True)
for name, body in (("q10g1", g1), ("q10rs1", rs1)):
    open(f"{L}/q10b1/items/{name}.env", "w").write(body)
    print("wrote", name, len(body), "B")
