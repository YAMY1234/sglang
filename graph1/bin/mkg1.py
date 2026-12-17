"""mkg1.py (run in the lane dir): GRAPH1 items on M15 (cde51381) + fork q38fn-rubin-graph1 fc8e259a, overlay graph1-39471fb5
(= m15fa-8150a350 + 8 files, IBYTECMP fff414d0..fc8e259a PASS 25/25) on M12 sqsh fff414d. Boot = topx/items/m15.env (73 keys)
+ SGLANG_MTPENG2_FI_SO (A/B form) + SGLANG_GLUE5_KEEP=1. q38_ab arms R W V F X, SGLANG_Q38_AB_SHARE=1,2,3,4 (arms 1-4 replay
arm 0's graphs; only the launch structure differs):
  0 R served; 1 W GRAPH1=W; 2 V GRAPH1=V; 3 F GRAPH1=F; 4 X GLUE5_COMPOSE=3.
  g1x  one boot, tp4acc3.py G1c (16 prompts x 256, greedy, real verify) pinned per arm, MB_SEQ 0 1 2 3 4 0: ids + logprobs
       bitwise vs arm 0, verify counts equal; engaged GRAPH1_COMPOSE_ENGAGED mode=W/V/F x4 ranks.
  ab1  two boots, tp4mb.py, 93k x24 agentx, BLOCK 40, SEQ A 0,1,2,3,4,4,3,2,1,0 / B 0,3,1,4,2,2,4,1,3,0, no Kineto."""
import json
import re

base = re.search(r"MB_ENV_A='([^']*)'", open('topx/items/m15.env').read())[1]
assert 'SGLANG_Q38_AB' not in base and 'GLUE5' not in base and 'GRAPH1' not in base and len(base.split(';')) == 73
L = '/lustre/fsw/coreai_comparch_inferencex/yangminl'
Y = L + '/q38fn-rubin-solis'
FISO = f'{Y}/mtpeng2/fiso/fused_moe_trtllm_sm107_me2-bb52ac7c.so'
boot = f'{base};SGLANG_MTPENG2_FI_SO={FISO};SGLANG_GLUE5_KEEP=1'
ARMS = [{}, {'SGLANG_GRAPH1_COMPOSE': 'W'}, {'SGLANG_GRAPH1_COMPOSE': 'V'}, {'SGLANG_GRAPH1_COMPOSE': 'F'},
        {'SGLANG_GLUE5_COMPOSE': '3'}]


def ab(seq):
    return (f";SGLANG_Q38_AB_ARMS={json.dumps(ARMS, separators=(',', ':'))};SGLANG_Q38_AB_SHARE=1,2,3,4"
            f";SGLANG_Q38_AB_SEQ={seq};SGLANG_Q38_AB_BLOCK=40")


note = ("overlay graph1-39471fb5 = m15fa-8150a350 + fork YAMY1234/sglang q38fn-rubin-graph1 fc8e259a (IBYTECMP fff414d0..fc8e259a "
        "PASS 25/25) on M12 sqsh fff414d; m15.env keys + FI_SO + GLUE5_KEEP=1. Generator graph1/bin/mkg1.py.")
common = [f"MB_CFG='{L}/q38fn-solis/w4/gen/config-ll4tc1k1-rhea.yaml'", "MB_GRAPH_BS='1 2'",
          "MB_ARGS='max-running-requests=1'", "MB_B2='0'", "MB_OSL='2048'", "MB_ISL='93000'",
          f"MB_IMG='{L}/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh'", f"MB_FOV='{Y}/topx/ovl/graph1-39471fb5'",
          "MB_PROF_STEPS='0'"]
open('graph1/items/g1x.env', 'w').write('\n'.join(
    ['# GRAPH1 g1x (12-17): bitwise gate, one boot, G1c real greedy verify pinned per q38_ab arm R W V F X (MB_SEQ 0 1 2 3 4 0); '
     + note] + common +
    ["MB_ARMS='g+A'", "MB_REPS='0'", "MB_PY='tp4acc3.py'", "MB_BOOT_S='960'", "MB_G1='1'", "MB_REAL='1'", "MB_BN=''",
     "MB_SEQ='0 1 2 3 4 0'", f"MB_ENV_A='{boot}{ab('0')}'"]) + '\n')
open('graph1/items/ab1.env', 'w').write('\n'.join(
    ['# GRAPH1 ab1 (12-17): one-graph step timing, 2 boots, q38_ab R W V F X on shared captures (SHARE=1,2,3,4), SEQ A '
     '0,1,2,3,4,4,3,2,1,0 / B 0,3,1,4,2,2,4,1,3,0, BLOCK 40, 93k x24 agentx, no Kineto; ' + note] + common +
    ["MB_COLLAPSE='0'", "MB_ARMS='g+A,g+B'", "MB_REPS='24'",
     f"MB_ENV_A='{boot}{ab('0,1,2,3,4,4,3,2,1,0')}'",
     f"MB_ENV_B='{boot}{ab('0,3,1,4,2,2,4,1,3,0')}'"]) + '\n')
print('wrote graph1/items/g1x.env graph1/items/ab1.env')
