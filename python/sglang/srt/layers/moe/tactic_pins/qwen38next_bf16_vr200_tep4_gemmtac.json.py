{
 "_metadata": {
  "gpu": "NVIDIA VR NVL72",
  "sm": "10.7",
  "layout": "TEP4 decode (tp 4, no DP attention)",
  "image": "qwen38-fn-vr200-55aa6ae (M20)",
  "measured": "gemmd1 gmb.py: CUDA graphs, 48 calls on rotating real layer weights, with and without a 32 MiB neighbour kernel between calls; M 16 / 20 keys = qwen38next_bf16_gb300_tep4_gemmtac.json.py",
  "in_server": "TEP4 decode on M20 (cap 6, graphs 1 2 3 4 6), separate boots, 2 nodes: B3 -0.190 ms/step vs the GB300 table (M=12 keys), B6 -0.01, B1/B2/B4 within 0.01"
 },
 "entries": [
  {
   "m": 12,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 16,
   "note": "shgu_tp4: stock cuBLAS split-K + splitKreduce (2 kernels)"
  },
  {
   "m": 12,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 16,
   "note": "index_qk: stock cuBLAS split-K + splitKreduce (2 kernels)"
  },
  {
   "m": 12,
   "n": 2560,
   "k": 1536,
   "kind": "mid",
   "plan": [
    8,
    4,
    8,
    0,
    16
   ],
   "mpad": 16,
   "note": "outproj_tp4 (attn o_proj + GDN out_proj, 48 calls): gemmd1 mb2 mid:8,4,8,0,16/16 3.857 us nbr / 2.403 chain vs served cuBLAS nvjet 32x64 split-K + splitKreduce 5.62 / 5.21"
  },
  {
   "m": 16,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "shgu_tp4: mid:mp32:ks8:st8:l20 2.161 us vs stock 4.732 (cublas)"
  },
  {
   "m": 16,
   "n": 512,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "router: mid:mp32:ks8:st8:l20 2.161 us vs stock 4.614 (cublas)"
  },
  {
   "m": 16,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    10,
    0,
    16
   ],
   "mpad": 32,
   "note": "idx: mid:mp32:ks8:st10:l20 2.202 us vs stock 4.822 (cublas)"
  },
  {
   "m": 16,
   "n": 2560,
   "k": 1536,
   "kind": "mid",
   "plan": [
    3,
    4,
    8,
    0,
    16
   ],
   "mpad": 16,
   "note": "outproj_tp4: mid:mp16:ks3:st8:l20 2.494 us vs stock 3.774 (cublas)"
  },
  {
   "m": 16,
   "n": 3584,
   "k": 2560,
   "kind": "warp_splitk",
   "tactic": [
    32,
    16,
    256,
    8,
    2
   ],
   "note": "qkv_tp4: wk:(32, 16, 256, 8, 2) 3.906 us vs stock 4.238 (tgv-default)"
  },
  {
   "m": 16,
   "n": 4096,
   "k": 2560,
   "kind": "warp_splitk",
   "tactic": [
    32,
    16,
    256,
    8,
    2
   ],
   "note": "qkvx_tp4: wk:(32, 16, 256, 8, 2) 4.286 us vs stock 4.512 (tgv-default)"
  },
  {
   "m": 16,
   "n": 4120,
   "k": 2560,
   "kind": "tgv",
   "tactic": 18,
   "note": "gdnin_tp4_ref: tgv:18 4.596 us vs stock 6.036 (cublas)"
  },
  {
   "m": 20,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "shgu_tp4: mid:mp32:ks8:st8:l20 2.182 us vs stock 4.755 (cublas)"
  },
  {
   "m": 20,
   "n": 512,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    8,
    1,
    16
   ],
   "mpad": 32,
   "note": "router: mid:mp32:ks8:st8:l21 2.179 us vs stock 4.768 (cublas)"
  },
  {
   "m": 20,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    10,
    1,
    16
   ],
   "mpad": 32,
   "note": "idx: mid:mp32:ks8:st10:l21 2.226 us vs stock 4.741 (cublas)"
  },
  {
   "m": 20,
   "n": 2560,
   "k": 1536,
   "kind": "mid",
   "plan": [
    3,
    4,
    10,
    1,
    16
   ],
   "mpad": 32,
   "note": "outproj_tp4: mid:mp32:ks3:st10:l21 2.577 us vs stock 3.927 (cublas)"
  },
  {
   "m": 20,
   "n": 3584,
   "k": 2560,
   "kind": "tgv",
   "tactic": 21,
   "note": "qkv_tp4: tgv:21 4.428 us vs stock 4.825 (tgv-default)"
  },
  {
   "m": 20,
   "n": 4096,
   "k": 2560,
   "kind": "tgv",
   "tactic": 21,
   "note": "qkvx_tp4: tgv:21 4.618 us vs stock 5.398 (tgv-default)"
  },
  {
   "m": 20,
   "n": 4120,
   "k": 2560,
   "kind": "tgv",
   "tactic": 21,
   "note": "gdnin_tp4_ref: tgv:21 4.642 us vs stock 6.610 (cublas)"
  },
  {
   "m": 24,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "shgu_tp4: stock cuBLAS"
  },
  {
   "m": 24,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "index_qk: stock cuBLAS"
  },
  {
   "m": 28,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "shgu_tp4: stock cuBLAS"
  },
  {
   "m": 28,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "index_qk: stock cuBLAS"
  },
  {
   "m": 32,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "shgu_tp4: stock cuBLAS"
  },
  {
   "m": 32,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "index_qk: stock cuBLAS"
  },
  {
   "m": 36,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 48,
   "note": "shgu_tp4: stock cuBLAS"
  },
  {
   "m": 36,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 48,
   "note": "index_qk: stock cuBLAS"
  },
  {
   "m": 40,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 48,
   "note": "shgu_tp4: stock cuBLAS"
  },
  {
   "m": 40,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 48,
   "note": "index_qk: stock cuBLAS"
  },
  {
   "m": 44,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 48,
   "note": "shgu_tp4: stock cuBLAS"
  },
  {
   "m": 44,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 48,
   "note": "index_qk: stock cuBLAS"
  },
  {
   "m": 48,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 48,
   "note": "shgu_tp4: stock cuBLAS"
  },
  {
   "m": 48,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    10,
    4,
    8,
    0,
    16
   ],
   "mpad": 48,
   "note": "index_qk: stock cuBLAS"
  }
 ]
}
