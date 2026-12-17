#!/usr/bin/env python3
"""QSA17 S4 rung 2 rig (1 GPU, container as fsel_rig.py, kernels from srt/.../qsa/fan_s4.py mounted by tkq17.sh):
the id fan-out from the select cluster to 132 early-launched attention CTAs (4 rows x 33 splits), Lamport against PDL.

Per round (fan_s4.round_): epoch bump -> producer cluster (P CTAs; launch_dependents at entry, spin --spin ns so the
consumers are resident and polling, then publish) -> 132 consumer CTAs (PDL). Consumer c reads NW words written by
producer c % P.
  LAM  epoch-tagged words, consumers poll (no griddepcontrol.wait before the ids)
  PDL  plain words, consumers read after griddepcontrol.wait (the served split-K hand-off)
Forms P:NW:PACK: P 4 = FSEL's shape (one selector CTA a row writes its row's 33 consumers), P 16 = the MKB17 mock
(16 -> 132); NW 16 packed = 64 B (16-bit id | 16-bit tag), NW 32 / 64 64-bit = 256 / 512 B on the wire (32-bit id |
32-bit tag). --rounds rounds a form and arm: graphs of 50 rounds, replayed; forms and arms interleaved per replay.
Per round: latency of consumer c = its ready stamp - its producer's publish stamp; the round's median / p90 / max over
the 132 consumers, then medians over rounds. Also: consumers resident before the publish (entry stamp), bad words.
Kill lines (qsa17/README.md §3, MKB17 rung 2): literal: LAM per-round max <= 0.5 us (median over rounds) at the
primary forms 4:32:0 and 16:32:0; economic: LAM max - PDL max <= -0.15 us. Kill if both miss.
usage: fan_rig.py --out RUNDIR [--forms 4:16:1,4:32:0,16:16:1,16:32:0,16:64:0] [--rounds 400] [--spin 3000]"""
import argparse
import json
import os
import statistics as st
import sys
import time

import torch

Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
sys.path.insert(0, Y + "/bin")
from rigserved import served  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--forms", default="4:16:1,4:32:0,16:16:1,16:32:0,16:64:0")
ap.add_argument("--rounds", type=int, default=400)
ap.add_argument("--spin", type=int, default=3000)
a = ap.parse_args()
served("PDL", "verify split-K takes its block ids after griddepcontrol.wait on the top-k grid (M15 sglang cde51381, "
       "SGLANG_QSA12_QKF=1 after SGLANG_TOPK1_OPT=2 SBI); LAM is the S4 candidate")

from sglang.srt.layers.attention.qsa import fan_s4 as FN  # noqa: E402

dev = torch.device("cuda")
torch.cuda.set_device(0)
GR = 50  # rounds a graph
PRIMARY = ("4:32:0", "16:32:0")


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))]


class Arm:
    def __init__(self, form, lam):
        p, nw, pack = form.split(":")
        self.p, self.nw, self.pack, self.lam = int(p), int(nw), pack == "1", lam
        self.buf = torch.zeros(FN.NCON * self.nw * (4 if self.pack else 8), dtype=torch.uint8, device=dev)
        self.ep = torch.zeros(1, dtype=torch.int32, device=dev)
        self.ts = torch.zeros(GR, FN.TS_W, dtype=torch.int64, device=dev)
        self.rows = []

    def run(self):
        for i in range(GR):
            FN.round_(self.buf, self.ep, self.ts[i], a.spin, self.p, self.nw, self.pack, self.lam)

    def capture(self, stream):
        with torch.cuda.stream(stream):
            self.run()
        torch.cuda.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g, stream=stream):
            self.run()
        torch.cuda.synchronize()

    def harvest(self):
        t = self.ts.cpu()
        for i in range(GR):
            pub = t[i, FN.TS_PUB:FN.TS_PUB + self.p].double()
            rdy = t[i, FN.TS_RDY:FN.TS_RDY + FN.NCON].double()
            ent = t[i, FN.TS_CEN:FN.TS_CEN + FN.NCON].double()
            lat = [(float(rdy[c]) - float(pub[c % self.p])) / 1000.0 for c in range(FN.NCON)]
            early = sum(1 for c in range(FN.NCON) if float(ent[c]) < float(pub[c % self.p]))
            self.rows.append({"med": st.median(lat), "p90": pct(lat, 0.9), "max": max(lat),
                              "span": (float(rdy.max()) - float(pub.min())) / 1000.0, "early": early,
                              "bad": int(t[i, FN.TS_BAD])})
        self.ts.zero_()

    def summary(self):
        r = self.rows[GR:] if len(self.rows) > GR else self.rows  # the first graph's rounds are warm-up
        return {k: round(st.median([x[k] for x in r]), 3) for k in ("med", "p90", "max", "span", "early")} | {
            "max_p90": round(pct([x["max"] for x in r], 0.9), 3), "bad": sum(x["bad"] for x in r), "n": len(r)}


def main():
    os.makedirs(a.out, exist_ok=True)
    print("FAN_SETUP gpu=%s host=%s sms=%d forms=%s rounds=%d spin=%d" % (
        torch.cuda.get_device_name(), os.uname().nodename, torch.cuda.get_device_properties(0).multi_processor_count,
        a.forms, a.rounds, a.spin), flush=True)
    stream = torch.cuda.Stream()
    forms = [f for f in a.forms.split(",") if f]
    arms = {(f, lam): Arm(f, lam) for f in forms for lam in (True, False)}
    t0 = time.time()
    for arm in arms.values():
        arm.capture(stream)
        arm.ts.zero_()
    print("FAN_COMPILED t=%.0fs" % (time.time() - t0), flush=True)
    keys = list(arms)
    for rep in range(-(-a.rounds // GR) + 1):
        for k in (keys if rep % 2 == 0 else keys[::-1]):
            arms[k].g.replay()
            torch.cuda.synchronize()
            arms[k].harvest()
    res = {}
    for f in forms:
        sl, sp = arms[(f, True)].summary(), arms[(f, False)].summary()
        res[f] = {"LAM": sl, "PDL": sp}
        print("FAN_RESULT form=%s arm=LAM us %s" % (f, sl), flush=True)
        print("FAN_RESULT form=%s arm=PDL us %s" % (f, sp), flush=True)
        dmax = sl["max"] - sp["max"]
        lit = sl["max"] <= 0.5
        eco = dmax <= -0.15
        print("FAN_LINE form=%s%s literal LAM max %.3f <= 0.5 %s | economic LAM-PDL max %.3f <= -0.15 %s -> %s" % (
            f, " (primary)" if f in PRIMARY else "", sl["max"], "MET" if lit else "MISSED", dmax,
            "MET" if eco else "MISSED", "PASS" if (lit or eco) and sl["bad"] == 0 else "KILL"), flush=True)
    json.dump({"meta": vars(a), "res": res,
               "rows": {"%s/%s" % (f, "LAM" if lam else "PDL"): arms[(f, lam)].rows for f, lam in keys}},
              open(os.path.join(a.out, "fan.json"), "w"))
    print("FAN_DONE", flush=True)


main()
