#!/usr/bin/env python3
"""D1E pipeclean readout: greedy token ids (and logprobs) of each run vs the reference, and AL per run
(sum completion_tokens / sum spec_verify_ct). usage: pc_cmp.py REF.json RUN.json [RUN.json ...]"""
import json
import sys


def load(p):
    d = json.load(open(p))
    return d["tag"], {(x["kind"], x["i"]): x for x in d["probes"]}, d.get("boot_s")


def al(pr, kind):
    xs = [x for (k, _), x in pr.items() if k == kind and x.get("spec_verify_ct")]
    c = sum(x["completion_tokens"] for x in xs)
    v = sum(x["spec_verify_ct"] for x in xs)
    return round(c / v, 3) if v else None


rtag, ref, rboot = load(sys.argv[1])
print(f"REF {rtag} boot_s {rboot} AL greedy {al(ref, 'greedy')} t07 {al(ref, 't07')}")
for p in sys.argv[2:]:
    tag, run, boot = load(p)
    for kind in ("greedy", "t07"):
        keys = sorted(k for k in ref if k[0] == kind)
        same_ids = sum(1 for k in keys if k in run and run[k]["ids"] == ref[k]["ids"])
        same_lps = sum(1 for k in keys if k in run and run[k]["lps"] == ref[k]["lps"])
        first = []
        for k in keys:
            if k in run and run[k]["ids"] != ref[k]["ids"]:
                a, b = run[k]["ids"], ref[k]["ids"]
                j = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
                first.append(f"p{k[1]}@{j}")
        print(f"CMP {tag} vs {rtag} {kind}: ids equal {same_ids}/{len(keys)} logprobs equal {same_lps}/{len(keys)} "
              f"AL {al(run, kind)} (ref {al(ref, kind)}) first-diff {' '.join(first) or '-'} boot_s {boot}")
