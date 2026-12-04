"""Build workload variants B, C, D, D2 and R on CPU (no GPU) and write them to the results volume.

    cd wt
    modal run build_workloads.py                       # builds B and C, prints summaries
    modal run build_workloads.py --variants D          # variant D (cross-user prefixes + sessions)
    modal run build_workloads.py --variants D2         # D2 (one system prompt + own history, request-mean 80%)
    modal run build_workloads.py --variants D2 --sys-share 0.60   # D2 with a 60% system-prompt share
    modal run build_workloads.py --variants B          # just B
    modal run build_workloads.py --variants R --trace-plan ../results/workloads/wR_cc256k_s0.plan.json
                                                       # R: replay of real Claude Code traces; the plan is
                                                       # made locally from the trace file (no tokenizer):
                                                       #   uv run --no-project python make_trace_plan.py <traces.jsonl>
    modal run build_workloads.py --variants "" --analyze-name w256_f4_s0  # theory for an existing file (read-only)
    modal run build_workloads.py --variants "" --replan-name wC_agentic_s32_s0  # refresh C's level plan

Outputs (never overwrites an existing file unless --force; refuses to touch the A workload):
    /results/workloads/wB_fixedprefix_n256_k6_s0.json   (+ .summary.json)
    /results/workloads/wC_agentic_s32_s0.json           (+ .summary.json)
    /results/workloads/wD_xshared_k4_s32_s0.json        (+ .summary.json)
    /results/workloads/wD2_sys65_s32_s0.json            (+ .summary.json; sys60 / sys70 with --sys-share)
    /results/workloads/wR_cc256k_s0.json                (+ .summary.json)
"""
from __future__ import annotations

import json
import os

import modal

WT_NAME = os.environ.get("WT_NAME", "wt-yangmin")
MODEL = "/models/Qwen/Qwen3.8-27B"
PROTECTED = {"w256_f4_s0"}  # variant A: used by every existing experiment

models = modal.Volume.from_name(f"{WT_NAME}-models")
results = modal.Volume.from_name(f"{WT_NAME}-results")
app = modal.App(f"{WT_NAME}-workloads")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("transformers>=4.57", "tokenizers", "pyarrow", "huggingface_hub[hf_xet]")
    .add_local_python_source("workload")
)


def _corpus() -> list[str]:
    """Same text source as modal_bench.prepare_workload (wikitext-103 train shard 0)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    f = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet", repo_type="dataset")
    texts = pq.read_table(f).column("text").to_pylist()
    chunks, cur = [], []
    for t in texts:
        cur.append(t)
        if len(cur) >= 40:
            chunks.append("".join(cur))
            cur = []
    return chunks


@app.function(image=image, volumes={"/models": models, "/results": results}, cpu=8, memory=32768, timeout=3600)
def build(variant: str, name: str, seed: int = 0, n: int = 256, families: int = 6, sessions: int = 32,
          force: bool = False, sys_share: float = 0.65, trace_plan: dict | None = None) -> dict:
    import workload

    assert name not in PROTECTED, f"refusing to write {name}"
    path = f"/results/workloads/{name}.json"
    if os.path.exists(path) and not force:
        raise FileExistsError(f"{path} exists; pass --force to rebuild")
    corpus = _corpus()
    if variant == "B":
        w = workload.build_b(MODEL, corpus, n=n, num_families=families, seed=seed)
    elif variant == "C":
        w = workload.build_c(MODEL, corpus, num_sessions=sessions, seed=seed)
    elif variant == "D":
        w = workload.build_d(MODEL, corpus, num_sessions=sessions, seed=seed)
    elif variant == "D2":
        w = workload.build_d2(MODEL, corpus, num_sessions=sessions, seed=seed, sys_share=sys_share)
    elif variant == "R":
        assert trace_plan is not None and trace_plan["seed"] == seed
        w = workload.build_r(MODEL, corpus, trace_plan)
    else:
        raise ValueError(variant)
    s = (workload.summarize_variant_r(w) if variant == "R" else
         workload.summarize_variant_d2(w) if variant == "D2" else
         workload.summarize_variant_d(w) if variant == "D" else workload.summarize_variant(w))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        # D copies each agent prefix into every task start (~7M pool ids): write it compactly
        json.dump(w, fh, **({"separators": (",", ":")} if variant in ("D", "D2", "R") else {}))
    with open(path.replace(".json", ".summary.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    results.commit()
    s["path"] = path
    s["bytes"] = os.path.getsize(path)
    return s


@app.function(image=image, volumes={"/results": results}, cpu=2, memory=16384, timeout=1800)
def analyze(name: str) -> dict:
    """Theoretical hit fractions of an existing workload file (read-only)."""
    import workload

    with open(f"/results/workloads/{name}.json") as fh:
        w = json.load(fh)
    if w.get("spec", {}).get("variant") == "R":
        return workload.summarize_variant_r(w)
    if w.get("spec", {}).get("variant") == "D2":
        return workload.summarize_variant_d2(w)
    if w.get("spec", {}).get("variant") == "D":
        return workload.summarize_variant_d(w)
    return workload.summarize_variant(w)


@app.function(image=image, volumes={"/results": results}, cpu=2, memory=16384, timeout=1800)
def replan(name: str) -> dict:
    """Variant C: recompute w["plan"] with the current workload.c_level_plan (deterministic in the
    file's sessions and seed, so this equals a fresh build) and rewrite the file and its summary."""
    import workload

    assert name not in PROTECTED, f"refusing to write {name}"
    path = f"/results/workloads/{name}.json"
    with open(path) as fh:
        w = json.load(fh)
    assert w["spec"].get("variant") == "C", "only variant C has a level plan"
    w["plan"] = workload.c_level_plan(w["sessions"], w["spec"]["seed"])
    s = workload.summarize_variant(w)
    with open(path, "w") as fh:
        json.dump(w, fh)
    with open(path.replace(".json", ".summary.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    results.commit()
    s["path"] = path
    return s


@app.local_entrypoint()
def main(variants: str = "B,C", seed: int = 0, force: bool = False, analyze_name: str = "", out_dir: str = "",
         replan_name: str = "", sys_share: float = 0.65, trace_plan: str = ""):
    outs = {}
    if analyze_name:
        outs[analyze_name] = analyze.remote(analyze_name)
    if replan_name:
        outs[replan_name] = replan.remote(replan_name)
    names = {"B": f"wB_fixedprefix_n256_k6_s{seed}", "C": f"wC_agentic_s32_s{seed}",
             "D": f"wD_xshared_k4_s32_s{seed}", "D2": f"wD2_sys{round(sys_share * 100)}_s32_s{seed}",
             "R": f"wR_cc256k_s{seed}"}
    tp = None
    if "R" in variants.split(","):
        assert trace_plan, "variant R needs --trace-plan (see make_trace_plan.py)"
        with open(trace_plan) as fh:
            tp = json.load(fh)
    calls = {v: build.spawn(v, names[v], seed=seed, force=force, sys_share=sys_share,
                            trace_plan=tp if v == "R" else None)
             for v in filter(None, variants.split(","))}
    for v, call in calls.items():
        outs[names[v]] = call.get()
    print(json.dumps(outs, indent=1))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for k, v in outs.items():
            with open(os.path.join(out_dir, f"{k}.summary.json"), "w") as fh:
                json.dump(v, fh, indent=1)
