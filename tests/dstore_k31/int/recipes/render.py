#!/usr/bin/env python3
"""Bind U8's offline recipe to the two integration branches; never contacts a cluster."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
U8 = HERE.parents[1] / "u8" / "recipes"
IMAGE_BASE = "afcd7d6b487a9cbe73e25941971b4cc107e6f9ae"
S_BASE = "63be4242235d8d54a4d2a79ba3b33f38b7f3447a"
NO7_BASE = "f74586a8b"
RUST_PIN = "18f0ac81a20ff6e5fa5798729e29eef53777155d"
# Passive P holder capacity is independent of D own-host byte allocation.
PASSIVE_HOLDER_SLOTS = "75"
D_FIXED_STATE_SLOTS = "75"
D_HOST_GIB = "16"
REMOTE = "/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/ds-bytepool2"
INHERITED_REMOTE = REMOTE.rsplit("/", 1)[0] + "/gbrig"


def bind_workspace(recipe):
    """Keep immutable artifact identities, with task-owned paths and package records."""
    bindings = {"root": REMOTE, "inherited_root": INHERITED_REMOTE,
                "extensions": [], "packages": []}
    for section, field, entries in (("extensions", "file", "extensions"),
                                    ("python_packages", "path", "packages")):
        for item in recipe.get(section, []):
            source = item[field]
            relative = Path(source).relative_to(INHERITED_REMOTE)
            destination = str(Path(REMOTE) / relative)
            bindings[entries].append({"source": source, "destination": destination})
            item[field] = destination
    return bindings


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def bind(atrium, sglang, out, *, byte_pool=False):
    spec = importlib.util.spec_from_file_location("u8_recipe", U8 / "render.py")
    u8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(u8)
    a, s = git(atrium, "rev-parse", "HEAD"), git(sglang, "rev-parse", "HEAD")
    assert git(atrium, "branch", "--show-current") == "yangminl/k31-dstore-m3"
    assert git(sglang, "branch", "--show-current") == "r1210-dstore-m3"
    subprocess.run(["git", "-C", str(atrium), "merge-base", "--is-ancestor", NO7_BASE, a], check=True)
    subprocess.run(["git", "-C", str(sglang), "merge-base", "--is-ancestor", S_BASE, s], check=True)
    u8.SOURCE = s
    policy = u8.validate_native_policy(sglang)
    recipe, contract = u8.build()
    workspace = bind_workspace(recipe)
    native = u8.read_yaml(U8 / "source-native-lhr.yaml")
    bind_workspace(native)  # dry-planner companion: identical native science, task-owned artifact paths
    dirty = {"atrium": bool(git(atrium, "status", "--porcelain")),
             "sglang": bool(git(sglang, "status", "--porcelain"))}
    artifact = f"{REMOTE}/artifacts/{a}"
    recipe["name"] = "ds-bytepool2-gb300-mechanism"
    recipe["extra_mount"] = [f"{artifact}/tree:/aria-atrium/tree:ro",
                             f"{artifact}/plugin_site:/aria-atrium/plugin_site:ro",
                             f"{artifact}/native:/aria-atrium/native:ro"]
    for role in recipe["roles"].values():
        role["env"].update({"ATRIUM_DSTORE": "1",
                           "ATRIUM_SGL_STATS_S": "5", "ATRIUM_SGL_D_REQ_LOG": "1",
                           "ATRIUM_SGL_P_VERDICT": "1", "ATRIUM_SGL_EXPORT_EPOCH": "1"})
        if not byte_pool:
            role["env"]["ATRIUM_DSTORE_STATE_POOL_SLOTS"] = D_FIXED_STATE_SLOTS
    # One PP8 instance spans both prefill hosts; hostname defaults split its membership.
    recipe["roles"]["prefill"]["env"].update({
        "ATRIUM_NAME": "dstore-prefill",
        "ATRIUM_DSTORE_STATE_POOL_SLOTS": PASSIVE_HOLDER_SLOTS,
        "ATRIUM_DSTORE_GATHER_LIBRARY": "/aria-atrium/native/libdcp_gather.so",
        "ATRIUM_DSTORE_STAGE_BLOCKS": "1536", "ATRIUM_DSTORE_STAGE_SLOTS": "2",
        "ATRIUM_SGL_ARENA_GIB": "0", "ATRIUM_DSTORE_P_HOST_GIB": "16"})
    recipe["roles"]["decode"]["env"].update({
        "ATRIUM_SGL_ARENA_GIB": "0", "ATRIUM_DSTORE_HOST_GIB": D_HOST_GIB,
        "ATRIUM_DSTORE_SELECTED_CUSTODY": "1",
        "SGLANG_KDA_SNAPSHOT_CAPACITY": "16"})
    if byte_pool:
        recipe["roles"]["decode"]["env"]["ATRIUM_DSTORE_BYTE_POOL"] = "1"
    directory = next(x for x in recipe["services"] if x["name"] == "atrium-directory")
    argv = directory["command"]
    argv[argv.index("--expect") + 1] = "16"
    argv += ["--set", "dstore=1"]
    if not byte_pool:
        argv += ["--set", f"state_pool_slots={D_FIXED_STATE_SLOTS}"]
    argv += ["--set", "lease_at_pick=1", "--set", "dstore_demote_finished=1",
             "--set", "lost_main_handover=1"]
    directory["placement"] = {"node": "head"}
    directory["command"] = ["bash", "-c", 'mkdir -p /logs/atrium && exec "$@"',
                            "atrium-directory", *argv]
    recipe["sbatch_directives"] = {
        "comment": "lead=kimi31pro-atrium-maxtput;task=ds-bytepool2-mechanism", "qos": "short"}
    recipe["slurm"] = {"time_limit": "01:50:00"}
    # The existing extension's entire crate, build inputs and Python binding are unchanged.
    # This proves source ABI identity; the launcher still verifies the inherited binary SHA.
    rust_paths = ["rust/sglang-radix-tree", "rust/Cargo.lock", "rust/Cargo.toml", "python/setup.py",
                  "python/sglang/srt/mem_cache/rust_tree_core", "python/sglang/srt/rust_extensions"]
    rust_diff = git(sglang, "diff", "--name-only", RUST_PIN, s, "--", *rust_paths)
    if rust_diff:
        raise ValueError("inherited Rust artifact requires rebuilding: " + rust_diff)
    assert "OPEN_" not in json.dumps(recipe)
    assert all(key not in role["env"] for role in recipe["roles"].values() for key in u8.REMOVED)
    assert recipe["roles"]["prefill"]["args"]["pipeline-parallel-size"] == 8
    dargs = recipe["roles"]["decode"]["args"]
    assert (dargs["tensor-parallel-size"], dargs["attn-dp-size"], dargs["dcp-size"]) == (8,2,4)
    out.mkdir(parents=True, exist_ok=True)
    patch = subprocess.check_output(["git", "-C", str(sglang), "diff", IMAGE_BASE, "--", "python/sglang"])
    (out / "sglang-image-to-int.patch").write_bytes(patch)
    contract.update({
        "schema": "dstore-int-recipe-contract/1", "classification": "desk-qualified mechanism recipe; no runtime measurement",
        "ready_to_boot": not any(dirty.values()), "working_tree_dirty": dirty,
        "atrium_branch": "yangminl/k31-dstore-m3", "atrium_no7_base": git(atrium, "rev-parse", NO7_BASE), "atrium_commit": a, "atrium_repository": str(atrium.resolve()),
        "atrium_followup_provenance": [
            {"commit": "d3dc42a07", "change": "defer FA GPU drops under open grants"},
            {"commit": "3015ae102", "change": "remove PP late wait for one-attention-rank stages"}],
        "sglang_branch": "r1210-dstore-m3", "sglang_commit": s, "sglang_repository": str(sglang.resolve()),
        "sglang_overlay": "sglang-image-to-int.patch", "overlay_base": IMAGE_BASE,
        "overlay_sha256": hashlib.sha256(patch).hexdigest(), "artifact_root": artifact,
        "workspace": workspace,
        "D_host_switch": {"env": "ATRIUM_DSTORE_BYTE_POOL", "default": 0,
                          "enabled": byte_pool},
        "native_rust_extension": {"commit": RUST_PIN, "compatibility_with_required_sglang": "identical crate/build/binding sources",
                                  "crate_tree": git(sglang,"rev-parse",s+":rust/sglang-radix-tree")},
        "mechanism_budgets": {"state_hbm_slots_per_D_member":16,"host_GiB_per_D_member":int(D_HOST_GIB),
                              "host_bytes_per_D_member":int(D_HOST_GIB) * (1 << 30),
                              "passive_holder_slots_per_P_rank":int(PASSIVE_HOLDER_SLOTS),
                              "P_staging_blocks":1536,"P_staging_slots":2,
                              "passive_host_GiB_per_P_rank":16,"passive_host_GiB_per_P_node":64,
                              "P_ranks_per_node":4,"legacy_host_GiB_per_P_rank":0},
        "D_host_budget_source": {
            "setting": "ATRIUM_DSTORE_HOST_GIB",
            "scope": "each D member's boot-registered " + ("byte pool" if byte_pool else "fixed state/KV regions"),
            "allocation": ("state and KV/index share page-sized chunks; complete units consume rounded bytes" if byte_pool
                           else "fixed state region plus the remaining host capacity for KV/index, as in m1"),
            "holders": ("metadata capacity derived from bytes and available packed holder words; no fixed state region" if byte_pool
                        else f"ATRIUM_DSTORE_STATE_POOL_SLOTS={D_FIXED_STATE_SLOTS}; directory state_pool_slots={D_FIXED_STATE_SLOTS}"),
            "native_state": "SGLANG_KDA_SNAPSHOT_CAPACITY controls HBM snapshots",
            "watermark": "own-host used and reserved bytes before passive P-host fallback"},
        "P_host_budget_source": {
            "setting": "ATRIUM_DSTORE_P_HOST_GIB", "scope": "each P rank's boot-registered flat host partition",
            "selection": "explicit 16 GiB mechanism budget per rank, four ranks on each P node",
            "accounting": "64 GiB per P node replaces passive capacity within the existing host budget; it is not added to the historical 1016 GiB budget",
            "legacy_arena": "ATRIUM_SGL_ARENA_GIB=0; no separate legacy P host arena is allocated",
            "staging": "1536 blocks x 2 slots are GPU working staging; boot host descriptor/notification rings remain separate and consume host headroom",
            "runtime": "actual host free space, NUMA placement and registration capacity must be checked at boot; this recipe makes no capacity measurement"},
        "open_seams": {"RETRY": "Q7 reopened; U7 retry/park and SGLang U8b held; pipeline P VOID fails only that request transfer, counted, with no requeue",
                       "RUNTIME": "GPU correctness, actual registration capacity, NIC ABI and measured costs require the next GB300 run"},
    })
    contract["requirements"]["demotion"] = [
        ("D HBM -> own D host byte pool (state and KV share capacity; completed idle units, by value; first tier)" if byte_pool
         else "D HBM -> own D host (completed idle units, by value; first tier)"),
        "D HBM -> P passive host with most free space by direct NIC WRITE (own-host high watermark; second tier)"]
    contract["requirements"]["P_host_role"] = "passive D-owned storage only; P never retains its own prefills"
    contract["requirements"]["host_to_host_relay"] = False
    contract["requirements"]["P_host_publication"] = "publish only after NIC WRITE completes; hold D HBM source until quiet settlement"
    contract["requirements"]["generation_scope"] = "all four DCP members and immutable state; per-member export epochs remain on"
    contract["requirements"]["void_rule"] = "failed P read fails that request transfer; peers proceed; nothing requeued"
    contract["requirements"]["run_counters"] = ["void_count", "failed_transfer_count", "verdict_waits", "verdict_wait_us",
        "dstore_d_host_demotions", "dstore_d_host_demotion_bytes",
        "dstore_p_host_demotions", "dstore_p_host_demotion_bytes",
        "dstore_p_host_write_failures", "dstore_p_host_write_aborts",
        "state_moves_d_host_completed", "state_moves_d_host_bytes",
        "state_moves_p_host_completed", "state_moves_p_host_bytes",
        "state_moves_p_host_failed", "state_moves_p_host_aborted", "state_moves_p_host_lost",
        "state_moves_p_host_reserve_failed", "state_p_host_node_<node>_used_bytes",
        "state_p_host_node_<node>_reserved_bytes", "state_p_host_reads", "state_p_host_read_bytes"]
    contract["requirements"]["lost_main_handover"] = "required: preserve leased host copies past a lost decode chain cut"
    contract["cost_ledger"] = {
        "P_VERDICT_and_epochs": "possible normal-path cost; no zero-cost claim",
        "GPU_read_dependency": "data/reconstruction/counter dependency remains before GPU consumers; no cost measurement in this desk task",
        "PP_late_wait": "removed for PP8 TP1 by 3015ae102; multi-rank-stage fallback remains outside this recipe",
        "PP_step_check": "one empty late-batch deque test per step (Atrium lead source audit)",
        "historical_PP_late_wait": "before removal: PP late wait present, measured 0 waits on GB300 PP4 (Atrium lead)"}
    checks = {"recipe_invariants":"PASS","policy":policy,"rust_source_abi":"PASS",
              "cluster_contact":False,"gpu_execution":False,"runtime_or_performance_claim":False}
    for name, value in (("dstore-lhr.yaml",recipe),("native-lhr.yaml",native),
                        ("integration-contract.json",contract),("checks.json",checks)):
        (out/name).write_text(json.dumps(value,indent=2)+"\n")
    print(f"PASS: integrated recipe, PP8/TP1 + TP8/DP2/DCP4, native64/logical256; ready_to_boot={contract['ready_to_boot']}")
    return recipe, contract


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atrium-repo", type=Path, default=Path.home() / "Documents/Projects/atrium-k31-bytepool")
    ap.add_argument("--sglang-repo", type=Path, default=HERE.parents[3])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--byte-pool", action="store_true",
                    help="enable ATRIUM_DSTORE_BYTE_POOL=1; default keeps the m1 fixed state region")
    args=ap.parse_args()
    bind(args.atrium_repo,args.sglang_repo,args.out,byte_pool=args.byte_pool)


if __name__=="__main__":
    main()
