"""CPU-only launch contract: no cluster calls, native compilation or SGLang imports."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


spec = importlib.util.spec_from_file_location("dstore_int_launch", Path(__file__).parent / "recipes/launch.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
spec = importlib.util.spec_from_file_location("dstore_workspace", Path(__file__).parent / "recipes/prepare_workspace.py")
workspace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workspace)
spec = importlib.util.spec_from_file_location("dstore_render", Path(__file__).parent / "recipes/render.py")
render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render)
NODES = ["p0", "p1", "d0", "d1"]


def whole_claim():
    return {"id": "claim", "job": "123", "live": True, "closing": False,
            "nnodes": 4, "gpus": list(range(16))}


@pytest.mark.parametrize("ids", [[0, 1, 2, 3], list(range(16))])
def test_whole_claim_preserves_the_granted_node_local_ids(ids):
    claim = {**whole_claim(), "gpus": ids.copy()}
    before = json.dumps(claim)
    assert launch.claim_gpu_ids(claim, "claim", "123", NODES, list(reversed(NODES))) == "0,1,2,3"
    assert json.dumps(claim) == before


@pytest.mark.parametrize("change", [
    {"gpus": [0, 1]}, {"gpus": [4, 5, 6, 7]}, {"partial": True},
    {"nnodes": 8}, {"id": "other"}, {"live": False}, {"closing": True},
])
def test_claim_refuses_substitution_or_an_incomplete_grant(change):
    with pytest.raises(ValueError):
        launch.claim_gpu_ids({**whole_claim(), **change}, "claim", "123", NODES, NODES)


def test_claim_refuses_a_different_node_set():
    with pytest.raises(ValueError, match="nodes differ"):
        launch.claim_gpu_ids(whole_claim(), "claim", "123", NODES, ["p0", "p1", "d0", "d2"])


def test_plan_only_contacts_nothing_and_names_attributed_task_copy(tmp_path, monkeypatch, capsys):
    rendered = tmp_path / "rendered"
    rendered.mkdir()
    patch = b"source patch"
    (rendered / "source.patch").write_bytes(patch)
    manifest = {"ready_to_boot": True, "sglang_overlay": "source.patch",
                "overlay_sha256": hashlib.sha256(patch).hexdigest(),
                "artifact_root": "/remote/artifacts/atrium", "atrium_commit": "a", "sglang_commit": "s"}
    (rendered / "integration-contract.json").write_text(json.dumps(manifest))
    (rendered / "dstore-lhr.yaml").write_text(json.dumps({"extensions": [{}]}))
    def forbidden(*args, **kwargs):
        pytest.fail("plan-only launch performed an external call or staged files")
    monkeypatch.setattr(launch.subprocess, "check_output", forbidden)
    monkeypatch.setattr(launch.subprocess, "run", forbidden)
    monkeypatch.setattr(launch, "attributed_aria", forbidden)
    monkeypatch.setattr(sys, "argv", ["launch", "--rendered", str(rendered), "--aria-root", str(tmp_path / "source"),
                                     "--claim", "claim", "--holder", "123", "--nodes", ",".join(NODES)])
    launch.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["task_tag"] == launch.TASK_TAG and plan["claim_gpu_ids"] is None
    assert plan["node_local_gpu_ids"] == "0,1,2,3"
    assert plan["submit"][1] == str(rendered / "aria-ds-bytepool2/infra/submit.sh")
    assert "--comment=" + launch.TASK_TAG in plan["native_build"]
    assert not (rendered / "aria-ds-bytepool2").exists()


def aria_source(root):
    holder = root / "infra/assets/holder/launch.py"
    workload = root / "workloads/inferencex/gbrig-lhr/workload.env"
    holder.parent.mkdir(parents=True)
    workload.parent.mkdir(parents=True)
    holder.write_text((launch.SOURCE_TAG + "\n") * 2)
    (root / "infra/submit.sh").write_text('cd "$exp"\n')
    workload.write_text('SLURM_COMMENT="' + launch.SOURCE_TAG + '"\n' + launch.SOURCE_WS + '\n')
    run = root / "runs/gbrig-lhr"
    (run / "src").mkdir(parents=True)
    (run / "workload").write_text("inferencex/gbrig-lhr\n")
    (run / "events.jsonl").write_text("existing lane history\n")
    return holder, workload, run


def test_aria_attribution_copy_changes_only_known_task_literals(tmp_path):
    source, target = tmp_path / "source", tmp_path / "task"
    holder, workload, run = aria_source(source)
    original = holder.read_text(), workload.read_text()
    assert launch.attributed_aria(source, target) == target
    assert (holder.read_text(), workload.read_text()) == original
    assert (target / holder.relative_to(source)).read_text().count(launch.TASK_TAG) == 2
    assert (target / workload.relative_to(source)).read_text().count(launch.TASK_TAG) == 1
    assert launch.TASK_WS in (target / workload.relative_to(source)).read_text()
    assert launch.SOURCE_WS not in (target / workload.relative_to(source)).read_text()
    assert (target / "infra/submit.sh").read_text() == 'export PYTHONDONTWRITEBYTECODE=1\ncd "$exp"\n'
    assert (target / "runs/gbrig-lhr/src").is_symlink()
    assert not (target / "runs/gbrig-lhr/events.jsonl").exists()
    assert (run / "events.jsonl").read_text() == "existing lane history\n"


def test_changed_aria_attribution_source_refuses_before_copy(tmp_path):
    source, target = tmp_path / "source", tmp_path / "task"
    holder, _, _ = aria_source(source)
    holder.write_text(holder.read_text() + launch.SOURCE_TAG)
    with pytest.raises(ValueError, match="expected 2 exact tags"):
        launch.attributed_aria(source, target)
    assert not target.exists()


def test_workspace_binding_keeps_artifact_identity_and_records_exact_sources():
    recipe = {"extensions": [{"file": render.INHERITED_REMOTE + "/assets/ext.so", "sha256": "exact"}],
              "python_packages": [{"path": render.INHERITED_REMOTE + "/packages/pkg/module", "tree_sha256": "exact"}]}
    bindings = render.bind_workspace(recipe)
    assert recipe["extensions"][0] == {"file": render.REMOTE + "/assets/ext.so", "sha256": "exact"}
    assert recipe["python_packages"][0]["tree_sha256"] == "exact"
    assert bindings["packages"] == [{"source": render.INHERITED_REMOTE + "/packages/pkg/module",
                                       "destination": render.REMOTE + "/packages/pkg/module"}]
    with pytest.raises(ValueError):
        render.bind_workspace({"extensions": [{"file": "/unexpected/ext.so"}]})


@pytest.mark.parametrize("byte_pool", [None, False, True], ids=["default", "off", "on"])
def test_render_requires_handover_and_per_member_verdict_epochs(tmp_path, monkeypatch, byte_pool):
    atrium, sglang = tmp_path / "atrium", Path(__file__).resolve().parents[3]

    def git(repo, *args):
        if args == ("branch", "--show-current"):
            return "yangminl/k31-dstore-m3" if repo == atrium else "r1210-dstore-m3"
        if args == ("rev-parse", "HEAD"):
            return "atrium-sha" if repo == atrium else "sglang-sha"
        if args[0] == "rev-parse":
            return "source-identity"
        if args[0] in ("status", "diff"):
            return ""
        pytest.fail(f"unexpected git call: {args}")

    def check_output(argv, **kwargs):
        if argv[3] == "show":
            return (sglang / argv[4].split(":", 1)[1]).read_text()
        assert argv[3:] == ["diff", render.IMAGE_BASE, "--", "python/sglang"]
        return b"source patch"

    def run(argv, **kwargs):
        assert argv[3:5] == ["merge-base", "--is-ancestor"]

    monkeypatch.setattr(render, "git", git)
    monkeypatch.setattr(render.subprocess, "check_output", check_output)
    monkeypatch.setattr(render.subprocess, "run", run)
    arm = {} if byte_pool is None else {"byte_pool": byte_pool}
    recipe, contract = render.bind(atrium, sglang, tmp_path / "rendered", **arm)
    command = next(service["command"] for service in recipe["services"]
                   if service["name"] == "atrium-directory")
    settings = [command[i + 1] for i, value in enumerate(command) if value == "--set"]
    assert settings.count("lost_main_handover=1") == 1
    assert not any(value == "lost_main_handover=0" for value in settings)
    for role in recipe["roles"].values():
        assert role["env"]["ATRIUM_SGL_P_VERDICT"] == "1"
        assert role["env"]["ATRIUM_SGL_EXPORT_EPOCH"] == "1"
        if not byte_pool:
            assert "ATRIUM_DSTORE_BYTE_POOL" not in role["env"]
            assert role["env"]["ATRIUM_DSTORE_STATE_POOL_SLOTS"] == "75"
    assert contract["ready_to_boot"]
    prefill = recipe["roles"]["prefill"]
    assert prefill["env"]["ATRIUM_DSTORE_P_HOST_GIB"] == "16"
    assert prefill["env"]["ATRIUM_SGL_ARENA_GIB"] == "0"
    assert "ATRIUM_DSTORE_P_HOST_GIB" not in recipe["roles"]["decode"]["env"]
    assert recipe["roles"]["decode"]["env"]["ATRIUM_DSTORE_SELECTED_CUSTODY"] == "1"
    assert "ATRIUM_DSTORE_SELECTED_CUSTODY" not in prefill["env"]
    assert command[command.index("--expect") + 1] == "16"  # partitions use existing P rank membership
    decode_env = recipe["roles"]["decode"]["env"]
    assert decode_env["ATRIUM_DSTORE_HOST_GIB"] == "16"
    assert decode_env["SGLANG_KDA_SNAPSHOT_CAPACITY"] == "16"
    assert prefill["env"]["ATRIUM_DSTORE_STATE_POOL_SLOTS"] == "75"
    assert "ATRIUM_DSTORE_BYTE_POOL" not in prefill["env"]
    assert not any(setting.startswith("dstore_byte_pool=") for setting in settings)
    assert contract["D_host_switch"] == {"env": "ATRIUM_DSTORE_BYTE_POOL", "default": 0,
                                        "enabled": bool(byte_pool)}
    host_budget = contract["D_host_budget_source"]
    assert host_budget["setting"] == "ATRIUM_DSTORE_HOST_GIB"
    if byte_pool:
        assert decode_env["ATRIUM_DSTORE_BYTE_POOL"] == "1"
        assert "ATRIUM_DSTORE_STATE_POOL_SLOTS" not in decode_env
        assert not any(setting.startswith("state_pool_slots=") for setting in settings)
        assert "share page-sized chunks" in host_budget["allocation"]
        assert "available packed holder words" in host_budget["holders"]
    else:
        assert settings.count("state_pool_slots=75") == 1
        assert "fixed state region" in host_budget["allocation"]
        assert host_budget["holders"] == "ATRIUM_DSTORE_STATE_POOL_SLOTS=75; directory state_pool_slots=75"
        assert contract["requirements"]["demotion"][0] == (
            "D HBM -> own D host (completed idle units, by value; first tier)")
    budgets = contract["mechanism_budgets"]
    assert budgets["host_bytes_per_D_member"] == 16 * (1 << 30)
    assert budgets["passive_holder_slots_per_P_rank"] == 75
    ranks_per_node = prefill["gpus"] // prefill["nodes"]
    assert budgets["P_ranks_per_node"] == ranks_per_node
    assert budgets["passive_host_GiB_per_P_node"] == 16 * ranks_per_node
    assert budgets["legacy_host_GiB_per_P_rank"] == 0
    assert "SECOND_HOST_TIER" not in contract["open_seams"]
    assert contract["requirements"]["host_to_host_relay"] is False
    assert "direct NIC WRITE" in contract["requirements"]["demotion"][1]
    assert "most free space" in contract["requirements"]["demotion"][1]
    assert contract["requirements"]["p_retain"] is False
    assert contract["requirements"]["p_offload"] is False
    assert "boot-registered" in contract["P_host_budget_source"]["scope"]
    assert contract["P_host_budget_source"]["setting"] == "ATRIUM_DSTORE_P_HOST_GIB"
    assert {"dstore_p_host_demotions", "dstore_p_host_write_failures", "state_p_host_reads",
            "state_p_host_node_<node>_used_bytes"} <= set(contract["requirements"]["run_counters"])
    assert contract["requirements"]["lost_main_handover"].startswith("required:")
    assert [item["commit"] for item in contract["atrium_followup_provenance"]] == ["d3dc42a07", "3015ae102"]
    assert contract["cost_ledger"]["PP_late_wait"].startswith("removed for PP8 TP1")
    assert contract["cost_ledger"]["historical_PP_late_wait"].startswith("before removal:")


@pytest.mark.parametrize("byte_pool", [False, True], ids=["default", "on"])
def test_render_cli_byte_pool_is_opt_in(tmp_path, monkeypatch, byte_pool):
    calls = []
    monkeypatch.setattr(render, "bind", lambda *args, **kwargs: calls.append((args, kwargs)))
    argv = ["render", "--out", str(tmp_path)] + (["--byte-pool"] if byte_pool else [])
    monkeypatch.setattr(sys, "argv", argv)
    render.main()
    assert calls == [((Path.home() / "Documents/Projects/atrium-k31-bytepool", render.HERE.parents[3], tmp_path),
                      {"byte_pool": byte_pool})]


def test_workspace_owns_mutable_state_and_rewrites_only_package_path(tmp_path, monkeypatch):
    inherited, root = tmp_path / "inherited", tmp_path / "task"
    harness, image = "0123456789ab", "model.sqsh"
    run = inherited / "runs/gbrig-lhr"
    (run / "bench").mkdir(parents=True)
    (run / harness / "assets").mkdir(parents=True)
    (run / harness / "srtslurm.yaml").write_text(f"gpus_per_node: 4\noutput: {inherited}/output\n")
    (inherited / "image-cache").mkdir()
    (inherited / "image-cache" / image).write_bytes(b"image")
    (inherited / "image-cache" / (image + ".aria-image")).write_text("digest=exact\n")
    extension = inherited / "assets/ext.so"
    extension.parent.mkdir()
    extension.write_bytes(b"extension")
    extension.with_name(extension.name + ".manifest.json").write_text('{"sha256":"exact"}\n')
    package = inherited / "packages/pkg/module"
    package.mkdir(parents=True)
    (package / "module.py").write_text("pass\n")
    record = {"path": str(package), "source": "https://files.pythonhosted.org/pkg.whl",
              "tree_sha256": "exact", "wheel_sha256": "exact"}
    (package.parent / "aria-package.json").write_text(json.dumps(record))
    (package.parent / "files.sha256").write_text("exact  module/module.py\n")
    (package.parent / "pkg.whl").write_bytes(b"wheel")
    objects = inherited / "repos/sglang/.git/objects"
    objects.mkdir(parents=True)
    before = {str(p.relative_to(inherited)): p.read_bytes() for p in inherited.rglob("*") if p.is_file()}
    def git_run(argv, **kwargs):
        if argv[1] == "init":
            (Path(argv[-1]) / ".git/objects/info").mkdir(parents=True)
        else:
            assert argv[:3] == ["git", "-C", str(inherited / "repos/sglang")]
            assert argv[3:] == ["cat-file", "-e", "source-commit^{commit}"]
    monkeypatch.setattr(workspace.subprocess, "check_output", lambda *a, **k: str(objects) + "\n")
    monkeypatch.setattr(workspace.subprocess, "run", git_run)
    destination_package = root / package.relative_to(inherited)
    plan = {"root": str(root), "inherited_root": str(inherited), "harness": harness,
            "image": "/exact/image-cache/" + image, "source_commit": "source-commit",
            "extensions": [{"source": str(extension), "destination": str(root / "assets/ext.so")}],
            "packages": [{"source": str(package), "destination": str(destination_package)}]}
    assert workspace.prepare(plan) == root
    assert json.loads((destination_package.parent / "aria-package.json").read_text()) == {
        **record, "path": str(destination_package)}
    assert destination_package.is_symlink()
    assert (root / "runs/gbrig-lhr" / harness / "srtslurm.yaml").read_text() == (
        f"gpus_per_node: 4\noutput: {root}/output\n")
    for path in ("holders", "jit-store", "repos", "runs/gbrig-lhr/client", "repos/sglang/.git"):
        assert (root / path).is_dir() and not (root / path).is_symlink()
    assert (root / "repos/sglang/.git/objects/info/alternates").read_text() == str(objects) + "\n"
    after = {str(p.relative_to(inherited)): p.read_bytes() for p in inherited.rglob("*") if p.is_file()}
    assert after == before
