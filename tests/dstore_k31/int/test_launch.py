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
    assert plan["submit"][1] == str(rendered / "aria-ds-int/infra/submit.sh")
    assert "--comment=" + launch.TASK_TAG in plan["native_build"]
    assert not (rendered / "aria-ds-int").exists()


def aria_source(root):
    holder = root / "infra/assets/holder/launch.py"
    workload = root / "workloads/inferencex/gbrig-lhr/workload.env"
    holder.parent.mkdir(parents=True)
    workload.parent.mkdir(parents=True)
    holder.write_text((launch.SOURCE_TAG + "\n") * 2)
    workload.write_text('SLURM_COMMENT="' + launch.SOURCE_TAG + '"\n')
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
