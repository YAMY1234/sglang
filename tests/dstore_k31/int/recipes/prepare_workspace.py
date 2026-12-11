#!/usr/bin/env python3
"""Prepare small task-owned launch metadata on LHR; never copy or rebuild large assets."""
import argparse
import json
from pathlib import Path
import subprocess


def link_input(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.exists():
        raise FileNotFoundError(f"required inherited asset is absent: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise ValueError(f"task asset link differs from its source: {destination}")
    elif destination.exists():
        raise ValueError(f"task asset destination is not the expected link: {destination}")
    else:
        destination.symlink_to(source, target_is_directory=source.is_dir())


def prepare(plan):
    root, inherited = Path(plan["root"]), Path(plan["inherited_root"])
    if root == inherited or inherited in root.parents or root in inherited.parents:
        raise ValueError("task workspace and inherited workspace must be separate")
    run = Path("runs/gbrig-lhr")
    harness = plan["harness"]
    if len(harness) != 12 or any(c not in "0123456789abcdef" for c in harness):
        raise ValueError("harness must be its exact twelve-character source revision")
    for entries in (plan["extensions"], plan["packages"]):
        for entry in entries:
            Path(entry["source"]).relative_to(inherited)
            Path(entry["destination"]).relative_to(root)
    config = inherited / run / harness / "srtslurm.yaml"
    package_records = []
    for entry in plan["packages"]:
        source, destination = Path(entry["source"]), Path(entry["destination"])
        record = json.loads((source.parent / "aria-package.json").read_text())
        if record["path"] != str(source):
            raise ValueError(f"inherited package record path differs: {source}")
        record["path"] = str(destination)
        package_records.append((entry, record))
    # Inputs are immutable links; client caches, holder state, repository metadata
    # and experiment/log directories remain task-owned. No setup or source-lane write.
    for directory in (root / "repos", root / "holders", root / "jit-store", root / run / "client"):
        if directory.is_symlink():
            raise ValueError(f"mutable task directory must not be a symlink: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    link_input(inherited / run / "bench", root / run / "bench")
    link_input(inherited / run / harness / "assets", root / run / harness / "assets")
    # setup.sh's config normally contains site/model/image fields only. Rebind any
    # workspace paths in a source-specific extra field into this task's namespace.
    (root / run / harness / "srtslurm.yaml").write_text(
        config.read_text().replace(str(inherited), str(root)))
    image = Path(plan["image"]).name
    link_input(inherited / "image-cache" / image, root / "image-cache" / image)
    link_input(inherited / "image-cache" / (image + ".aria-image"),
               root / "image-cache" / (image + ".aria-image"))
    for entry in plan["extensions"]:
        link_input(entry["source"], entry["destination"])
        link_input(entry["source"] + ".manifest.json", entry["destination"] + ".manifest.json")
    for entry, record in package_records:
        source, destination = Path(entry["source"]), Path(entry["destination"])
        link_input(source, destination)
        for leaf in ("files.sha256", record["source"].rsplit("/", 1)[-1]):
            link_input(source.parent / leaf, destination.parent / leaf)
        (destination.parent / "aria-package.json").write_text(json.dumps(record, indent=2) + "\n")
    # A private Git directory borrows only immutable objects. ARIA config/locks and
    # any future fetched objects belong here, never through a shared repo symlink.
    source_repo, repo = inherited / "repos/sglang", root / "repos/sglang"
    if repo.is_symlink() or (repo / ".git").is_symlink():
        raise ValueError("task source repository must own its Git metadata")
    objects = subprocess.check_output(["git", "-C", str(source_repo), "rev-parse", "--path-format=absolute",
                                       "--git-path", "objects"], text=True).strip()
    subprocess.run(["git", "-C", str(source_repo), "cat-file", "-e", plan["source_commit"] + "^{commit}"], check=True)
    if not (repo / ".git").exists():
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
    alternates = repo / ".git/objects/info/alternates"
    if alternates.exists() and alternates.read_text() != objects + "\n":
        raise ValueError("task repository has a different inherited object store")
    alternates.write_text(objects + "\n")
    (root / "workspace-receipt.json").write_text(json.dumps(plan, indent=2) + "\n")
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, required=True)
    args = ap.parse_args()
    print("DSTORE_WORKSPACE_READY", prepare(json.loads(args.plan.read_text())), flush=True)


if __name__ == "__main__":
    main()
