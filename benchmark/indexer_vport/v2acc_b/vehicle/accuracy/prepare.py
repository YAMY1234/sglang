#!/usr/bin/env python3
"""Filter the pinned registry pack on the cluster; never download its 55 MB source."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import time

PROMPTS_SHA = "0f8390b512b66ccf7d16aa2ed0e52e9f3bfa1e65b3b132692e1f416d1f671812"
META_SHA = "3f9cb1172f7eb84bea79d224f1fc823014d6b319db0904efc0ea43e20c828e34"
CLASSES = {"T1": 20, "T2": 29, "T3": 32, "L": 36}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    for name, expected in (("prompts.json", PROMPTS_SHA), ("prompts.meta.json", META_SHA)):
        if sha(a.source / name) != expected:
            raise SystemExit(f"source hash mismatch: {name}")
    meta = json.loads((a.source / "prompts.meta.json").read_text())
    selected = [q for q in meta["list"] if q["cls"] in CLASSES and 32768 <= q["tokens"] <= 131072]
    assert dict(collections.Counter(q["cls"] for q in selected)) == CLASSES
    ids = {q["id"] for q in selected}
    assert {"c12.t3", "c34.t3"} <= ids and len(ids) == 117
    data = json.loads((a.source / "prompts.json").read_text())
    data["prompts"] = [q for q in data["prompts"] if q["id"] in ids]
    used = {s for q in data["prompts"] for s in q["segs"]}
    data["segments"] = {k: v for k, v in data["segments"].items() if k in used}
    assert len(data["prompts"]) == 117
    for q in data["prompts"]:
        assert len([x for s in q["segs"] for x in data["segments"][s]]) == q["tokens"]
    meta = {"seed": meta["seed"], "list": selected, "source_prompts_sha256": PROMPTS_SHA,
            "source_meta_sha256": META_SHA, "filter": "cls in T1,T2,T3,L and 32768 <= tokens <= 131072",
            "unique_prompts": 117, "requests_per_arm": 250, "by_class": CLASSES}
    a.out.mkdir(parents=True, exist_ok=False)
    for name, obj in (("prompts.json", data), ("prompts.meta.json", meta)):
        (a.out / name).write_text(json.dumps(obj, separators=(",", ":")) + "\n")
    manifest = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source": str(a.source), "filter": meta["filter"], "unique_prompts": 117,
                "requests_per_arm": 250, "files": {name: sha(a.out / name)
                for name in ("prompts.json", "prompts.meta.json")},
                "source_files": {"prompts.json": PROMPTS_SHA, "prompts.meta.json": META_SHA}}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
