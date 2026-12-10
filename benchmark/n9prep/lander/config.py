"""Strict, dependency-free validation for the at-grant n9 config."""
import json
import re
from pathlib import Path

SWITCHES = {"SGLANG_DSA_PREFILL_H8", "SGLANG_K31_IDX_R1210"}

def keys(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    missing, extra = set(required) - obj.keys(), obj.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"missing fields {sorted(missing)}, unknown fields {sorted(extra)}")

def validate(c):
    keys(c, ("schema_version", "tag", "package", "warmup", "accuracy", "arms"))
    if c["schema_version"] != 1 or c["tag"] != "iter31r":
        raise ValueError("schema_version must be 1 and tag must be iter31r")
    p = c["package"]
    keys(p, ("worktree", "revision", "served_revision", "served_overlay_sha256", "remote_root"))
    if p["served_revision"] != "63be424223" or p["served_overlay_sha256"] != "376fdd3314241cf0":
        raise ValueError("served AK base/overlay must remain fixed")
    for field in ("worktree", "remote_root"):
        if not isinstance(p[field], str) or not p[field].startswith("/") or "\n" in p[field]:
            raise ValueError(f"package.{field} must be an absolute path")
    if not isinstance(p["revision"], str) or not re.fullmatch(r"[a-zA-Z0-9_.\-/]+", p["revision"]):
        raise ValueError("invalid package revision")
    if not p["remote_root"].startswith("/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/n9prep/"):
        raise ValueError("remote package must use task storage")
    keys(c["warmup"], ("mode",))
    if c["warmup"]["mode"] != "ak":
        raise ValueError("retain the usual AK warmup")
    keys(c["accuracy"], ("enabled", "pack", "reader", "order", "budget_seconds", "gates_timing"))
    a = c["accuracy"]
    if a["enabled"] is not True or a["gates_timing"] is not False:
        raise ValueError("accuracy must run and must not gate timing")
    if a["pack"] != "I2-ROW-v3-214" or a["reader"] != "i2_read3.py" or a["order"] != ["OFF1", "OFF2", "ON1", "ON2"]:
        raise ValueError("retain the I2 pack, reader, and two OFF/two ON repeats")
    if type(a["budget_seconds"]) is not int or not 60 <= a["budget_seconds"] <= 3600:
        raise ValueError("accuracy budget must be 60..3600 seconds")
    arms = c["arms"]
    if not isinstance(arms, list) or len(arms) != 4:
        raise ValueError("exactly three crossover windows and one c1040 window required")
    names = set()
    for i, arm in enumerate(arms):
        keys(arm, ("name", "concurrency", "seconds", "settle_seconds", "groups"))
        if not isinstance(arm["name"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", arm["name"]) or arm["name"] in names:
            raise ValueError("window names must be unique, safe identifiers")
        names.add(arm["name"])
        if arm["concurrency"] != (960 if i < 3 else 1040):
            raise ValueError("window concurrency must be 960,960,960,1040")
        if type(arm["seconds"]) is not int or not 60 <= arm["seconds"] <= 900:
            raise ValueError("timed window seconds must be 60..900")
        if type(arm["settle_seconds"]) is not int or arm["settle_seconds"] != 0:
            raise ValueError("settle seconds must be 0; transitions use engine acknowledgement boundaries")
        keys(arm["groups"], ("1", "2"))
        for g in ("1", "2"):
            s = arm["groups"][g]
            keys(s, ("SGLANG_DSA_PREFILL_H8",), ("SGLANG_K31_IDX_R1210",))
            if s["SGLANG_DSA_PREFILL_H8"] not in ("0", "1"):
                raise ValueError("H8 must be string 0 or 1")
            if "SGLANG_K31_IDX_R1210" in s and (not isinstance(s["SGLANG_K31_IDX_R1210"], str) or not re.fullmatch(r"[A-Za-z0-9_.:+-]{1,64}", s["SGLANG_K31_IDX_R1210"])):
                raise ValueError("indexer switch must be a nonempty implementation value")
    g = [x["groups"] for x in arms]
    if g[0] != g[2] or g[0]["1"] != g[1]["2"] or g[0]["2"] != g[1]["1"]:
        raise ValueError("first three windows must cross over and return: A/B/A per group")
    if [g[0][str(i)]["SGLANG_DSA_PREFILL_H8"] for i in (1,2)] != ["1", "0"]:
        raise ValueError("first H8 window must use group 1 ON / group 2 OFF")
    if g[3]["1"] != g[3]["2"]:
        raise ValueError("c1040 must use the same setting in both groups")
    return c

def read(path):
    return validate(json.loads(Path(path).read_text()))

if __name__ == "__main__":
    import sys
    c = read(sys.argv[1])
    print(json.dumps({"valid": True, "tag": c["tag"], "windows": len(c["arms"]), "timed_seconds": sum(a["seconds"] for a in c["arms"])}))
