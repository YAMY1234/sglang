#!/usr/bin/env python3
"""Run once inside the GB300 serving container, never on the desktop."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import tomllib


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact-root", type=Path, required=True)
    args=ap.parse_args()
    if platform.machine() != "aarch64":
        raise RuntimeError("this preparation belongs in the LHR aarch64 serving container")
    root=args.artifact_root
    tree=root/"tree"
    project=tomllib.loads((tree/"pyproject.toml").read_text())["project"]
    site=root/"plugin_site"
    dist=site/f"{project['name']}-{project['version']}.dist-info"
    dist.mkdir(parents=True,exist_ok=True)
    (dist/"METADATA").write_text(f"Metadata-Version: 2.1\nName: {project['name']}\nVersion: {project['version']}\n")
    ep=""
    for group,values in project["entry-points"].items():
        ep+=f"[{group}]\n"+"".join(f"{key} = {value}\n" for key,value in values.items())+"\n"
    (dist/"entry_points.txt").write_text(ep)
    native=root/"native"
    native.mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location("dcp_gather",tree/"standalone/dcp_gather/dcp_gather.py")
    gather=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gather)
    lib=native/"libdcp_gather.so"
    gather.build_shared_library(lib,arch="sm_103")
    receipt={"architecture":"sm_103","library_sha256":hashlib.sha256(lib.read_bytes()).hexdigest(),
             "source_sha256":hashlib.sha256((tree/"standalone/dcp_gather/dcp_gather.cu").read_bytes()).hexdigest(),
             "gpu_work":False,"build_only":True}
    (native/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("DSTORE_PREPARE_PASS",json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
