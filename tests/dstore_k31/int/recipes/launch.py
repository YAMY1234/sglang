#!/usr/bin/env python3
"""Stage the pinned branches and launch one GB300 mechanism arm in an existing claim.

Without --execute this prints a local plan only. It never allocates, renews,
releases or cancels a claim. Native compilation happens in the serving container.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
GPOOL=Path.home()/"Documents/Projects/gpu-pool/bin/gpool"
EXEC=GPOOL.with_name("gpool-exec")
IMAGE="/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh"
TASK_TAG="lead=kimi31pro-atrium-maxtput;task=ds-bytepool2"
SOURCE_TAG="lead=kimi31pro-atrium-maxtput;task=gbrig"
SOURCE_WS="WS=/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/$CLUSTER_USER/aria-op/r1210/gbrig"
TASK_WS=SOURCE_WS.rsplit("/", 1)[0]+"/ds-bytepool2"


def claim_gpu_ids(claim, claim_id, holder, nodes, actual_nodes):
    """Require this fixed whole-node shape; translate only gpool's documented node-major encoding."""
    if (claim.get("id") != claim_id or not claim.get("live") or claim.get("closing")
            or str(claim.get("job")) != holder or claim.get("nnodes") != 4 or claim.get("partial")):
        raise ValueError("live whole-four-node claim/holder mismatch")
    if len(actual_nodes) != 4 or set(actual_nodes) != set(nodes):
        raise ValueError("provided nodes differ from the live claim")
    ids = claim.get("gpus")
    # gpool/aba.py permits whole-node claims in local or node-major form. A subset
    # is never broadened: all four physical IDs on all four nodes must be granted.
    if ids not in ([0, 1, 2, 3], list(range(16))):
        raise ValueError("claim must own physical GPUs 0,1,2,3 on all four GB300 nodes")
    local = ids if len(ids) == 4 else ids[:4]
    return ",".join(map(str, local))


def attributed_aria(source, target):
    """Copy small launcher inputs into this task; leave the source lane and large mirrors untouched."""
    source, target = Path(source).resolve(), Path(target).resolve()
    if target == source or source in target.parents:
        raise ValueError("task-local ARIA copy must be outside its source lane")
    workload = Path("workloads/inferencex/gbrig-lhr")
    patches = {Path("infra/assets/holder/launch.py"): 2, workload / "workload.env": 1}
    replacements = {}
    for relative, count in patches.items():
        original = (source / relative).read_text()
        if original.count(SOURCE_TAG) != count:
            raise ValueError(f"ARIA attribution source changed: {relative}, expected {count} exact tags")
        replacements[relative] = original.replace(SOURCE_TAG, TASK_TAG)
        if relative == workload / "workload.env":
            if original.count(SOURCE_WS) != 1:
                raise ValueError("ARIA source workspace changed: expected one exact task workspace")
            replacements[relative] = replacements[relative].replace(SOURCE_WS, TASK_WS)
    submit_source = (source / "infra/submit.sh").read_text()
    remote_entry = 'cd "$exp"\n'
    if submit_source.count(remote_entry) != 1:
        raise ValueError("ARIA submission source changed: expected one remote experiment entry")
    replacements[Path("infra/submit.sh")] = submit_source.replace(
        remote_entry, 'export PYTHONDONTWRITEBYTECODE=1\n' + remote_entry)
    trees = [source / "infra", source / workload]
    size = sum(p.stat().st_size for tree in trees for p in tree.rglob("*") if p.is_file() and not p.is_symlink())
    if size >= 50 * 1024 * 1024:
        raise ValueError("task-local launcher inputs exceed the desktop 50 MiB artifact limit")
    for tree in trees:
        shutil.copytree(tree, target / tree.relative_to(source), dirs_exist_ok=True,
                        symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for relative, content in replacements.items():
        (target / relative).write_text(content)
    # The run's logs, histories and experiments start here, not through a source-lane symlink.
    run = target / "runs/gbrig-lhr"
    run.mkdir(parents=True, exist_ok=True)
    for name in ("account", "workload", "server", "model-config.json", "limits.env"):
        src = source / "runs/gbrig-lhr" / name
        if src.is_file():
            shutil.copy2(src, run / name)
    for name in ("src", "recipes"):
        src = source / "runs/gbrig-lhr" / name
        dst = run / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src, target_is_directory=True)
    receipt = {"source": str(source), "task_tag": TASK_TAG, "copied_input_bytes": size,
               "replacements": {str(path): count for path, count in patches.items()}}
    (target / "dstore-launcher-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return target


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rendered",type=Path,required=True)
    ap.add_argument("--aria-root",type=Path,required=True)
    ap.add_argument("--claim",required=True)
    ap.add_argument("--holder",required=True)
    ap.add_argument("--nodes",required=True)
    ap.add_argument("--name",default="ds-bytepool2-mechanism")
    ap.add_argument("--execute",action="store_true")
    args=ap.parse_args()
    manifest=json.loads((args.rendered/"integration-contract.json").read_text())
    if not manifest["ready_to_boot"]:
        raise ValueError("rendered recipe is not ready; rerender clean integrated branch commits")
    patch=args.rendered/manifest["sglang_overlay"]
    if hashlib.sha256(patch.read_bytes()).hexdigest()!=manifest["overlay_sha256"]:
        raise ValueError("source patch differs from its rendered binding")
    nodes=args.nodes.split(',')
    if len(nodes)!=4 or len(set(nodes))!=4:
        raise ValueError("exactly four distinct claim nodes required, ordered P,P,D,D")
    root=manifest['artifact_root']
    extension=json.loads((args.rendered/'dstore-lhr.yaml').read_text())['extensions'][0]
    local_gpus="0,1,2,3"  # fixed required shape in plan-only mode; execution derives it from the fresh grant
    claim=None
    if args.execute:
        claim=json.loads(subprocess.check_output([str(GPOOL),"--cluster","lhr","show",args.claim,"--json"],text=True,stdin=subprocess.DEVNULL))
        actual=subprocess.check_output([str(EXEC),"lhr","--timeout","30","--",
                                       "scontrol show hostnames "+shlex.quote(claim['nodelist'])],text=True,stdin=subprocess.DEVNULL).splitlines()
        local_gpus=claim_gpu_ids(claim,args.claim,args.holder,nodes,actual)
    task_aria=args.rendered.resolve()/"aria-ds-bytepool2"
    native_cmd=["srun",f"--jobid={args.holder}","--account=coreai_comparch_inferencex","--overlap","--nodes=1","--ntasks=1","-w",nodes[0],
                f"--comment={TASK_TAG}",
                "--export=ALL,GPOOL_CLAIM,GPOOL_GPUS,CUDA_VISIBLE_DEVICES",
                f"--container-image={IMAGE}","--no-container-entrypoint","--no-container-mount-home",
                f"--container-mounts={root}:{root}","python3","-B",f"{root}/prepare_native.py",
                "--artifact-root",root]
    remote_build="env "+shlex.join([f"GPOOL_CLAIM={args.claim}",f"GPOOL_GPUS={local_gpus}",
                                     f"CUDA_VISIBLE_DEVICES={local_gpus}","OMP_NUM_THREADS=4"])+" "+shlex.join(native_cmd)
    submit=["bash",str(task_aria/"infra/submit.sh"),"gbrig-lhr",
            str((args.rendered/"dstore-lhr.yaml").resolve()),args.name,"--claim",args.claim,
            "--nodelist",args.nodes,"--overlay",str(patch.resolve()),
            "--expect","ds-bytepool2; own-host and passive P-host D-store PASS mechanism; no injected failures; not y"]
    env={**os.environ,"OMP_NUM_THREADS":"4","ARIA_ITER_WARM":"1","ARIA_ITER_RECORD":"0",
         "ARIA_ITER_WARMUP_PER_LANE":"1","ARIA_AB_DURATION":"600","ARIA_OVERLAY_NODE_LOCAL":"1",
         "GPOOL_GPUS":local_gpus,"ARIA_ROOT":str(task_aria),"WORKLOAD":"inferencex/gbrig-lhr",
         "GBRIG_STRICT_BUDGET":"1","PYTHONDONTWRITEBYTECODE":"1"}
    print(json.dumps({"execute":args.execute,"atrium":manifest['atrium_commit'],
                      "sglang":manifest['sglang_commit'],"artifact_root":root,
                      "native_build":remote_build,"submit":submit,"task_tag":TASK_TAG,
                      "aria_source":str(args.aria_root.resolve()),"task_local_aria":str(task_aria),
                      "claim_gpu_ids":None if claim is None else claim['gpus'],
                      "node_local_gpu_ids":local_gpus},indent=2),flush=True)
    if not args.execute:
        return
    attributed_aria(args.aria_root,task_aria)
    workspace={**manifest['workspace'], "harness": (task_aria/'infra/HARNESS').read_text().strip()[:12],
               "image": IMAGE, "source_commit": manifest['overlay_base']}
    repo=Path(manifest['atrium_repository'])
    source=subprocess.check_output(["git","-C",str(repo),"archive","--format=tar","--prefix=tree/",
                                    manifest['atrium_commit'],"atrium","standalone/dcp_gather","pyproject.toml"])
    bundle=io.BytesIO()
    with tarfile.open(fileobj=bundle,mode='w:gz') as dst:
        with tarfile.open(fileobj=io.BytesIO(source),mode='r:') as src:
            for info in src:
                dst.addfile(info,src.extractfile(info) if info.isfile() else None)
        for name,data in (("prepare_native.py",(HERE/'prepare_native.py').read_bytes()),
                          ("prepare_workspace.py",(HERE/'prepare_workspace.py').read_bytes()),
                          ("workspace-plan.json",json.dumps(workspace,indent=2).encode()),
                          ("integration-contract.json",json.dumps(manifest,indent=2).encode())):
            info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644
            dst.addfile(info,io.BytesIO(data))
    remote_unpack="mkdir -p "+shlex.quote(root)+" && tar -xzf - -C "+shlex.quote(root)
    subprocess.run([str(EXEC),"lhr","--timeout","120","--",remote_unpack],input=bundle.getvalue(),check=True)
    prepare=shlex.join(["python3","-B",f"{root}/prepare_workspace.py","--plan",f"{root}/workspace-plan.json"])
    subprocess.run([str(EXEC),"lhr","--timeout","120","--",prepare],check=True,stdin=subprocess.DEVNULL)
    verify="printf '%s  %s\\n' "+shlex.join([extension['sha256'],extension['file']])+" | sha256sum -c -"
    subprocess.run([str(EXEC),"lhr","--timeout","30","--",verify],check=True,stdin=subprocess.DEVNULL)
    subprocess.run([str(EXEC),"lhr","--timeout","600","--",remote_build],check=True,stdin=subprocess.DEVNULL)
    subprocess.run(submit,env=env,check=True,stdin=subprocess.DEVNULL)


if __name__=="__main__":
    main()
