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
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
GPOOL=Path.home()/"Documents/Projects/gpu-pool/bin/gpool"
EXEC=GPOOL.with_name("gpool-exec")
IMAGE="/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rendered",type=Path,required=True)
    ap.add_argument("--aria-root",type=Path,required=True)
    ap.add_argument("--claim",required=True)
    ap.add_argument("--holder",required=True)
    ap.add_argument("--nodes",required=True)
    ap.add_argument("--name",default="ds-int-mechanism")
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
    native_cmd=["srun",f"--jobid={args.holder}","--overlap","--nodes=1","--ntasks=1","-w",nodes[0],
                "--comment=lead=kimi31pro-atrium-maxtput;task=ds-int-native-build",
                "--export=ALL,GPOOL_CLAIM,GPOOL_GPUS,CUDA_VISIBLE_DEVICES",
                f"--container-image={IMAGE}","--no-container-entrypoint","--no-container-mount-home",
                f"--container-mounts={root}:{root}","python3","-B",f"{root}/prepare_native.py",
                "--artifact-root",root]
    remote_build="env "+shlex.join([f"GPOOL_CLAIM={args.claim}","GPOOL_GPUS=0,1,2,3","CUDA_VISIBLE_DEVICES=0,1,2,3"])+" "+shlex.join(native_cmd)
    submit=["bash",str(args.aria_root.resolve()/"infra/submit.sh"),"gbrig-lhr",
            str((args.rendered/"dstore-lhr.yaml").resolve()),args.name,"--claim",args.claim,
            "--nodelist",args.nodes,"--overlay",str(patch.resolve()),
            "--expect","ds-int; own-host D-store PASS mechanism; no injected failures; not y"]
    env={**os.environ,"OMP_NUM_THREADS":"4","ARIA_ITER_WARM":"1","ARIA_ITER_RECORD":"0",
         "ARIA_ITER_WARMUP_PER_LANE":"1","ARIA_AB_DURATION":"600","ARIA_OVERLAY_NODE_LOCAL":"1",
         "GPOOL_GPUS":"0,1,2,3"}
    print(json.dumps({"execute":args.execute,"atrium":manifest['atrium_commit'],
                      "sglang":manifest['sglang_commit'],"artifact_root":root,
                      "native_build":remote_build,"submit":submit},indent=2),flush=True)
    if not args.execute:
        return
    claim=json.loads(subprocess.check_output([str(GPOOL),"--cluster","lhr","show",args.claim,"--json"],text=True))
    if not claim.get('live') or claim.get('closing') or str(claim.get('job'))!=args.holder or claim.get('nnodes')!=4:
        raise ValueError("live four-node claim/holder mismatch")
    actual=subprocess.check_output([str(EXEC),"lhr","--timeout","30","--",
                                   "scontrol show hostnames "+shlex.quote(claim['nodelist'])],text=True).splitlines()
    if set(actual)!=set(nodes):
        raise ValueError("provided nodes differ from the live claim")
    repo=Path(manifest['atrium_repository'])
    source=subprocess.check_output(["git","-C",str(repo),"archive","--format=tar","--prefix=tree/",
                                    manifest['atrium_commit'],"atrium","standalone/dcp_gather","pyproject.toml"])
    bundle=io.BytesIO()
    with tarfile.open(fileobj=bundle,mode='w:gz') as dst:
        with tarfile.open(fileobj=io.BytesIO(source),mode='r:') as src:
            for info in src:
                dst.addfile(info,src.extractfile(info) if info.isfile() else None)
        for name,data in (("prepare_native.py",(HERE/'prepare_native.py').read_bytes()),
                          ("integration-contract.json",json.dumps(manifest,indent=2).encode())):
            info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644
            dst.addfile(info,io.BytesIO(data))
    remote_unpack="mkdir -p "+shlex.quote(root)+" && tar -xzf - -C "+shlex.quote(root)
    subprocess.run([str(EXEC),"lhr","--timeout","120","--",remote_unpack],input=bundle.getvalue(),check=True)
    verify="printf '%s  %s\\n' "+shlex.join([extension['sha256'],extension['file']])+" | sha256sum -c -"
    subprocess.run([str(EXEC),"lhr","--timeout","30","--",verify],check=True)
    subprocess.run([str(EXEC),"lhr","--timeout","600","--",remote_build],check=True)
    subprocess.run(submit,env=env,check=True)


if __name__=="__main__":
    main()
