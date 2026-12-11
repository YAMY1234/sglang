from pathlib import Path
import subprocess,time,hashlib,json
base=Path(__file__).resolve().parent
broker=Path('/home/yangminl/Documents/Projects/gpu-pool/bin')
lhr='/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/v1acc/fresh-captures'
rhea='/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/v2acc-b/captures'
manifest=base.parent/'v1acc-capture-manifest.json'
entries=[(row['sha256'],row['name']) for row in json.loads(manifest.read_text())['captures']]
(base/'evidence').mkdir(exist_ok=True)
last=0
for i in range(0,len(entries),2):
    batch=entries[i:i+2]
    names=' '.join(x[1] for x in batch)
    with (base/f'evidence/capture-pull-{i:02d}.err').open('wb') as err:
        data=subprocess.run([str(broker/'gpool-exec'),'lhr','--timeout','120','--',f'tar czf - -C {lhr} {names}'],stdout=subprocess.PIPE,stderr=err,check=True).stdout
    assert len(data)<16*1024*1024, len(data)
    time.sleep(max(0,31-(time.monotonic()-last)))
    check=' && '.join(f'test "$(sha256sum {rhea}/{name} | cut -d " " -f1)" = {sha}' for sha,name in batch)
    cmd=f'mkdir -p {rhea} && tar xzf - -C {rhea} && {check} && sha256sum '+ ' '.join(f'{rhea}/{n}' for _,n in batch)
    with (base/f'evidence/capture-upload-{i:02d}.err').open('wb') as err:
        p=subprocess.run([str(broker/'gpool-ssh'),'rhea',cmd],input=data,stdout=subprocess.PIPE,stderr=err,check=True)
    last=time.monotonic()
    del data
    with (base/'evidence/captures-rhea.sha256').open('ab') as out: out.write(p.stdout)
    print(json.dumps({'batch':i//2,'names':[n for _,n in batch],'sha256_verified':True,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}),flush=True)
print('TRANSFER_DONE',flush=True)
