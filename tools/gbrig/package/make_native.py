#!/usr/bin/env python3
"""Site-port the served AK recipe and remove Atrium for the GB300 native rig."""
import argparse, copy, json, pathlib, sys
sys.path.insert(0, '/usr/lib/python3/dist-packages')
import yaml
ROOT=pathlib.Path(__file__).resolve().parents[1]
BASE=pathlib.Path('/home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/boot1/inplace/stk/setak/recipes-rhea/A5bK3nP9H-c960-d505w4-fence-cow-ak.yaml')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--base', type=pathlib.Path, default=BASE)
parser.add_argument('--output-root', type=pathlib.Path, default=ROOT)
options=parser.parse_args()
BASE,ROOT=options.base,options.output_root
(ROOT/'package').mkdir(parents=True,exist_ok=True)
(ROOT/'evidence').mkdir(parents=True,exist_ok=True)
HA='/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op'
WS=HA+'/r1210/gbrig'
r=yaml.safe_load(BASE.read_text())
r['name']='gbrig-native-c480'
r['resources']['gpu_type']='gb300'
r['frontend']['placement']['node']='first_decode'
r['frontend'].pop('numa_bind', None)
p=r['roles']['prefill']; d=r['roles']['decode']
p.update(nodes=2,workers=1,gpus=8)
d.update(nodes=2,workers=1,gpus=8)
d['args'].update({'tensor-parallel-size':8,'ep-size':8,'attn-dp-size':2,'max-running-requests':232})
# GB300 pushplane cannot launch the Rubin 192-block wide-push path.
d['env']['SGLANG_OPT_K3_SP_TP4_WIDE_PUSH']='0'
off={'SGLANG_DSA_PREFILL_H8':'0','SGLANG_K31_IDX_R1210':'','SGLANG_M1_LINKER_COW_NO_WAIT':'0','SGLANG_M1_LINKER_FINISH_AT_RESULT':'0','SGLANG_K31_R1210_CTL_FILE':'','SGLANG_PP_F2_CTL_FILE':'','SGLANG_PP_F2_UAF_CHECK':'0'}
for role in r['roles'].values():
    role['env']={k:v for k,v in role['env'].items() if not k.startswith('ATRIUM_') and k!='PYTHONPATH'}
    role['env'].pop('K31PO_MX107',None)  # Explicit sm_107-only refusal on GB300.
    role['env'].update(off)
    role['env'].update({'UCX_NET_DEVICES':'mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1','UCX_TLS':'rc,ud,sm,self,cuda_copy','UCX_MEM_MMAP_HOOK_MODE':'none'})
    role['args']['speculative-draft-model-path']=HA+'/k31-gb300-devrig/models-src/kimi-k3.1-dflash2-preview-v2-hf-cc84366'
    role['args']['disaggregation-decode-allocation-policy']='early'
    role['args']['disaggregation-ib-device']='mlx5_0,mlx5_1,mlx5_2,mlx5_3'
r.pop('services', None)
r.pop('extra_mount', None)
r['benchmark']['placement']['node']='last_decode'
r['benchmark']['d_warmup']['dp']=2
r['benchmark']['env'].update(CONC='480',KV_OFFLOADING='none',TOTAL_CPU_DRAM_GB='0',AIPERF_UNSAFE_OVERRIDE='true')
r['slurm'].update(account='coreai_comparch_inferencex',time_limit='01:59:00')
for pkg in r.get('python_packages',[]): pkg['path']=WS+'/packages/sgl-deep-gemm-0.2.8-eae77ab8b7e1/deep_gemm'
for ext in r.get('extensions',[]): ext['file']=WS+'/assets/'+pathlib.Path(ext['file']).name
# Read-only facts/telemetry service: records physical identities, host memory and NICs; no GPU work.
command='''echo GBRIG_FACTS_START; hostname -s; cat /proc/meminfo; ls /sys/class/infiniband; for d in /sys/class/infiniband/*; do echo NIC "$d"; cat "$d"/ports/*/state; done; nvidia-smi --query-gpu=index,uuid,name,memory.total,power.limit,clocks.sm --format=csv; while :; do date -u +%FT%TZ; head -6 /proc/meminfo; nvidia-smi --query-gpu=index,memory.used,memory.free,power.draw,power.limit,clocks.sm,utilization.gpu --format=csv,noheader; sleep 10; done'''
r['services']=[{'name':'gbrig-facts-'+name,'type':'generic','command':['bash','-c',command],'placement':{'node':name},'start':'before_workers','critical':False,'readiness':{'log':{'pattern':'^GBRIG_FACTS_START'},'timeout_seconds':120},'env':{}} for name in ('prefill','decode')]
(ROOT/'package/native-lhr.yaml').write_text(yaml.safe_dump(r,sort_keys=False))
r2=copy.deepcopy(r)
r2['name']='gbrig-radixoff-prefillcomplete-c480'
for role in r2['roles'].values(): role['args']['disaggregation-decode-allocation-policy']='prefill_complete'
r2['roles']['decode']['args']['disable-radix-cache']=True
(ROOT/'package/radixoff-prefillcomplete-lhr.yaml').write_text(yaml.safe_dump(r2,sort_keys=False))
def flatten(x,p=''):
    if isinstance(x,dict):
        return {a:b for k,v in x.items() for a,b in flatten(v,p+'/'+str(k)).items()}
    return {p:x}
a,b=flatten(yaml.safe_load(BASE.read_text())),flatten(r)
changes=[{'path':k,'served':a.get(k),'native':b.get(k)} for k in sorted(a.keys()|b.keys()) if a.get(k)!=b.get(k)]
(ROOT/'evidence/recipe-diff.json').write_text(json.dumps({'source':str(BASE),'changes':changes},indent=2)+'\n')
print(ROOT/'package/native-lhr.yaml')
