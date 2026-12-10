"""Standalone idx-cute validation / interleaved benchmark. Metadata excluded as served metadata is cached."""
import os,sys,time,json,statistics,argparse,hashlib,importlib
import torch
sys.path.insert(0,os.path.dirname(__file__))
ScorePlan=importlib.import_module(os.environ.get('IDX_SCORE_MODULE','cutedsl_prefill_indexer')).ScorePlan
from cute_indexer_select import make_selection_workspace,select_compact,finish_boundary
from cute_indexer_boundary import rescore_boundary
from cute_indexer_output import map_relative_indices
from sglang.kernels.ops.attention.dsa import fused_indexer_topk as served

C9=['768:97536;2688:103808;8171:21;4640:4448','8192:98304;8192:8192','8192:16384;8192:98304','8192:24576;8064:98304;70:98304','8192:32768;128:106368;7866:98374;128:98304','8192:40960;256:106240;7936:98432','8192:49152;128:106368;8064:98304','8192:57344;128:106368;8064:98304','8192:65536;128:106368;7680:98304;52:98304','8192:73728;384:105984;7244:98356;37:98304','8192:81920;128:106368;896:105600;6363:98341;84:98304','8192:90112;1792:104704;5676:98388;50:98304','8192:98304;2432:104064;5070:98354;60:98304','3072:103424;8004:98364;4736:98304;19:98304']
SHAPES={f'f{i+1:02d}':[tuple(map(int,s.split(':'))) for s in x.split(';')] for i,x in enumerate(C9)}
SHAPES.update(L1=[(8192,98304),(8192,98304)],small=[(17,4079),(11,8197)],ties=[(8,8192)],short=[(7,0),(5,512)])
def make_ws(rows,max_len,device):
    if os.environ.get('IDX_FAST','0')=='1':
        module=importlib.import_module(os.environ.get('IDX_SELECTOR_MODULE','cute_indexer_select_fast'))
        ws=module.make_fast_selection_workspace(rows,max_len,device,threads=int(os.environ.get('IDX_SELECTOR_THREADS','256')),loads=int(os.environ.get('IDX_SELECTOR_LOADS','8')))
        return ws.selection,ws
    ws=make_selection_workspace(rows,device)
    return ws,None

def run_select(plan,ws,fast_ws=None):
    if fast_ws is not None:
        module=importlib.import_module(os.environ.get('IDX_SELECTOR_MODULE','cute_indexer_select_fast'))
        return module.select_compact_fast(plan.logits,plan.hist,plan.row_len,plan.row_base,workspace=fast_ws)
    return select_compact(plan.logits,plan.hist,plan.row_len,plan.row_base,workspace=ws)

def emit(**x): print(json.dumps(dict(t=time.time(),**x)),flush=True)

def source_manifest():
    names = [ScorePlan.__module__, 'cute_indexer_select', 'cute_indexer_boundary',
             'cute_indexer_output', 'cute_indexer_fallback']
    if os.environ.get('IDX_FAST', '0') == '1':
        names += [os.environ.get('IDX_SELECTOR_MODULE', 'cute_indexer_select_fast'),
                  'cute_indexer_select_fast']
    result = {}
    for name in dict.fromkeys(names):
        module = importlib.import_module(name)
        path = module.__file__
        with open(path, 'rb') as source:
            result[name] = dict(path=path, sha256=hashlib.sha256(source.read()).hexdigest())
    return result

def telemetry():
    try:
        return dict(clock=nv.nvmlDeviceGetClockInfo(nvh,nv.NVML_CLOCK_SM),power_w=nv.nvmlDeviceGetPowerUsage(nvh)/1000,power_cap_w=nv.nvmlDeviceGetPowerManagementLimit(nvh)/1000,reasons=nv.nvmlDeviceGetCurrentClocksEventReasons(nvh))
    except Exception as e:
        return dict(telemetry_error=str(e))

class Fixture:
    def __init__(self,segs,kind='random',seed=1234):
        torch.manual_seed(seed)
        starts,ends,rb=[],[],[]
        n=0
        for b,(rows,cached) in enumerate(segs):
            starts += [n]*rows
            ends += list(range(n+cached+1,n+cached+rows+1))
            rb += [b]*rows
            n += rows+cached
        self.T=len(starts); self.N=(n+127)//128*128
        self.pairs=sum(e-s for e,s in zip(ends,starts))
        self.q=torch.randn(self.T,32,128,device='cuda').to(torch.float8_e4m3fn)
        self.k=torch.randn(self.N,128,device='cuda')
        if kind=='meanheavy': self.k=self.k*0.16+torch.randn(128,device='cuda')
        self.k=self.k.to(torch.float8_e4m3fn)
        self.s=torch.rand(self.N,device='cuda')*0.1
        self.w=torch.randn(self.T,32,device='cuda')*0.1
        if kind=='ties': self.w.zero_()
        self.plan=ScorePlan(starts,ends,'cuda',packed=os.environ.get('IDX_PACKED','0')=='1')
        self.ks=self.plan.starts
        self.ke=torch.tensor(ends,dtype=torch.int32,device='cuda')
        self.rb=torch.tensor(rb,dtype=torch.int32,device='cuda')
        pages=max((r+c+63)//64 for r,c in segs)
        self.pt=torch.arange(pages,dtype=torch.int32,device='cuda')[None,:].repeat(len(segs),1)
        self.ws=torch.empty(self.T*served.scratch_bytes_per_row(self.N)+served.workspace_fixed_bytes(self.N),dtype=torch.uint8,device='cuda')
        self.served_out=torch.empty(self.T,2048,dtype=torch.int32,device='cuda')
        self.stats=torch.zeros(served.NUM_STATS,dtype=torch.int64,device='cuda')
        self.sel,self.fast_ws=make_ws(self.T,max(e-s for e,s in zip(ends,starts)),'cuda')
        self.bound=torch.empty_like(self.sel.boundary_idx)
        self.mapped=torch.empty_like(self.sel.out)
        self.fallback=None
        try:
            from cute_indexer_fallback import ServedOverflowWorkspace
            self.fallback=ServedOverflowWorkspace.allocate(self.T,self.N,'cuda')
        except ImportError: pass
    def baseline(self):
        return served.fused_indexer_topk(self.q,self.k,self.s,self.w,self.ks,self.ke,self.plan.row_len,self.rb,self.pt,64,2048,out=self.served_out,workspace=self.ws,stats=self.stats,serving=True,select2=True).out
    def scorer(self): return self.plan.score(self.q,self.k,self.s,self.w)
    def select(self): return run_select(self.plan,self.sel,getattr(self,'fast_ws',None))
    def recover(self): return rescore_boundary(self.q,self.k,self.s,self.w,self.ks,self.sel.boundary_idx,self.sel.boundary_count,out_ordered32=self.bound,overflow=self.sel.overflow)
    def finish(self): return finish_boundary(self.sel,self.bound)
    def repair(self):
        if self.fallback is not None:
            from cute_indexer_fallback import repair_overflow
            repair_overflow(self.q,self.k,self.s,self.w,self.ks,self.ke,self.plan.row_len,self.sel.overflow,self.sel.out,workspace=self.fallback,serving=True)
    def candidate(self):
        self.scorer();self.select();self.recover();self.finish();self.repair()
        if not hasattr(self,'mapped'): self.mapped=torch.empty_like(self.sel.out)
        return map_relative_indices(self.sel.out,self.rb,self.pt,64,self.mapped)
    def check(self):
        a=self.baseline().clone(); b=self.candidate().clone()
        torch.cuda.synchronize()
        differs=(a.sort(1).values!=b.sort(1).values).any(1)
        result=dict(rows=self.T,mismatch_rows=int(differs.sum()),overflow_rows=int((self.sel.overflow!=0).sum()),max_boundary=int(self.sel.boundary_count.max()),served_stats=self.stats.tolist())
        if result['mismatch_rows']:
            # Full logits only on bad rows; bounded diagnostic avoids a dense full-shape materialization.
            diagnostics=[]
            import deep_gemm
            for row in torch.where(differs)[0][:16].tolist():
                q=self.q[row:row+1].repeat(4,1,1); w=self.w[row:row+1].repeat(4,1)
                ks=self.ks[row:row+1].repeat(4); ke=self.ke[row:row+1].repeat(4)
                scores=deep_gemm.fp8_mqa_logits(q,(self.k,self.s),w,ks,ke,clean_logits=False)[0]
                aset=set(a[row].tolist());bset=set(b[row].tolist())
                lost=sorted(aset-bset);extra=sorted(bset-aset)
                lo=scores[ks[0]+torch.tensor(lost,device='cuda')].tolist()
                ex=scores[ks[0]+torch.tensor(extra,device='cuda')].tolist()
                diagnostics.append(dict(row=row,lost=lost[:16],extra=extra[:16],lost_scores=lo[:16],extra_scores=ex[:16],boundary_gap=min(lo)-max(ex) if lo and ex else None))
            result['diagnostics']=diagnostics
        return result

def capture(fn,repeats=10):
    for _ in range(2): fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(repeats): fn()
    return g,repeats

def time_graph(g,repeats,seconds):
    clocks=[]; powers=[]; reasons=[]
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    total_ms=0.;loops=0
    energy0=nv.nvmlDeviceGetTotalEnergyConsumption(nvh) if nv is not None else None
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        start.record()
        for _ in range(5):g.replay()
        end.record();end.synchronize()
        total_ms+=start.elapsed_time(end);loops+=5
        info=telemetry()
        clocks.append(info.get('clock',0));powers.append(info.get('power_w',0));reasons.append(info.get('reasons',0))
    energy1=nv.nvmlDeviceGetTotalEnergyConsumption(nvh) if nv is not None else None
    ms=total_ms/(loops*repeats)
    return dict(ms=ms,iterations=loops*repeats,clock_mhz=statistics.median(clocks),clock_min=min(clocks),clock_max=max(clocks),power_w=statistics.median(powers),energy_power_w=(energy1-energy0)/total_ms if energy1 is not None else None,reasons=sorted(set(reasons)),seconds_gpu=total_ms/1000)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--shapes',default='small');ap.add_argument('--kind',default='random');ap.add_argument('--seconds',type=float,default=1);ap.add_argument('--warm',type=float,default=1);ap.add_argument('--reps',type=int,default=3);ap.add_argument('--components',action='store_true');ap.add_argument('--check-only',action='store_true');ap.add_argument('--vllm',action='store_true');ap.add_argument('--record-root',default=os.environ.get('IDX_RECORD_ROOT',os.path.join(os.path.dirname(__file__),'record')));ap.add_argument('--allow-numerics-change',action='store_true');args=ap.parse_args()
    if args.reps<3 and not args.check_only: ap.error('at least three repetitions are required')
    try:
        import pynvml as nv
        nv.nvmlInit(); uuid=str(torch.cuda.get_device_properties(0).uuid).replace('GPU-','')
        nvh=next(h for h in (nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())) if uuid in str(nv.nvmlDeviceGetUUID(h)))
    except Exception as e: nv=None; nvh=None
    sms=torch.cuda.get_device_properties(0).multi_processor_count
    emit(part='env',gpu=torch.cuda.get_device_name(),sms=sms,claim=os.environ.get('GPOOL_CLAIM'),cvd=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,telemetry=telemetry(),settings=vars(args),variant_env={k:v for k,v in os.environ.items() if k.startswith('IDX_')},sources=source_manifest())
    for name in args.shapes.split(','):
        fixture=Fixture(SHAPES[name],args.kind)
        checked=fixture.check()
        emit(part='check',shape=name,segs=SHAPES[name],pairs=fixture.pairs,**checked)
        if checked['mismatch_rows'] and not args.allow_numerics_change:
            raise RuntimeError('exact candidate has mismatching sets; timing stopped')
        if checked['mismatch_rows']:
            emit(part='numerics',shape=name,status='numerics changed: needs accuracy run')
        if args.check_only: continue
        arms={'served':fixture.baseline,'cute':fixture.candidate}
        if args.components: arms.update(scorer=fixture.scorer,select=fixture.select,recover=fixture.recover,finish=fixture.finish)
        if args.vllm:
            from vllm_adapter import build,load_record
            load_record(args.record_root)
            fn,meta=build(SHAPES[name],'cuda',seed=1234)
            arms['vllm']=fn;emit(part='vllm_meta',shape=name,**meta)
        graphs={k:capture(v) for k,v in arms.items()}
        reads={k:[] for k in arms}
        for rep in range(args.reps):
            order=list(arms) if rep%2==0 else list(reversed(arms))
            for arm in order:
                graph,n=graphs[arm]
                time_graph(graph,n,args.warm)
                r=time_graph(graph,n,args.seconds)
                r['cycles_per_pair_sm']=r['ms']*r['clock_mhz']*1000*sms/fixture.pairs
                reads[arm].append(r)
                emit(part='read',shape=name,arm=arm,rep=rep,**r)
        emit(part='summary',shape=name,pairs=fixture.pairs,arms={k:dict(median_ms=statistics.median(x['ms'] for x in v),min_ms=min(x['ms'] for x in v),max_ms=max(x['ms'] for x in v),median_cycles=statistics.median(x['cycles_per_pair_sm'] for x in v),clock_mhz=statistics.median(x['clock_mhz'] for x in v),reps=len(v)) for k,v in reads.items()})
        del graphs,arms,fixture
        torch.cuda.empty_cache()
