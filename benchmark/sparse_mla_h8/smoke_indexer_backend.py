#!/usr/bin/env python3
"""One-process real indexer -> DSA forward_extend OFF/ON/OFF smoke.

Run after the integration gate opens and lean-n9.patch is applied, inside the
K3.1 container on a claimed Rubin GPU. No model weights or distributed group.
Fixtures supply model-runner metadata; the real Indexer._get_topk_fused,
selected CUDA implementation, forward_extend and TRTLLM attention all execute.
This is synthetic integration evidence, never a performance measurement.
"""
import argparse
from contextlib import contextmanager
from functools import wraps
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

INDEXER_SWITCH = 'SGLANG_K31_IDX_R1210'
H8_SWITCH = 'SGLANG_DSA_PREFILL_H8'
HEADS, LATENT, ROPE, TOPK, PAGE = 96, 512, 64, 2048, 64
CONTEXTS = (1, 63, 64, 65, 2048, 8192, 32768)
SCALE = 192 ** -0.5


def arguments():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('out',type=Path)
 p.add_argument('--sglang-python',type=Path,required=True)
 p.add_argument('--rows',type=int,default=0,help='0: 4*SMs+7, covering persistent row reuse and tails')
 p.add_argument('--seed',type=int,default=1210)
 p.add_argument('--workspace-mib',type=int,default=512)
 p.add_argument('--indexer-workspace-mib',type=int,default=256)
 return p.parse_args()


def source(module):
 p=Path(module.__file__).resolve()
 return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}


@contextmanager
def environment(name,value):
 old=os.environ.get(name);os.environ[name]=value
 try:yield
 finally:
  if old is None:os.environ.pop(name,None)
  else:os.environ[name]=old


def main():
 args=arguments();args.out.mkdir(parents=True,exist_ok=True)
 # Pin the served recipe before either module reads its import-time policy.
 for name,value in [('K31PF_FSTK_SEL2','1'),('K31PF_FSTK_TAU','16/192')]:
  previous=os.environ.get(name)
  if previous not in (None,'',value):
   raise RuntimeError(f'{name}={previous!r} differs from this smoke recipe {value!r}')
  os.environ[name]=value
 sys.path.insert(0,str(args.sglang_python.resolve()))
 import torch
 import flashinfer.decode as fi
 from sglang.srt.environ import envs
 from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
 from sglang.srt.layers.attention.trtllm_mla_backend import make_persistent_multi_ctas_kv_counter_buffer
 from sglang.srt.model_executor.forward_batch_info import ForwardMode
 from sglang.srt.model_executor.r1210_control import R1210Control
 served=importlib.import_module('sglang.kernels.ops.attention.dsa.fused_indexer_topk')
 lean=importlib.import_module('sglang.kernels.ops.attention.dsa.fused_indexer_topk_lean')
 idx=importlib.import_module('sglang.srt.layers.attention.dsa.dsa_indexer')
 dsa=importlib.import_module('sglang.srt.layers.attention.dsa_backend')
 for module in (served,lean,idx,dsa):
  Path(module.__file__).resolve().relative_to(args.sglang_python.resolve())
 torch.cuda.set_device(0);device=torch.device('cuda',0)
 props=torch.cuda.get_device_properties(device)
 if torch.cuda.get_device_capability(device)!=(10,7):
  raise RuntimeError('This integration acceptance smoke requires Rubin SM107')
 rows=args.rows or 4*props.multi_processor_count+7
 if rows<=props.multi_processor_count or rows<len(CONTEXTS):
  raise ValueError('rows must exceed SM count and cover all context lengths')
 if min(args.workspace_mib,args.indexer_workspace_mib)<=0:
  raise ValueError('Workspace sizes must be positive')
 counters={'served':0,'lean':0,'attention':0}
 active_arm='setup';calls=[];consumed=[]
 result={'status':'RUNNING','label':'synthetic real indexer/backend integration; no timing/full-model accuracy claim',
         'base':'29d82ad07c501b2395c8c4489616ca6e620ef006','pid':os.getpid(),
         'gpu':props.name,'sms':props.multi_processor_count,'rows':rows,'contexts':list(CONTEXTS),
         'torch':torch.__version__,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
         'candidate_options':lean.R1210_LEAN_OPTIONS,
         'served_policy':{'K31PF_FSTK_SEL2':os.environ['K31PF_FSTK_SEL2'],'K31PF_FSTK_TAU':os.environ['K31PF_FSTK_TAU']},
         'sources':{name:source(module) for name,module in [('served',served),('lean',lean),('indexer',idx),('backend',dsa)]}}
 output_path=args.out/'smoke_indexer_backend.json'
 def save():
  result['calls']=calls;result['counters']=dict(counters)
  output_path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 def count_indexer(name,original):
  @wraps(original)
  def wrapped(*pos,**kw):
   counters[name]+=1
   calls.append({'arm':active_arm,'entry':name,'q_shape':list(pos[0].shape),
                 'out_ptr':kw['out'].data_ptr(),'serving':kw.get('serving'),
                 'sample_keys':kw.get('sample_keys',0),'columns':kw.get('columns',False)})
   return original(*pos,**kw)
  return wrapped
 served.fused_indexer_topk=count_indexer('served',served.fused_indexer_topk)
 lean.fused_indexer_topk=count_indexer('lean',lean.fused_indexer_topk)
 original_attention=fi.trtllm_batch_decode_with_kv_cache_mla
 @wraps(original_attention)
 def counted_attention(*pos,**kw):
  counters['attention']+=1
  table=kw['block_tables'].squeeze(1)
  # Observational copy only; the actual attention receives the original table.
  consumed.append((active_arm,table.data_ptr(),table.clone()))
  calls.append({'arm':active_arm,'entry':'attention','index_ptr':table.data_ptr(),
                'index_shape':list(table.shape),'backend':kw.get('backend')})
  return original_attention(*pos,**kw)
 fi.trtllm_batch_decode_with_kv_cache_mla=counted_attention
 save()
 try:
  result['startup_precompile_returned']=bool(idx._fused_topk_precompile())
  if not result['startup_precompile_returned']:
   raise RuntimeError('Real startup fused-indexer precompile disabled the served route')
  torch.backends.cuda.matmul.allow_tf32=False
  generator=torch.Generator(device=device).manual_seed(args.seed)
  requests,pages_per_request,physical_pages=3,512,2048
  tokens_per_request=pages_per_request*PAGE
  page_order=((torch.arange(physical_pages,device=device)*73+37)%physical_pages).to(torch.int32)
  block_table=page_order[:requests*pages_per_request].view(requests,-1).contiguous()
  req_ids=(torch.arange(rows,device=device)%requests).to(torch.int32)
  contexts=torch.tensor(CONTEXTS,dtype=torch.int32,device=device)[torch.arange(rows,device=device)%len(CONTEXTS)]
  ks=(req_ids*tokens_per_request).contiguous();ke=(ks+contexts).contiguous()
  q8=(torch.randn(rows,32,128,device=device,generator=generator)*0.5).to(torch.float8_e4m3fn)
  k8=(torch.randn(requests*tokens_per_request,128,device=device,generator=generator)*0.5).to(torch.float8_e4m3fn)
  kscale=(torch.rand(requests*tokens_per_request,device=device,generator=generator)*0.5+0.5).float()
  weights=(torch.rand(rows,32,device=device,generator=generator)*0.02+0.01).float()
  q_nope=(torch.randn(rows,HEADS,LATENT,device=device,generator=generator)*0.5).to(torch.bfloat16)
  q_rope=(torch.randn(rows,HEADS,ROPE,device=device,generator=generator)*0.5).to(torch.bfloat16)
  kv_rows=(torch.randn(physical_pages*PAGE,LATENT+ROPE,device=device,generator=generator)*0.5).to(torch.float8_e4m3fn)
  attn_metadata=SimpleNamespace(dsa_cache_seqlens_int32=contexts.clamp_max(TOPK),
      cache_seqlens_int32=contexts,max_seq_len_k=tokens_per_request,
      real_page_table=block_table,token_to_batch_idx=req_ids,page_size=PAGE)
  metadata=SimpleNamespace(attn_metadata=attn_metadata)
  indexer=idx.Indexer.__new__(idx.Indexer)
  object.__setattr__(indexer,'index_topk',TOPK)
  object.__setattr__(indexer,'_get_mqa_logits_budget_bytes',lambda _: args.indexer_workspace_mib*1024*1024)
  backend=dsa.DeepseekSparseAttnBackend.__new__(dsa.DeepseekSparseAttnBackend)
  backend.forward_metadata=attn_metadata
  backend.dsa_prefill_impl=backend.dsa_decode_impl='trtllm'
  backend.use_mha=False;backend.dsa_index_kpool=1
  backend.attn_dcp_size=backend.dcp_size=1
  backend._trtllm_fused_q=True;backend.kv_cache_dtype=torch.float8_e4m3fn
  backend.kv_lora_rank,backend.qk_rope_head_dim=LATENT,ROPE
  backend.qk_nope_head_dim=128
  backend.physical_page_size,backend.kv_cache_dim=PAGE,LATENT+ROPE
  backend.use_fused_topk=True;backend.dsa_topk_backend=DSATopKBackend.SGL_KERNEL
  backend.dsa_index_topk=TOPK;backend._trtllm_q_bufs={};backend._trtllm_q_pad_graph=None
  backend.device=device;backend.num_q_heads,backend.num_dcp_q_heads=HEADS,128
  backend._multi_ctas_kv_counter_buffer=make_persistent_multi_ctas_kv_counter_buffer(device,128,rows)
  backend.workspace_buffer=torch.zeros(args.workspace_mib*1024*1024,dtype=torch.uint8,device=device)
  backend.token_to_kv_pool=SimpleNamespace(get_key_buffer=lambda _:kv_rows)
  layer=SimpleNamespace(layer_id=0,is_cross_attention=False,tp_q_head_num=HEADS,
      head_dim=LATENT+ROPE,v_head_dim=LATENT,k_scale_float=None,scaling=SCALE,mla_strided_out_ok=True)
  batch=SimpleNamespace(forward_mode=ForwardMode.EXTEND,extend_num_tokens=rows,
      extend_prefix_lens_cpu=[tokens_per_request]*requests,k31_r1210=None)
  control_path=args.out/'r1210-control.json'
  control=R1210Control(str(control_path),stage=0,boot_h8=False,boot_indexer='')
  forward_id=0
  long_rows=int((contexts>TOPK).sum())
  result['mapping']={'requests':requests,'logical_tokens_per_request':tokens_per_request,
      'physical_pages':physical_pages,'page_size':PAGE,'physical_page_permutation':'(page*73+37)%2048',
      'request_ids':'row%3','window_starts':'request_id*32768','all_windows_causal_end_bounded':True}
  def run(arm,enabled,runtime):
   nonlocal active_arm,forward_id
   active_arm=arm;before=dict(counters);batch.k31_r1210=None
   if runtime:
    pending=control_path.with_suffix('.tmp')
    pending.write_text(json.dumps({'arm':arm,H8_SWITCH:'0',INDEXER_SWITCH:'lean' if enabled else ''}))
    pending.replace(control_path);forward_id+=1;control.begin_forward(batch,forward_id)
   # The opposite boot env proves that the per-forward file snapshot wins.
   boot_value=('' if enabled else 'lean') if runtime else ('lean' if enabled else '')
   indices=torch.empty(rows,TOPK,device=device,dtype=torch.int32)
   with environment(INDEXER_SWITCH,boot_value),environment(H8_SWITCH,'0'), \
        envs.SGLANG_DSA_FUSED_INDEXER_TOPK_LOG_INTERVAL.override(0), \
        envs.SGLANG_DSA_FUSED_INDEXER_TOPK_CHECK_INTERVAL.override(0), \
        envs.SGLANG_DSA_MLA_PREFILL_STRIDED_OUT.override(True):
    selected=indexer._get_topk_fused(forward_batch=batch,device_index=0,metadata=metadata,
        q_fp8=q8,weights=weights,k_fp8=k8,k_scale=kscale,ks=ks,ke=ke,
        lengths=contexts,row_to_batch=req_ids,topk_result=indices,long_rows=long_rows)
    if selected is None:
     raise RuntimeError('Indexer fell back because the fixture workspace is too small')
    if selected.data_ptr()!=indices.data_ptr():
     raise RuntimeError('Indexer did not return its caller-owned output')
    output=backend.forward_extend(q=q_nope,k=None,v=None,layer=layer,forward_batch=batch,
        save_kv_cache=False,q_rope=q_rope,k_rope=None,topk_indices=selected,cos_sin_cache=None)
    torch.cuda.synchronize(device)
   if runtime:control.end_forward()
   expected={'served':int(not enabled),'lean':int(enabled),'attention':1}
   actual={key:counters[key]-before[key] for key in counters}
   used_arm,used_ptr,used_indices=consumed[-1]
   consumed_exact=used_arm==arm and used_ptr==selected.data_ptr() and torch.equal(used_indices,selected)
   valid_counts=(selected>=0).sum(1)
   cardinality_ok=torch.equal(valid_counts,contexts.clamp_max(TOPK).to(valid_counts.dtype))
   finite=bool(torch.isfinite(output).all())
   info={'actual_calls':actual,'expected_calls':expected,'indices_shape':list(selected.shape),
       'indexer_output_ptr':selected.data_ptr(),'attention_input_ptr':used_ptr,
       'actual_indexer_output_consumed':bool(consumed_exact),'valid_cardinalities':bool(cardinality_ok),
       'attention_output_shape':list(output.shape),'attention_output_dtype':str(output.dtype),'finite':finite}
   if runtime:
    info['engine_snapshot']=control.snapshot('SMOKE')
    own=info['engine_snapshot']['counts'];actual_idx=own['indexer_calls']
    expected_idx={'lean' if enabled else 'served':1}
    if own['forwards']!=1 or own['h8_calls']!=0 or own['trtllm_calls']!=1 or actual_idx!=expected_idx:
     raise RuntimeError(f'{arm}: incorrect actual engine dispatch counters: {own}')
   result.setdefault('arms',{})[arm]=info;save()
   print(json.dumps({'part':'arm','arm':arm,**info}),flush=True)
   if actual!=expected or not consumed_exact or not cardinality_ok or not finite:
    raise RuntimeError(f'{arm}: real-dispatch/index-consumption/cardinality/finite check failed')
   if output.dtype!=torch.bfloat16:
    raise RuntimeError(f'{arm}: attention must return BF16')
   return selected.clone(),output.reshape(rows,HEADS,LATENT).clone()
  static_off=run('static_off',False,False)
  static_on=run('static_on',True,False)
  off1=run('off1',False,True);on=run('on',True,True);off2=run('off2',False,True)
  def compare(a,b):
   aset,bset=torch.sort(a[0],dim=1).values,torch.sort(b[0],dim=1).values
   diff=(a[1].float()-b[1].float()).abs()
   return {'selected_set_differ_rows':int((aset!=bset).any(1).sum()),
       'ordered_indices_differ_rows':int((a[0]!=b[0]).any(1).sum()),
       'attention_bitwise_equal':torch.equal(a[1].view(torch.uint8),b[1].view(torch.uint8)),
       'attention_differ_elements':int((a[1]!=b[1]).sum()),'attention_max_abs':float(diff.max())}
  result['comparisons']={
      'on_vs_off1':compare(on,off1),'off2_vs_off1':compare(off2,off1),
      'off1_vs_static_off':compare(off1,static_off),'on_vs_static_on':compare(on,static_on),
      'off2_vs_static_off':compare(off2,static_off)}
  for name,comparison in result['comparisons'].items():
   if comparison['selected_set_differ_rows']:
    raise RuntimeError(f'{name}: selected index sets changed')
   if name!='on_vs_off1' and (comparison['ordered_indices_differ_rows'] or not comparison['attention_bitwise_equal']):
    raise RuntimeError(f'{name}: file-control/repeat output differs from its implementation reference')
  result['file_control_lean_dispatch']=[result['arms'][a]['actual_calls']['lean'] for a in ('off1','on','off2')]
  if result['file_control_lean_dispatch']!=[0,1,0]:
   raise RuntimeError('Actual file-controlled lean dispatch is not 0/1/0')
  comparison=result['comparisons']['on_vs_off1']
  result['numerics']='selected sets exact; index order and attention bits also equal' if comparison['attention_bitwise_equal'] and not comparison['ordered_indices_differ_rows'] else 'selected sets exact; index order and/or attention bits changed; no downstream-bitwise claim'
  result['status']='PASS'
 except BaseException as exc:
  result['status']='FAIL';result['error']=f'{type(exc).__name__}: {exc}';save();raise
 save();print(json.dumps({'part':'done','status':result['status'],'json':str(output_path)}),flush=True)

if __name__=='__main__':main()
