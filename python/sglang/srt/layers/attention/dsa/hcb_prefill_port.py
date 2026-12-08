"""Default-OFF TRT prefill kernel ports; original SG outputs and stream ordering."""
from functools import lru_cache
import logging
import os

import torch

log=logging.getLogger(__name__)
_LOGGED=set()


def enabled(name='SGLANG_HCB_PREFILL_TRT_PORT'):
    return os.environ.get(name,'0').lower() in ('1','true','yes','y')


@lru_cache(maxsize=1)
def _ops():
    torch.ops.load_library(os.environ['SGLANG_HCB_PREFILL_PORT_SO'])
    return torch.ops.hcb_prefill


def _notice(kind,shape):
    if kind not in _LOGGED:
        log.info('HCB_PREFILL_PORT active kind=%s shape=%s binary=%s',kind,shape,
                 os.environ['SGLANG_HCB_PREFILL_PORT_SO'])
        _LOGGED.add(kind)


def topk_paged(logits,lengths,page_table,cuq,row_starts,batch_idx):
    """Ported TRT selector and selected-only remap; no full page-table expansion."""
    rows=logits.shape[0]
    out=torch.empty((rows,2048),dtype=torch.int32,device=logits.device)
    if rows==0:return out
    starts=row_starts if row_starts is not None else torch.zeros(rows,dtype=torch.int32,device=logits.device)
    op=_ops()
    if batch_idx is None:
        op.topk(logits,lengths,starts,page_table,cuq,out,1)
    else:
        relative=torch.empty_like(out)
        # Variant2 is index selection only; the page/cu views satisfy its shared
        # tensor API but are not read by that specialization.
        op.topk(logits,lengths,starts,page_table[:1],cuq[:2],relative,2)
        op.remap(relative,page_table,batch_idx.to(torch.int64).contiguous(),out)
    _notice('selector-selected-remap',tuple(logits.shape))
    return out

