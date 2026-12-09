"""TRT-LLM's TEP4 Lamport TP sum (`tep_finalize_allreduce.build_tp_sum`, TRT 96033e95), vendored.

SGLANG_TC_TPSUM=1 routes captured bf16 [<=16, 2560] all-reduces of a 4-rank TP group through it.
"""
