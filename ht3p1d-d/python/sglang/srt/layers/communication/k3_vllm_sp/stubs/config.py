# STUB (wcore WCORER153.3) for the Tier 0 vendoring of wzhao18/vllm eafa84b50; replaces vllm/config.py
import enum


class CUDAGraphMode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
