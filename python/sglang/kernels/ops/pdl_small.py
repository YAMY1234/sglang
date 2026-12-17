"""Opt-in Rubin PDL launch coverage; arithmetic and stream ownership are unchanged."""
import os

ENABLED = os.environ.get("SGLANG_Q38C_PDL_SMALL", "0") == "1"


def early() -> bool:
    """Rubin TEP: trigger dependents right after the entry wait (consumers still wait for full completion)."""
    from sglang.srt.layers.dp_attention import sm107_tep_or_tp1

    return ENABLED and sm107_tep_or_tp1("TP1_GLUE")
