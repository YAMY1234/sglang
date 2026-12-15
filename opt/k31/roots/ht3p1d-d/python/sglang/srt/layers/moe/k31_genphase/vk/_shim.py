# SPDX-License-Identifier: Apache-2.0
# wexp WEXPR161.8 (Claude Code), ours, not vLLM code: the vLLM helpers the vendored Rubin GenPhase MegaMoE runtime
# (vk/, ported from wzhao18/vllm eafa84b50) imports, without importing vLLM.
"""Shim for vk/: init_logger (with vLLM's *_once methods), custom_ops (refuses), iterlog (absent)."""

import logging

_seen: set = set()


class _Logger(logging.LoggerAdapter):
    def _once(self, level, msg, *args):
        key = (level, msg, args)
        if key in _seen:
            return
        _seen.add(key)
        self.log(level, msg, *args)

    def info_once(self, msg, *args, **_):
        self._once(logging.INFO, msg, *args)

    def warning_once(self, msg, *args, **_):
        self._once(logging.WARNING, msg, *args)

    def debug_once(self, msg, *args, **_):
        self._once(logging.DEBUG, msg, *args)


def init_logger(name: str) -> _Logger:
    return _Logger(logging.getLogger(name), {})


class custom_ops:  # noqa: N801 - mirrors `from vllm import _custom_ops as ops`
    @staticmethod
    def rms_norm(*args, **kwargs):
        # Reached only by DEDUP (prefill) variants, which SGLANG_K31_RUBIN_GENPHASE_MOE never builds.
        raise RuntimeError("k31_genphase vk: unfused rms_norm path reached; DEDUP variants are not served")


# vLLM's iterlog is absent: ep_balance.new_ring's registration then fails into its own `except Exception` (logging only).
iterlog = None
