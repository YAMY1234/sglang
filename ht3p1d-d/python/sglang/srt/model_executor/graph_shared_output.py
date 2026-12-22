from __future__ import annotations

import os
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    get_exec,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


def _site_out_requested() -> bool:
    """SGLANG_K31_GRAPH_SHARED_OUT=1 (default off); fail-closed parse."""
    v = os.environ.get("SGLANG_K31_GRAPH_SHARED_OUT", "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"SGLANG_K31_GRAPH_SHARED_OUT must be unset, '', '0' or '1', got {v!r}")


_SITE_OUT = _site_out_requested()


class GraphSharedOutput:
    """Persistent ``(max_rows, vocab)`` output shared by graph runners.

    The producer need not be captured in a CUDA graph. A runner may capture only
    the transformer body and reuse this buffer for an eager logits tail.
    """

    _process_shared: Optional[GraphSharedOutput] = None

    def __init__(
        self,
        *,
        device: torch.device,
        max_rows: int,
    ) -> None:
        self.device = torch.device(device)
        self.max_rows = max_rows
        self._logits_buffers: Dict[int, torch.Tensor] = {}
        self._site_buffers: Dict[Tuple[str, int, torch.dtype], torch.Tensor] = {}

    @classmethod
    def create_for_model_runner(
        cls, model_runner: ModelRunner
    ) -> Optional[GraphSharedOutput]:
        cuda_graph_config = get_exec().graph.cuda_graph_config
        if cuda_graph_config is None:
            return None

        max_rows = 0
        decode = cuda_graph_config.decode
        if decode.backend != Backend.DISABLED and decode.bs:
            max_rows = max(max_rows, model_runner.max_shared_logits_buffer_rows())

        if max_rows <= 0:
            return None

        device = torch.device(model_runner.device)
        shared = cls._process_shared
        if (
            shared is not None
            and shared.device == device
            and shared.max_rows >= max_rows
        ):
            return shared
        cls._process_shared = cls(device=device, max_rows=max_rows)
        return cls._process_shared

    def get_logits_buffer(self, vocab_size: int, *, rows: int) -> torch.Tensor:
        assert rows <= self.max_rows, (
            f"shared logits buffer holds {self.max_rows} rows but caller "
            f"needs {rows} (vocab_size={vocab_size})"
        )
        buffer = self._logits_buffers.get(vocab_size)
        if buffer is None:
            buffer = torch.zeros(
                (self.max_rows, vocab_size), dtype=torch.float, device=self.device
            )
            self._logits_buffers[vocab_size] = buffer
        return buffer[:rows]

    @classmethod
    def site_output(
        cls, site: str, rows: int, width: int, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        """SGLANG_K31_GRAPH_SHARED_OUT=1: under graph capture, ``rows`` rows of one
        ``(max_rows, width)`` buffer per ``site``, so every captured graph's output
        there is a view of it instead of its own graph-pool block. Valid only where
        each replay's output is read before the next replay of any graph at the site.
        None (the caller allocates as before) when off, eager, or over max_rows."""
        if not _SITE_OUT:
            return None
        shared = cls._process_shared
        if shared is None or rows > shared.max_rows:
            return None
        key = (site, width, dtype)
        buffer = shared._site_buffers.get(key)
        if buffer is None:  # first made on an eager warm-up call: outside the graph pool
            with torch.inference_mode(False):  # a normal tensor: out= may run in or out of inference mode
                buffer = torch.empty(
                    (shared.max_rows, width), dtype=dtype, device=shared.device
                )
            shared._site_buffers[key] = buffer
        if not torch.cuda.is_current_stream_capturing():
            return None
        return buffer[:rows]
