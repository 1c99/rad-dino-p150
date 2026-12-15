"""The encoder as one metal trace on command queue 0: im2col columns in a persistent device buffer, the same op
sequence as `TtRadDino.forward` (`encode_cols`), the final LayerNorm left on device.

    enc = TracedEncoder(model)          # model: TtRadDino; the device must be open with trace_region_size > 0
    enc.capture(im2col(pixels))         # needs the programs compiled: run model.forward once first
    tokens = enc.run_cols(im2col(px))   # H2D into the input buffer, execute_trace, read the output buffer
    enc.close()

Trace capture needs fast dispatch (tt-metal `SDMeshCommandQueue::record_begin` throws "Not supported for slow
dispatch"). One CQ, as the sam3 p150 package uses. No device buffer may be allocated between capture and the last
replay except the readback, so the eager comparison runs before `capture`.
"""

from __future__ import annotations

import importlib

import torch

DEFAULT_TRACE_REGION_SIZE = 32 << 20  # a guess with headroom for ~150 ops; end_trace_capture says if it is short
CQ = 0


class TracedEncoder:
    def __init__(self, model, blocks: int | None = None, ttnn_mod=None):
        self.model, self.blocks = model, blocks
        self.ttnn = ttnn_mod or importlib.import_module("ttnn")
        self.input = self.output = self.trace_id = None
        self._closed = False

    def _host(self, cols: torch.Tensor):
        return self.ttnn.from_torch(cols.float(), dtype=self.ttnn.bfloat16, layout=self.ttnn.TILE_LAYOUT)

    def capture(self, cols: torch.Tensor) -> None:
        if self.trace_id is not None or self._closed:
            raise RuntimeError("TracedEncoder: already captured")
        tt, dev = self.ttnn, self.model.device
        self.input = tt.from_torch(cols.float(), dtype=tt.bfloat16, layout=tt.TILE_LAYOUT, device=dev)
        self.trace_id = tt.begin_trace_capture(dev, cq_id=CQ)  # set first: close() releases a failed capture too
        try:
            self.output = self.model.encode_cols(self.input, blocks=self.blocks)
        finally:
            tt.end_trace_capture(dev, self.trace_id, cq_id=CQ)

    def replay(self, blocking: bool = False) -> None:
        if self.trace_id is None:
            raise RuntimeError("TracedEncoder: not captured")
        self.ttnn.execute_trace(self.model.device, self.trace_id, cq_id=CQ, blocking=blocking)

    def run_cols(self, cols: torch.Tensor) -> torch.Tensor:
        """Final LayerNorm tokens (1, 1370, 768) fp32 for these columns, through the captured trace."""
        if self.trace_id is None:
            raise RuntimeError("TracedEncoder: not captured")
        self.ttnn.copy_host_to_device_tensor(self._host(cols), self.input, cq_id=CQ)
        self.replay(blocking=True)
        out = self.ttnn.to_torch(self.output).float()
        return out.reshape(1, -1, out.shape[-1])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.trace_id is not None:
            self.ttnn.release_trace(self.model.device, self.trace_id)
            self.trace_id = None
