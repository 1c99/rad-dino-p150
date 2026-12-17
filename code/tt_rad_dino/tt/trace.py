"""The encoder as one metal trace on command queue 0 (`tt_med_common.trace.TracedEncoder`): im2col columns in a
persistent device buffer, the same op sequence as `TtRadDino.forward` (`encode_cols`), the final LayerNorm tokens
(1, 1370, 768) as the output buffer.

    enc = TracedEncoder(model)          # model: TtRadDino; the device must be open with trace_region_size > 0
    enc.capture(im2col(pixels))         # needs the programs compiled: run model.forward once first
    tokens = enc.run_cols(im2col(px))   # H2D into the input buffer, execute_trace, read the output buffer
    enc.close()

`blocks` < 12 captures a shorter network (simulator checks at full token shape). One command queue: the input copy
and the replay are serialised on it.
"""

from __future__ import annotations

from tt_rad_dino._vendor.tt_med_common import trace as _trace

DEFAULT_TRACE_REGION_SIZE = 32 << 20  # a guess with headroom for ~150 ops; end_trace_capture says if it is short


class TracedEncoder(_trace.TracedEncoder):
    """With the device patch embed (model.pixel_embed set; PROTOTYPE), the input buffer holds the ROW_MAJOR pixel
    layout instead of TILE im2col columns, and `capture` / `run_cols` take `model.trace_input(pixels)`, the pixels."""

    def __init__(self, model, blocks: int | None = None, ttnn_mod=None):
        super().__init__(model, ttnn_mod, blocks=blocks)

    def _host(self, cols):
        pe = getattr(self.model, "pixel_embed", None)
        return super()._host(cols) if pe is None else pe.host(cols)

    def capture(self, cols) -> None:
        pe = getattr(self.model, "pixel_embed", None)
        if pe is None:
            return super().capture(cols)
        if self.trace_id is not None or self._closed:
            raise RuntimeError("TracedEncoder: already captured")
        tt, dev = self.ttnn, self.model.device
        self.batch = cols.shape[0]
        pe.cls_slot(self.batch)  # allocated before capture: no buffer may be created inside the trace
        self.input = pe.upload(cols)
        self.trace_id = tt.begin_trace_capture(dev, cq_id=_trace.CQ)
        try:
            self.output = self.model.encode_cols(self.input, **self.encode_kwargs)
        except BaseException:
            tt.end_trace_capture(dev, self.trace_id, cq_id=_trace.CQ)
            tt.release_trace(dev, self.trace_id)
            tt.deallocate(self.input)
            self.trace_id = self.input = self.batch = None
            raise
        tt.end_trace_capture(dev, self.trace_id, cq_id=_trace.CQ)
