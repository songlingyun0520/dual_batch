"""Scatter refill tokens with one program per request lane."""
import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


if HAS_TRITON:
    @triton.jit
    def _scatter_request(latent, rope, hot_table, descriptor, status, active,
                         POOL_BLOCKS: tl.constexpr, TILE: tl.constexpr):
        row = tl.program_id(0)
        base = 4 + row * 2056
        size = tl.load(descriptor + base + 2)
        slot = tl.load(descriptor + base) - 1
        success = (tl.load(status) == tl.load(descriptor)) & (tl.load(status + 1) == 0)
        if (size > 0) & (size <= 200) & success & (tl.load(active + row) != 0):
            refill = ((POOL_BLOCKS + slot * 16) * 128).to(tl.int64)
            features = tl.arange(0, 512)
            rope_features = tl.arange(0, 64)
            for tile in range(tl.cdiv(size, TILE)):
                ranks = tile * TILE + tl.arange(0, TILE)
                valid = ranks < size
                tokens = tl.load(descriptor + base + 8 + ranks, mask=valid, other=0).to(tl.int64)
                blocks = tl.load(
                    hot_table + row * 80 + tokens // 128, mask=valid, other=0).to(tl.int64)
                targets = blocks * 128 + tokens % 128
                sources = refill + ranks
                values = tl.load(
                    latent + sources[:, None] * 512 + features[None, :],
                    mask=valid[:, None], other=0)
                tl.store(latent + targets[:, None] * 512 + features[None, :],
                         values, mask=valid[:, None])
                rope_values = tl.load(
                    rope + sources[:, None] * 64 + rope_features[None, :],
                    mask=valid[:, None], other=0)
                tl.store(rope + targets[:, None] * 64 + rope_features[None, :],
                         rope_values, mask=valid[:, None])


class Hot8kPromotion:
    def __init__(self, device, mode, pool_blocks=64):
        self.mode = mode
        self.pool_blocks = pool_blocks
        self.stream = torch.npu.Stream(device=device)
        self.ready = torch.npu.Event()
        self.tail = torch.npu.Event()

    def submit(self, latent, rope, hot_table, descriptor, status, active):
        if self.mode == 'off':
            return
        compute = torch.npu.current_stream()
        self.ready.record(compute)
        with torch.npu.stream(self.stream):
            self.ready.wait(self.stream)
            # Full Decode Graph keeps a fixed grid. The kernel masks inactive lanes.
            _scatter_request[(hot_table.shape[0],)](
                latent, rope, hot_table, descriptor, status, active,
                POOL_BLOCKS=self.pool_blocks, TILE=16)
            self.tail.record(self.stream)
        if self.mode == 'sync':
            self.tail.wait(compute)

    def finish_layer(self):
        if self.mode == 'async':
            self.tail.wait(torch.npu.current_stream())

    def drain(self):
        self.stream.synchronize()
