"""Current-layer plan: in-place TopK remap and the existing IO descriptor only."""
import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from hot8k_benchmark import MAX_BATCH_SIZE, TOPK


if HAS_TRITON:
    @triton.jit
    def _classify(tokens, force, active):
        valid = (tokens >= 0) & (tokens < 8192) & active
        missed = valid & (tl.load(force + tokens, mask=valid, other=0) != 0)
        return valid, missed

    @triton.jit
    def _hot8k_classify_chunks(topk, descriptor, force, active, TOPK: tl.constexpr,
                               CHUNK_SIZE: tl.constexpr, NUM_CHUNKS: tl.constexpr,
                               LANE_WORDS: tl.constexpr):
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        offsets = row * TOPK + chunk * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
        tokens = tl.load(topk + offsets)
        _, missed = _classify(tokens, force, tl.load(active + row) != 0)
        base = 4 + row * LANE_WORDS
        # Templates select unique tokens and force at most 200 misses. The
        # final eight of the 2048 ID words are outside the loader/scatter
        # payload and can hold offsets for this layer without a new buffer.
        tl.store(descriptor + base + LANE_WORDS - NUM_CHUNKS + chunk,
                 tl.sum(missed.to(tl.int32), axis=0))

    @triton.jit
    def _hot8k_scan_chunks(descriptor, layer, latent_bases, rope_bases,
                           NUM_CHUNKS: tl.constexpr, LANE_WORDS: tl.constexpr):
        row = tl.program_id(0)
        base = 4 + row * LANE_WORDS
        scratch = descriptor + base + LANE_WORDS - NUM_CHUNKS + tl.arange(0, NUM_CHUNKS)
        counts = tl.load(scratch).to(tl.int32)
        tl.store(scratch, tl.cumsum(counts, axis=0) - counts)
        tl.store(descriptor + base + 1, tl.load(layer))
        tl.store(descriptor + base + 2, tl.sum(counts, axis=0))
        tl.store(descriptor + base + 3, tl.load(latent_bases + row))
        tl.store(descriptor + base + 4, tl.load(rope_bases + row))

    @triton.jit
    def _hot8k_materialize_chunks(topk, descriptor, force, active, TOPK: tl.constexpr,
                                  CHUNK_SIZE: tl.constexpr, NUM_CHUNKS: tl.constexpr,
                                  LANE_WORDS: tl.constexpr):
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        offsets = row * TOPK + chunk * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
        tokens = tl.load(topk + offsets)
        # Reclassify this chunk from its own TopK slice, then update that slice
        # in place. Other chunks only use the offsets produced by the scan.
        valid, missed = _classify(tokens, force, tl.load(active + row) != 0)
        base = 4 + row * LANE_WORDS
        chunk_base = tl.load(descriptor + base + LANE_WORDS - NUM_CHUNKS + chunk).to(tl.int32)
        ranks = chunk_base + tl.cumsum(missed.to(tl.int32), axis=0) - 1
        tl.store(descriptor + base + 8 + tl.maximum(ranks, 0), tokens.to(tl.int64), mask=missed)
        remapped = tl.where(missed, 8192 + ranks, tokens)
        tl.store(topk + offsets, tl.where(valid, remapped, 0))

    @triton.jit
    def _hot8k_publish(descriptor, BATCH: tl.constexpr, WORDS: tl.constexpr):
        sequence = tl.load(descriptor).to(tl.int64) + 1
        tl.store(descriptor + 1, BATCH)
        tl.store(descriptor, sequence)
        tl.store(descriptor + WORDS - 1, sequence)


class Hot8kDevicePlanner(torch.nn.Module):
    REQUIRES_RESIDENCY = False
    CHUNK_SIZE = 256
    LANE_WORDS = 8 + TOPK

    def __init__(self, max_seq_len=32896, topk=2048, block_size=128):
        super().__init__()
        if not HAS_TRITON:
            raise RuntimeError('hot8k requires Triton-Ascend')
        if topk != 2048 or block_size != 128:
            raise ValueError('hot8k requires TopK2048 and page128')

    def forward(self, topk, descriptor, layer, latent_bases, rope_bases, force, active):
        if topk.ndim != 2 or topk.dtype != torch.int32 or not topk.is_contiguous():
            raise ValueError('hot8k plan requires contiguous two-dimensional int32 TopK')
        batch, width = topk.shape
        if not 1 <= batch <= MAX_BATCH_SIZE or width != TOPK:
            raise ValueError(f'hot8k plan requires contiguous int32 [1..{MAX_BATCH_SIZE},{TOPK}]')
        capacity, remainder = divmod(descriptor.numel() - 5, self.LANE_WORDS)
        if remainder or not batch <= capacity <= MAX_BATCH_SIZE:
            raise ValueError('hot8k descriptor capacity does not cover the TopK rows')
        if any(row_data.ndim != 1 or row_data.numel() < batch or not row_data.is_contiguous()
               for row_data in (latent_bases, rope_bases, active)):
            raise ValueError('hot8k row addresses and active mask must cover the TopK rows')
        num_chunks = width // self.CHUNK_SIZE
        chunk_grid = (batch, num_chunks)
        _hot8k_classify_chunks[chunk_grid](
            topk, descriptor, force, active, width, self.CHUNK_SIZE, num_chunks, self.LANE_WORDS)
        _hot8k_scan_chunks[(batch,)](descriptor, layer, latent_bases, rope_bases,
                                   num_chunks, self.LANE_WORDS)
        _hot8k_materialize_chunks[chunk_grid](
            topk, descriptor, force, active, width, self.CHUNK_SIZE, num_chunks, self.LANE_WORDS)
        _hot8k_publish[(1,)](descriptor, BATCH=batch, WORDS=descriptor.numel())
        return topk
