"""F01: in-place replacement after the real Lightning Indexer/Top-K."""
import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from hot8k_benchmark import MAX_BATCH_SIZE, TOPK


if HAS_TRITON:
    @triton.jit
    def _rewrite(topk, template, active, WIDTH: tl.constexpr):
        lane = tl.program_id(0)
        offsets = tl.program_id(1) * 256 + tl.arange(0, 256)
        if tl.load(active + lane) != 0:
            values = tl.load(template + offsets)
        else:
            values = tl.full((256,), 0, tl.int32)
        tl.store(topk + lane * WIDTH + offsets, values)


def rewrite_topk_indices(original_topk, selected_template, active):
    batch, remainder = divmod(original_topk.numel(), TOPK)
    if (original_topk.dtype != torch.int32 or remainder or not 1 <= batch <= MAX_BATCH_SIZE
            or not original_topk.is_contiguous()):
        raise ValueError(f"hot8k rewrite requires contiguous int32 TopK{TOPK} for 1..{MAX_BATCH_SIZE} rows")
    if (selected_template.dtype != torch.int32 or selected_template.ndim != 1
            or selected_template.numel() != TOPK or not selected_template.is_contiguous()):
        raise ValueError("invalid selected template")
    if active.ndim != 1 or active.numel() < batch or not active.is_contiguous():
        raise ValueError("hot8k active mask must cover the TopK rows")
    if any(t.device != original_topk.device for t in (selected_template, active)):
        raise ValueError("hot8k selection tensors must share a device")
    _rewrite[(batch, TOPK // 256)](original_topk, selected_template, active, WIDTH=TOPK)
    return original_topk
