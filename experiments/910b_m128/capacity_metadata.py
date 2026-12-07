"""910C-style capacity slicing for the single-card 910B prefix-KV demo.

Metadata preparation runs outside captured forward. Slice boundaries use shapes;
query offsets are rebased on device so replay sees current metadata values.
This module does not change the demo's fixed-first-2048 attention semantics.
"""
import copy


def slice_decode_metadata(md, lo, hi):
    sub = copy.copy(md)
    sub.num_input_tokens = hi - lo
    sub.num_actual_tokens = max(0, min(md.num_actual_tokens - lo, hi - lo))
    sub.num_decodes = sub.num_decode_tokens = sub.num_actual_tokens
    sub.num_prefills = 0
    for field in ('slot_mapping', 'seq_lens', 'block_table', 'cos', 'sin',
                  '_demo_horizons', '_demo_block_table', '_demo_write_slots'):
        setattr(sub, field, getattr(md, field)[lo:hi])
    sub.seq_lens_cpu = None if md.seq_lens_cpu is None else md.seq_lens_cpu[lo:hi]
    offsets = md.cum_query_lens[lo:hi]
    sub.cum_query_lens = offsets if lo == 0 else offsets - md.cum_query_lens[lo - 1]
    return sub


def compact_dp_layout(md):
    n, rows = md.num_input_tokens, md.seq_lens.shape[0]
    return (0 <= md.num_actual_tokens <= rows < n
            and md.cum_query_lens.shape[0] == rows
            and md.block_table.shape[0] == rows
            and all(getattr(md, f).shape[0] == n
                    for f in ('slot_mapping', 'cos', 'sin')))


def use_capacity_path(md, hidden_states, dp_size=1, runtime_mode='NONE'):
    if md is None or not getattr(md, '_demo_decode', False):
        return False
    if dp_size > 1 and compact_dp_layout(md):
        if runtime_mode != 'NONE':
            raise RuntimeError('Compact DP metadata requires runtime NONE; cannot capture it')
        return False
    n = md.num_input_tokens
    fields = ('slot_mapping', 'seq_lens', 'cum_query_lens', 'block_table',
              'cos', 'sin', '_demo_horizons', '_demo_block_table', '_demo_write_slots')
    wrong = [f for f in fields if getattr(md, f).shape[0] != n]
    if hidden_states.shape[0] != n:
        wrong.append('hidden_states')
    if n < 1 or not 0 <= md.num_actual_tokens <= n or wrong:
        raise RuntimeError(f'Capacity decode requires one request row per token: capacity={n}, fields={wrong}')
    return True  # Capacity one keeps a single, deferred group.


def prepare_prefix_metadata(md, common, first_block_slots, dummy_slot,
                            buffers, builder_key, dummy=False):
    """Preserve native padded layout and give inactive rows a separate KV region.

    The dummy flag comes from the runner's _dummy_run, including warmup/capture.
    Never infer live request identity from a dummy/padded block-table row.
    """
    import torch
    keep = 2048
    n = md.num_input_tokens
    reqs = common.num_reqs
    actual = 0 if dummy else md.num_actual_tokens
    starts = common.query_start_loc_cpu[:reqs + 1].tolist()
    lengths = md.seq_lens_cpu[:reqs].tolist()
    first_blocks = md.block_table[:reqs, 0].cpu().tolist()
    decode = getattr(md.attn_state, 'name', '') == 'DecodeOnly'
    device = md.slot_mapping.device
    slots, rows, writes = [], [], []
    horizons = [1] * n
    decode_writes = [-1] * n
    real_counts = []
    segments = []
    prefill_slots = [-1]*n
    for i, end in enumerate(lengths):
        lo, hi = min(starts[i], actual), min(starts[i + 1], actual)
        count = max(0, hi - lo)
        real_counts.append(count)
        slot = 0
        if count:
            block = first_blocks[i]
            if block not in first_block_slots:
                raise RuntimeError(f'No live compact KV owner for request row {i}, block {block}')
            slot = first_block_slots[block]
        slots.append(slot)
        begin = end - count
        if count:
            segments.append((slot,lo,hi,begin))
        for t in range(lo, hi):
            position = begin + t - lo
            horizons[t] = min(end, keep) if decode else min(end, keep) - count + t - lo + 1
            if position < 8192:
                prefill_slots[t] = slot*8192+position
            decode_writes[t] = (dummy_slot*64+(slot+1)*16)*128-1
    md._demo_decode = decode
    md._segments = segments
    md._prefill_slots = torch.tensor(prefill_slots,dtype=torch.long,device=device)
    md._demo_write_slots = torch.tensor(decode_writes,dtype=torch.long,device=device)
    md._demo_horizons = torch.tensor(horizons, dtype=torch.int32, device=device)
    base = torch.tensor(slots, dtype=md.block_table.dtype, device=device)[:, None] * 64
    md._demo_block_table = base + torch.arange(16, device=device, dtype=md.block_table.dtype)[None, :]
    # Copy before masking: runner-owned buffers may be shared with other backends.
    md.slot_mapping = md.slot_mapping.clone()
    md.slot_mapping[actual:].fill_(-1)
    if decode:
        inactive = torch.tensor([c == 0 for c in real_counts], device=device)
        md.seq_lens = md.seq_lens.clone()
        md.seq_lens.masked_fill_(inactive, 1)
        md.seq_lens_cpu = md.seq_lens_cpu.clone()
        md.seq_lens_cpu[torch.tensor([c == 0 for c in real_counts])] = 1
        md.block_table = md.block_table.clone()
        md.block_table[inactive] = 0  # Indexer reads legal storage; writes stay -1.
        fields = ('_demo_write_slots', '_demo_horizons', '_demo_block_table',
                  'cos', 'sin', 'seq_lens', 'cum_query_lens', 'slot_mapping', 'block_table')
        for field in fields:
            value = getattr(md, field)
            # Actual request count must NOT be part of the key: a capacity graph
            # needs the same addresses for capture, partial replay and full replay.
            key = (builder_key, n, field, tuple(value.shape))
            if key not in buffers:
                buffers[key] = value.clone()
            else:
                buffers[key].copy_(value)
            setattr(md, field, buffers[key])
    return dict(capacity=n, actual=actual, slots=slots, query_lengths=real_counts,
                seq_lengths=lengths, dummy=dummy)
