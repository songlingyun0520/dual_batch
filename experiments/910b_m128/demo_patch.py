"""Opt-in patches for an inaccurate but complete single-NPU V3.2 demo.

Activated only by DSV32_SHAPE_DEMO=1 and this directory on PYTHONPATH.
Does not modify installed vLLM / vLLM-Ascend files.
"""
import os


def register():
    if os.environ.get('DSV32_SHAPE_DEMO') != '1':
        return
    import json
    from pathlib import Path
    import torch
    from vllm.model_executor.models import deepseek_v2 as ds
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadataBuilder
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    if getattr(ds, '_shape_demo_patched', False):
        return
    ds._shape_demo_patched = True
    import hot_io
    cpu_enabled = os.environ.get("DSV32_CPU_KV") == "1"
    if cpu_enabled:
        raise RuntimeError('Legacy CPU loader conflicts with M128')
    from capacity_metadata import prepare_prefix_metadata
    from split_ratio import SplitRatio, parse_batch_ratios
    from dataclasses import dataclass
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor

    @dataclass(frozen=True)
    class RatioGraphDescriptor(BatchDescriptor):
        n0: int = 0
        n1: int = 0

    ratio = SplitRatio.parse(os.environ.get('DSV32_SPLIT_RATIO', 'equal_seed'))
    batch_ratios = parse_batch_ratios(os.environ.get('DSV32_BATCH_RATIOS', ''))
    trace_steps = os.environ.get('DSV32_TRACE_SPLIT_STEPS') == '1'
    audit_dir = Path(os.environ['DSV32_DEMO_DIR'])
    sweep_path = audit_dir / 'sweep.json'
    sweep = json.loads(sweep_path.read_text())
    capture_cut = None
    dummy_depth = 0
    dummy_plan = None
    step_plan = None
    step_graph_key = None
    original_prepare_inputs = NPUModelRunner._prepare_inputs
    original_build_attention_metadata = NPUModelRunner._build_attention_metadata
    original_determine_batch = NPUModelRunner._determine_batch_execution_and_padding

    def plan_for(batch):
        if capture_cut is not None:
            return SplitRatio.parse('unsplit' if capture_cut == 0 else str(capture_cut / batch)).plan(batch)
        control = json.loads((audit_dir / 'measure.json').read_text())
        if control['batch'] == batch:
            return SplitRatio.parse('unsplit' if control['cut'] == 0 else str(control['cut'] / batch)).plan(batch)
        return batch_ratios.get(batch, ratio).plan(batch)

    original_warmup_and_capture = NPUModelRunner._warmup_and_capture

    def warmup_and_capture(self, desc, *args, **kwargs):
        nonlocal capture_cut
        try:
            for cut in sweep[str(desc.num_tokens)]:
                capture_cut = cut
                original_warmup_and_capture(self, desc, *args, **kwargs)
                torch.npu.synchronize()
        finally:
            capture_cut = None

    NPUModelRunner._warmup_and_capture = warmup_and_capture

    def supported_runner(self):
        parallel = self.parallel_config
        return (
            self.use_sparse and self.speculative_config is None and not self.use_cp
            and parallel.tensor_parallel_size == parallel.data_parallel_size
            == parallel.pipeline_parallel_size == 1
            and not parallel.enable_dbo and self.lora_config is None
            and self.vllm_config.kv_transfer_config is None
        )

    def prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        self._demo_pending_split = None
        prepared = original_prepare_inputs(self, scheduler_output, num_scheduled_tokens)
        batch = self.input_batch.num_reqs
        if (supported_runner(self)
                and self.attn_state.name == 'DecodeOnly'
                and (num_scheduled_tokens == 1).all()
                and (self.input_batch.num_computed_tokens_cpu[:batch]
                     >= self.input_batch.num_prompt_tokens[:batch]).all()):
            requests = tuple(self.input_batch.req_ids)
            if len(requests) != batch or len(num_scheduled_tokens) != batch:
                raise RuntimeError('Decode request order does not match scheduled tokens')
            self._demo_pending_split = (requests, plan_for(batch))
        return prepared

    def determine_batch(self, *args, **kwargs):
        self._demo_step_graph_key = None
        if getattr(self, '_projection_validate_step', False):
            kwargs['force_eager'] = True
        result = original_determine_batch(self, *args, **kwargs)
        mode, desc, *rest = result
        if mode == CUDAGraphMode.NONE:
            return result
        pending = getattr(self, '_demo_pending_split', None)
        plan = dummy_plan if dummy_depth else (pending[1] if pending is not None else None)
        if (mode == CUDAGraphMode.FULL and plan is not None and desc.uniform
                and desc.num_tokens == desc.num_reqs == plan.batch and not desc.has_lora):
            key = RatioGraphDescriptor(
                num_tokens=desc.num_tokens, num_reqs=desc.num_reqs, uniform=desc.uniform,
                has_lora=desc.has_lora, num_active_loras=desc.num_active_loras,
                n0=plan.n0, n1=plan.n1)
            entries = getattr(self.model, 'concrete_aclgraph_entries', {})
            entry = entries.get(key)
            if dummy_depth or (entry is not None and entry.aclgraph is not None):
                self._demo_step_graph_key = key
                return (mode, key, *rest)
        if dummy_depth:
            raise RuntimeError('Only exact-shape, uniform decode ACL graphs are supported')
        return original_determine_batch(self, *args, **(kwargs | {'force_eager': True}))

    def build_attention_metadata(self, *args, **kwargs):
        nonlocal step_plan, step_graph_key
        pending = None if dummy_depth else getattr(self, '_demo_pending_split', None)
        if not dummy_depth:
            self._demo_pending_split = None
        if pending is not None and pending[0] != tuple(self.input_batch.req_ids):
            raise RuntimeError('Request order changed after making the decode split plan')
        previous = step_plan, step_graph_key
        step_plan = dummy_plan if dummy_depth else (pending[1] if pending is not None else None)
        step_graph_key = getattr(self, '_demo_step_graph_key', None)
        try:
            return original_build_attention_metadata(self, *args, **kwargs)
        finally:
            step_plan, step_graph_key = previous

    NPUModelRunner._prepare_inputs = prepare_inputs
    NPUModelRunner._build_attention_metadata = build_attention_metadata
    NPUModelRunner._determine_batch_execution_and_padding = determine_batch

    original_dummy_run = NPUModelRunner._dummy_run
    def dummy_run(self, *args, **kwargs):
        nonlocal dummy_depth, dummy_plan
        previous = dummy_plan
        dummy_plan = None
        if kwargs.get('uniform_decode') and not kwargs.get('is_profile') and supported_runner(self):
            dummy_plan = plan_for(args[0] if args else kwargs['num_tokens'])
        dummy_depth += 1
        try:
            return original_dummy_run(self, *args, **kwargs)
        finally:
            dummy_depth -= 1
            dummy_plan = previous
    NPUModelRunner._dummy_run = dummy_run
    keep = 2048
    request_slots = {}
    first_block_slots = {}
    allocated_caches = {}
    max_batch_seen = 0
    max_decode_batch_seen = 0
    max_prefill_batch_seen = 0
    metadata_steps = 0
    decode_buffers = {}

    # Keep DeepseekV2MoE.forward, AscendFusedMoE, native fused gating,
    # dispatch/GMM/activation/combine unchanged. Only storage and IDs change.
    from vllm_ascend.ops.fused_moe import fused_moe as fm
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
    physical_experts = 8
    original_factory = ds.SharedFusedMoE
    original_create = UnquantizedFusedMoEMethod.create_weights
    original_post = fm.AscendUnquantizedFusedMoEMethod.process_weights_after_loading
    original_select = fm.select_experts
    raw_weights = {}
    packed_weights = {}

    def shared_factory(*args, **kwargs):
        assert kwargs['num_experts'] == 256
        kwargs['num_experts'] = physical_experts
        return original_factory(*args, **kwargs)

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **attrs):
        assert num_experts == physical_experts
        key = (hidden_size, intermediate_size_per_partition, params_dtype)
        if key not in raw_weights:
            original_create(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **attrs)
            raw_weights[key] = (layer.w13_weight, layer.w2_weight)
        else:
            layer.register_parameter('w13_weight', raw_weights[key][0])
            layer.register_parameter('w2_weight', raw_weights[key][1])

    def post_weights(self, layer):
        key = tuple(layer.w13_weight.shape)
        if key not in packed_weights:
            original_post(self, layer)
            packed_weights[key] = (layer.w13_weight, layer.w2_weight)
        else:
            layer.w13_weight, layer.w2_weight = packed_weights[key]

    def select_experts(*args, **kwargs):
        # Actual vLLM-Ascend fused top-k still sees 256 router scores.
        weights, ids = original_select(*args, **kwargs)
        return weights, ids.remainder(physical_experts)

    ds.SharedFusedMoE = shared_factory
    UnquantizedFusedMoEMethod.create_weights = create_weights
    fm.AscendUnquantizedFusedMoEMethod.process_weights_after_loading = post_weights
    fm.select_experts = select_experts

    original_allocate = NPUModelRunner._allocate_kv_cache_tensors
    original_reshape = NPUModelRunner._reshape_kv_cache_tensors

    def allocate(self, cache_config):
        if not self.use_sparse:
            return original_allocate(self, cache_config)
        capacity = self.scheduler_config.max_num_seqs
        assert not self.use_sparse_c8_indexer
        specs = self._get_layer_kv_cache_specs(cache_config)
        caches = {}
        for name, spec in specs.items():
            if name in self.runner_only_attn_layers:
                continue
            assert spec.block_size == 128
            # 64 hot pages and 16 refill pages per request.
            # Indexer keys retain full logical context so real top-k still runs.
            caches[name] = (
                torch.zeros((capacity * 80, 128, 1, 512), dtype=spec.dtype, device=self.device),
                torch.zeros((capacity * 80, 128, 1, 64), dtype=spec.dtype, device=self.device),
                torch.zeros((cache_config.num_blocks, 128, 1, 128), dtype=spec.dtype, device=self.device),
            )
        audit = {
            'layers': len(caches), 'max_num_seqs': capacity,
            'attention_cache_tokens_per_sequence_per_layer': 10240,
            'logical_blocks': cache_config.num_blocks,
            'index_cache_tokens_per_layer': cache_config.num_blocks * 128,
            'attention_cache_bytes': sum(t.numel()*t.element_size() for c in caches.values() for t in c[:2]),
            'index_cache_bytes': sum(c[2].numel()*c[2].element_size() for c in caches.values()),
        }
        print('DEMO_CACHE '+json.dumps(audit), flush=True)
        from pathlib import Path
        Path(os.environ['DSV32_DEMO_DIR'], 'cache_audit.json').write_text(json.dumps(audit, indent=2))
        allocated_caches.update(caches)
        hot_io.controller = hot_io.Controller(caches,capacity,int(os.environ["DSV32_DEMO_CONTEXT"]))
        return caches

    def reshape(self, config, raw):
        if self.use_sparse:
            return raw
        return original_reshape(self, config, raw)

    NPUModelRunner._allocate_kv_cache_tensors = allocate
    NPUModelRunner._reshape_kv_cache_tensors = reshape
    original_exec_kv = AscendSFAImpl.exec_kv
    original_indexer = AscendSFAImpl.indexer_select_post_process
    original_update = NPUModelRunner._update_states
    original_build = AscendSFAMetadataBuilder.build
    original_zero = NPUModelRunner._zero_block_ids

    def zero_blocks(self, block_ids):
        if not self.use_sparse:
            return original_zero(self, block_ids)
        # Scheduler block IDs address only the full indexer cache. Compact
        # attention storage is cleared separately when a request gets a slot.
        ids = torch.tensor(block_ids, device=self.device, dtype=torch.long)
        for cache in allocated_caches.values():
            cache[2].index_fill_(0, ids, 0)

    def update_states(self, scheduler_output):
        retired = set(scheduler_output.finished_req_ids)
        retired.update(getattr(scheduler_output, 'preempted_req_ids', None) or ())
        for req in retired:
            slot = request_slots.pop(req, None)
            if slot is not None:
                hot_io.controller.release(req, slot)
        original_update(self, scheduler_output)
        for req in scheduler_output.num_scheduled_tokens:
            if req not in request_slots:
                free = set(range(self.scheduler_config.max_num_seqs)) - set(request_slots.values())
                assert free, 'No free compact KV slot'
                slot = request_slots[req] = min(free)
                hot_io.controller.acquire(req,slot)
                for cache in allocated_caches.values():
                    for tensor in cache[:2]:
                        tensor[slot*64:(slot+1)*64].zero_()
                        base = hot_io.controller.pool+slot*16
                        tensor[base:base+16].zero_()
        first_block_slots.clear()
        for req, slot in request_slots.items():
            state = self.requests.get(req)
            if state is not None and state.block_ids[0]:
                first_block_slots[state.block_ids[0][0]] = slot

    def build_metadata(self, common_prefix_len, common_attn_metadata, fast_build=False):
        nonlocal max_batch_seen, max_decode_batch_seen, max_prefill_batch_seen, metadata_steps
        md = original_build(self, common_prefix_len, common_attn_metadata, fast_build)
        audit = prepare_prefix_metadata(
            md, common_attn_metadata, first_block_slots,
            self.vllm_config.scheduler_config.max_num_seqs,
            decode_buffers, (id(self), step_graph_key), dummy=bool(dummy_depth))
        if md._demo_decode and step_plan is not None:
            if md.num_actual_tokens != step_plan.batch:
                raise RuntimeError('Decode metadata does not match the request split plan')
            md._demo_split_plan = step_plan
            md._demo_graph_key = step_graph_key
            audit.update(step_plan.as_record(md.num_input_tokens))
            if step_graph_key is not None and dummy_depth:
                print(f'DEMO_GRAPH_CAPTURE {step_graph_key}', flush=True)
        if md._demo_decode and hot_io.controller is not None:
            hot_io.controller.prepare(audit,step_plan.n0 if step_plan and step_plan.enabled else 0)
        metadata_steps += 1
        if not dummy_depth:
            audit.update(metadata_steps=metadata_steps, strategy='request_ratio',
                         execution_mode='graph' if step_graph_key is not None else 'eager',
                         graph_key=repr(step_graph_key) if step_graph_key is not None else None)
            (audit_dir / 'batch_audit.json').write_text(json.dumps(audit, indent=2))
            if trace_steps and step_plan is not None:
                with (audit_dir / 'split_steps.jsonl').open('a') as output:
                    output.write(json.dumps(audit) + '\n')
        return md

    NPUModelRunner._update_states = update_states
    NPUModelRunner._zero_block_ids = zero_blocks
    AscendSFAMetadataBuilder.build = build_metadata

    def exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, metadata):
        if metadata._demo_decode:
            return original_exec_kv(self,kv_no_split,cos,sin,kv_cache,
                                    metadata._demo_write_slots,metadata)
        return hot_io.controller.save(self,kv_no_split,cos,sin,kv_cache,metadata)

    def indexer(self, *args, **kwargs):
        with torch.profiler.record_function('demo.real_lightning_indexer'):
            return original_indexer(self, *args, **kwargs)

    def sparse(self, ql_nope, q_pe, kv_cache, indices, metadata, query_lens, key_lens):
        retained = key_lens.clamp(max=keep)
        ids = torch.arange(keep, device=indices.device, dtype=indices.dtype)
        ids = ids.view(*([1]*(indices.ndim-1)), keep).expand_as(indices)
        # Keep causal indices valid for the kernel's capped KV length; padding
        # is -1. For later prefill chunks, values intentionally lose accuracy.
        qcount = ql_nope.shape[0]
        horizons = metadata._demo_horizons
        horizons = horizons.reshape(qcount, *([1]*(indices.ndim-1)))
        indices = torch.where(ids < horizons, ids, -1).contiguous()
        block_table = metadata._demo_block_table
        with torch.profiler.record_function('demo.real_sparse_flash_attention'):
            out = torch.ops._C_ascend.npu_sparse_flash_attention(
                query=ql_nope, key=kv_cache[0], value=kv_cache[0], sparse_indices=indices,
                scale_value=self.scale, sparse_block_size=1, block_table=block_table,
                actual_seq_lengths_query=query_lens, actual_seq_lengths_kv=retained,
                query_rope=q_pe, key_rope=kv_cache[1], layout_query='TND',
                layout_kv='PA_BSND', sparse_mode=3,
            )
        if not getattr(self, '_demo_logged_sfa', False):
            self._demo_logged_sfa = True
            print('DEMO_SFA '+json.dumps({'q_shape': list(ql_nope.shape), 'kv_shape': list(kv_cache[0].shape), 'indices_shape': list(indices.shape)}), flush=True)
        return out

    AscendSFAImpl.exec_kv = exec_kv
    AscendSFAImpl.indexer_select_post_process = indexer
    AscendSFAImpl._execute_sparse_flash_attention_process = sparse
    from dual_batch import register as register_dual_batch
    register_dual_batch()
    from measure import install
    install()
    print('DEMO_PATCH active: 61-layer complete demo config, shared MoE weights, compact prefix KV, real indexer + SFA', flush=True)
