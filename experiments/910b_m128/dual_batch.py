"""Whole-batch projections, group-local LI, xKV refill and SFA."""
def register():
    import torch
    import torch_npu
    import hot_io
    from capacity_metadata import slice_decode_metadata as slice_metadata, use_capacity_path
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    original_forward = AscendSFAImpl.forward
    def prepare_indexer(self, hidden_states, q_c, cache, md):
        from vllm_ascend.attention import sfa_v1
        k_li, k_scale = self.indexer_select_pre_process(hidden_states, md.cos, md.sin)
        assert k_scale is None
        torch_npu.npu_scatter_nd_update_(
            cache[2].view(-1, k_li.shape[-1]),
            md.slot_mapping.view(-1, 1), k_li.view(-1, k_li.shape[-1]))
        weights = self.weights_proj(hidden_states)[0]
        q_li = self.wq_b(q_c)[0].view(-1, self.n_head, self.head_dim)
        if sfa_v1.HAS_TRITON:
            q_li = sfa_v1.rope_forward_triton_siso(
                q_li, md.cos, md.sin, rope_dim=self.qk_rope_head_dim,
                is_neox_style=self.is_rope_neox_style)
        else:
            q_rope, q_nope = torch.split(
                q_li, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
            q_rope = torch_npu.npu_rotary_mul(
                q_rope.unsqueeze(2), md.cos.view(-1, 1, 1, self.qk_rope_head_dim),
                md.sin.view(-1, 1, 1, self.qk_rope_head_dim)).squeeze(2)
            q_li = torch.cat([q_rope, q_nope], dim=-1)
        return q_li, weights

    def prepared_index(self, query, weights, cache, md):
        kwargs = dict(actual_seq_lengths_query=md.cum_query_lens,
                      actual_seq_lengths_key=md.seq_lens, block_table=md.block_table,
                      layout_query='TND', layout_key='PA_BSND',
                      sparse_count=2048, sparse_mode=3)
        if self.use_torch_npu_lightning_indexer:
            result, _ = torch_npu.npu_lightning_indexer(
                query=query, key=cache[2], weights=weights, **kwargs)
            return result
        return torch.ops._C_ascend.npu_lightning_indexer(
            query=query, key=cache[2], weights=weights, **kwargs)


    def execute(self, layer_name, hidden_states, kv_cache, md, output, cut):
        batch = md.num_input_tokens
        ranges = [(0,cut),(cut,batch)] if cut else [(0,batch)]
        io = hot_io.controller
        layer = io.by_pointer[kv_cache[0].data_ptr()]
        qkv = self.fused_qkv_a_proj(hidden_states)[0]
        q_c,kv = qkv.split([self.q_lora_rank,self.kv_lora_rank+self.qk_rope_head_dim],dim=-1)
        q_c = self.q_a_layernorm(q_c)
        q_li,weights = prepare_indexer(self,hidden_states,q_c,kv_cache,md)
        tasks = []
        for channel,(lo,hi) in zip(io.channels,ranges):
            group = slice_metadata(md,lo,hi) if cut else md
            indices = prepared_index(self,q_li[lo:hi],weights[lo:hi],kv_cache,group)
            channel.submit(layer,indices)
            tasks.append((channel,lo,hi,group,indices))

        self.exec_kv(kv,md.cos,md.sin,kv_cache,md.slot_mapping,md)
        q,pe = self._q_proj_and_k_up_proj(q_c)
        pe = self.rope_single(pe,md.cos,md.sin).contiguous()
        q = q.contiguous()
        outputs = []
        for channel,lo,hi,group,indices in tasks:
            channel.wait(layer)
            outputs.append(torch.ops._C_ascend.npu_sparse_flash_attention(
                query=q[lo:hi],key=kv_cache[0],value=kv_cache[0],sparse_indices=indices,
                scale_value=self.scale,sparse_block_size=1,block_table=channel.table[:hi-lo],
                actual_seq_lengths_query=group.cum_query_lens,actual_seq_lengths_kv=channel.lengths[:hi-lo],
                query_rope=pe[lo:hi],key_rope=kv_cache[1],layout_query="TND",layout_kv="PA_BSND",sparse_mode=3))
            channel.scatter(layer,hi-lo)
        merged = torch.cat(outputs,dim=0) if cut else outputs[0]
        output[...] = self.o_proj(self._v_up_proj(merged))[0]
        for channel,*_ in tasks:
            channel.promotion.finish_layer()
        if io.validation is not None:
            from hot8k_benchmark import classify_oracle
            template = layer % io.bank.config.period
            remapped,_ = classify_oracle(io.bank.selected[template],io.bank.force_miss[template])
            actual = torch.cat([t[-1].view(-1,2048) for t in tasks]).cpu()
            expected = torch.tensor(remapped,dtype=torch.int32).expand(batch,-1)
            assert torch.equal(actual,expected),layer
            table = torch.cat([ch.table[:hi-lo] for ch,lo,hi,_,_ in tasks])
            reference = torch.ops._C_ascend.npu_sparse_flash_attention(
                query=q,key=kv_cache[0],value=kv_cache[0],
                sparse_indices=io.selected[template].expand(batch,1,-1).contiguous(),
                scale_value=self.scale,sparse_block_size=1,block_table=table,
                actual_seq_lengths_query=md.cum_query_lens,actual_seq_lengths_kv=io.channels[0].lengths,
                query_rope=pe,key_rope=kv_cache[1],layout_query="TND",layout_kv="PA_BSND",sparse_mode=3)
            delta = merged.float()-reference.float()
            io.validation.append(dict(layer=layer,remap_exact=True,max_abs=delta.abs().max().item(),
                relative_rms=(delta.norm()/reference.float().norm().clamp_min(1e-12)).item()))
        return output

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata,
                need_gather_q_kv=False, output=None):
        md = attn_metadata
        from vllm.forward_context import get_forward_context
        ctx = get_forward_context()
        runtime_mode = getattr(getattr(ctx, 'cudagraph_runtime_mode', None), 'name', 'NONE')
        config = getattr(self, 'vllm_config', None)
        dp_size = getattr(getattr(config, 'parallel_config', None), 'data_parallel_size', 1)
        eligible = use_capacity_path(md, hidden_states, dp_size, runtime_mode)
        if not eligible:
            return original_forward(self, layer_name, hidden_states, kv_cache,
                                    md, need_gather_q_kv, output)
        assert output is not None
        assert not self.enable_mlapo and not self.enable_dsa_cp
        assert not self.use_sparse_c8_indexer and not need_gather_q_kv
        assert not self.is_kv_producer, 'KV connector is outside this demo implementation'
        plan = getattr(md, '_demo_split_plan', None)
        if runtime_mode != 'NONE':
            graph_key = getattr(md, '_demo_graph_key', None)
            if graph_key is None or graph_key != ctx.batch_descriptor:
                raise RuntimeError('Decode metadata does not match the captured split graph')
        cut = plan.n0 if plan is not None and plan.enabled else None

        return execute(self,layer_name,hidden_states,kv_cache,md,output,cut)

    AscendSFAImpl.forward = forward
