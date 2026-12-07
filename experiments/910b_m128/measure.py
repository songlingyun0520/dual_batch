"""Compare four 24-step segments on the same requests, then profile separately."""
import json
import os
import time
from pathlib import Path


def install():
    import torch
    import torch_npu
    import hot_io
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    root = Path(os.environ['DSV32_DEMO_DIR'])
    context = int(os.environ['DSV32_DEMO_CONTEXT'])
    execute, sample = NPUModelRunner.execute_model, NPUModelRunner.sample_tokens
    batch = int(os.environ['DSV32_MAX_NUM_SEQS'])
    step = 0
    active = profiler = None
    segment = int(os.getenv('SEGMENT','24'))

    def execute_model(self,*args,**kwargs):
        nonlocal active,step,profiler
        active = None
        self._projection_validate_step = False
        scheduled = (args[0] if args else kwargs['scheduler_output']).num_scheduled_tokens
        if (len(scheduled)==batch and set(scheduled)==set(self.input_batch.req_ids)
                and all(n==1 for n in scheduled.values())
                and self.input_batch.num_computed_tokens_cpu[:batch].min()>=context):
            block = step//segment if step<4*segment else 4+(step-4*segment)//8
            offset = step%segment if step<4*segment else (step-4*segment)%8
            cut = batch//2 if block in (1,3,5) else 0
            if offset==0:
                (root/'measure.json').write_text(json.dumps(dict(batch=batch,cut=cut)))
                print('M128_BLOCK',block,cut,flush=True)
            if block in (4,5) and offset==2 and os.getenv('PROFILE','1')=='1':
                config=torch_npu.profiler._ExperimentalConfig(profiler_level=torch_npu.profiler.ProfilerLevel.Level1)
                profiler=torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.NPU,torch_npu.profiler.ProfilerActivity.CPU],
                    record_shapes=True,experimental_config=config,
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(root/'traces'/str(cut))))
                profiler.start()
            io = hot_io.controller
            if step in (0,segment):
                torch.npu.synchronize()
                for cache in io.caches:
                    for plane in cache[:2]:
                        plane[io.pool::16].fill_(float('nan'))
            if block==5 and offset==0:
                self._projection_validate_step = True
                io.validation = []
            active = dict(step=step,block=block,offset=offset,cut=cut,
                          start_ns=time.perf_counter_ns())
            step+=1
        result=execute(self,*args,**kwargs)
        if active:
            key=self._demo_step_graph_key
            if self._projection_validate_step:
                assert key is None
                assert len(io.validation)==len(io.caches)
                (root/'attention_check.json').write_text(json.dumps(io.validation,indent=2))
                io.validation=None
            else:
                assert key and key.num_tokens==key.num_reqs==batch and key.n0==active['cut'],key
            active.update(key=repr(key),ids=list(self.input_batch.req_ids),
                          choices=[int(self.input_batch.token_ids_cpu[i,0])-100 for i in range(batch)],
                          positions=self.input_batch.num_computed_tokens_cpu[:batch].tolist())
        return result

    def sample_tokens(self,*args,**kwargs):
        nonlocal profiler,active
        result=sample(self,*args,**kwargs)
        if active:
            active['completed_ns']=time.perf_counter_ns()
            io=hot_io.controller
            if active['step'] in (0,segment):
                active['verified']=io.check_bytes()
                print('M128_VERIFIED',active['cut'],active['verified'],flush=True)
            active['loader']=[ch.loader.stats() for ch in io.channels]
            with (root/'steps.jsonl').open('a') as out:
                print(json.dumps(active),file=out)
            if profiler and active['offset']==5:
                torch.npu.synchronize()
                profiler.stop()
                profiler=None
            active=None
        return result

    NPUModelRunner.execute_model=execute_model
    NPUModelRunner.sample_tokens=sample_tokens
