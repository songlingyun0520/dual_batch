"""Stream complete requests; preserve client timings and server histogram deltas."""
import argparse,json,math,statistics,time,urllib.request
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--base-url',default='http://127.0.0.1:8058')
p.add_argument('--model',default='deepseek-v3.2-shape-demo')
p.add_argument('--batch',type=int,required=True)
p.add_argument('--input-tokens',type=int,required=True)
p.add_argument('--output-tokens',type=int,default=128)
p.add_argument('--mode',choices=['nosplit','split','paired'],required=True)
p.add_argument('--control-dir',type=Path)
p.add_argument('--output-dir',type=Path,required=True)
a=p.parse_args()
assert a.batch>0 and a.input_tokens>0 and a.output_tokens>=2
root=a.output_dir
root.mkdir(parents=True,exist_ok=False)
if a.control_dir and a.mode!='paired':
    temporary=a.control_dir/'measure.tmp'
    temporary.write_text(json.dumps(dict(batch=a.batch,cut=a.batch//2 if a.mode=='split' else 0)))
    temporary.replace(a.control_dir/'measure.json')

def metrics():
    try:
        with urllib.request.urlopen(a.base_url+'/metrics',timeout=30) as r:return r.read().decode()
    except Exception as exc:
        (root/'metrics-error.log').write_text(repr(exc))
        return ''

def value(text,name):
    return sum(float(line.split()[-1]) for line in text.splitlines()
               if line.startswith('vllm:'+name+'{') or line.startswith('vllm:'+name+' '))

before=metrics();(root/'metrics-before.txt').write_text(before)
payload=dict(model=a.model,prompt=[[100+i]*a.input_tokens for i in range(a.batch)],
             max_tokens=a.output_tokens,temperature=0,ignore_eos=True,logprobs=1,
             stream=True,stream_options={'include_usage':True})
request=urllib.request.Request(a.base_url+'/v1/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
states=[dict(times_s=[],tokens=[],logprobs=[],finish_reason=None) for _ in range(a.batch)]
usage=None; started=time.perf_counter()
print('START',a.mode,a.input_tokens,a.batch,flush=True)
try:
    with (root/'events.jsonl').open('w') as events:
        with urllib.request.urlopen(request,timeout=7200) as response:
            for raw in response:
                if not raw.startswith(b'data:'):continue
                data=raw[5:].strip()
                if data==b'[DONE]':break
                chunk=json.loads(data); received=time.perf_counter()-started
                events.write(json.dumps(dict(received_s=received,received_ns=time.perf_counter_ns(),chunk=chunk),ensure_ascii=False)+'\n')
                if chunk.get('error'):raise RuntimeError(chunk['error'])
                if chunk.get('usage'):usage=chunk['usage']
                for choice in chunk.get('choices',[]):
                    state=states[choice['index']]; log=choice.get('logprobs') or {}
                    tokens=log.get('tokens') or []
                    state['times_s'].extend([received]*len(tokens))
                    state['tokens'].extend(tokens);state['logprobs'].extend(log.get('token_logprobs') or [])
                    if choice.get('finish_reason'):state['finish_reason']=choice['finish_reason']
    elapsed=time.perf_counter()-started
    after=metrics();(root/'metrics-after.txt').write_text(after)
    assert usage and usage['prompt_tokens']==a.batch*a.input_tokens and usage['completion_tokens']==a.batch*a.output_tokens,usage
    per_request=[]
    for i,state in enumerate(states):
        assert len(state['tokens'])==len(state['logprobs'])==a.output_tokens,(i,len(state['tokens']))
        assert state['finish_reason']=='length',state['finish_reason']
        assert all(v is not None and math.isfinite(v) for v in state['logprobs'])
        t=state['times_s']
        per_request.append(dict(index=i,ttft_s=t[0],tpot_ms=1000*(t[-1]-t[0])/(len(t)-1),completion_s=t[-1]))
    server={}
    for name in ['time_to_first_token_seconds','inter_token_latency_seconds','request_time_per_output_token_seconds','e2e_request_latency_seconds']:
        count=value(after,name+'_count')-value(before,name+'_count')
        total=value(after,name+'_sum')-value(before,name+'_sum')
        server[name]=dict(count=count,sum=total,mean=total/count if count else None)
    first_all=max(s['times_s'][0] for s in states)
    last_all=max(s['times_s'][-1] for s in states)
    # Every sequence contributes output_tokens-1 tokens after its own first token.
    # This is a batch decode-phase rate, distinct from full-request wall-clock TPS.
    decode_interval=last_all-min(s['times_s'][0] for s in states)
    result=dict(mode=a.mode,batch=a.batch,input_tokens=a.input_tokens,output_tokens=a.output_tokens,
                usage=usage,elapsed_s=elapsed,mean_client_ttft_s=statistics.mean(s['ttft_s'] for s in per_request),
                mean_client_tpot_ms=statistics.mean(s['tpot_ms'] for s in per_request),
                full_request_output_tps=a.batch*a.output_tokens/elapsed,
                decode_phase_output_tps=a.batch*(a.output_tokens-1)/decode_interval,
                first_all_s=first_all,last_all_s=last_all,client_per_request=per_request,
                server_metrics=server,finite_logprobs=True)
    (root/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    (root/'streams.json').write_text(json.dumps(states,ensure_ascii=False))
    print('COMPLETE',json.dumps({k:v for k,v in result.items() if k not in ['client_per_request','server_metrics']},ensure_ascii=False),flush=True)
except Exception as exc:
    (root/'failure.json').write_text(json.dumps(dict(error=repr(exc),elapsed_s=time.perf_counter()-started),indent=2))
    raise
