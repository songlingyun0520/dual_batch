"""Align emitted token intervals with worker graph keys and loader generations."""
import csv
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
steps = [json.loads(line) for line in (root/'steps.jsonl').read_text().splitlines()]
result = json.loads((root/'request/result.json').read_text())
context, batch = result['input_tokens'], result['batch']
layers = json.loads((root/'cache_audit.json').read_text())['layers']
times = [[] for _ in range(batch)]
for line in (root/'request/events.jsonl').read_text().splitlines():
    event = json.loads(line)
    for choice in event['chunk'].get('choices',[]):
        size = len((choice.get('logprobs') or {}).get('tokens',[]))
        times[choice['index']].extend([event['received_ns']]*size)
assert len(steps)>=112 and all(len(x)==128 for x in times)
assert result['finite_logprobs'] and layers==61 and batch==6 and context==131072
checks = json.loads((root/'attention_check.json').read_text())
assert len(checks)==layers and all(x['remap_exact'] and x['relative_rms']<=0.005 for x in checks)
matched = []
for i,step in enumerate(steps):
    cut = step['cut']
    assert step['step']==i and sorted(step['choices'])==list(range(batch))
    if step['key']!='None':
        assert f'n0={cut}, n1={cut}' in step['key']
    for channel,current in enumerate(step['loader']):
        assert current['failures']==0
        if not channel or cut:
            assert current['last_joint_lanes']==(batch//2 if cut else batch)
        if i:
            previous=steps[i-1]['loader'][channel]
            expected=layers if channel==0 or cut else 0
            assert current['joint_descriptors']-previous['joint_descriptors']==expected,(i,channel)
    if step['block']>=4 or step['offset']<4:
        continue
    intervals,lags=[],[]
    for choice,pos in zip(step['choices'],step['positions']):
        index=pos-context+1
        received=times[choice][index]
        lag=(received-step['completed_ns'])/1e6
        assert times[choice][index-1]<step['completed_ns']<=received<steps[i+1]['completed_ns'],(i,choice,lag)
        lags.append(lag)
        intervals.append((received-times[choice][index-1])/1e6)
    matched.append(dict(step=i,block=step['block'],cut=cut,client_ms=statistics.mean(intervals),
                        worker_ms=(step['completed_ns']-step['start_ns'])/1e6,
                        min_sse_lag_ms=min(lags),max_sse_lag_ms=max(lags)))
assert len(matched)==80
def stats(rows):
    tpot=statistics.mean(row['client_ms'] for row in rows)
    return dict(steps=len(rows),intervals=len(rows)*batch,client_tpot_ms=tpot,
                batch_tokens_per_s=1000*batch/tpot,worker_ms=statistics.mean(r['worker_ms'] for r in rows),
                step_p50_ms=statistics.median(r['client_ms'] for r in rows),
                step_p95_ms=statistics.quantiles([r['client_ms'] for r in rows],n=20,method='inclusive')[18])
modes=[stats([r for r in matched if r['cut']==cut]) for cut in (0,batch//2)]
report=dict(context=context,batch=batch,layers=layers,misses=128,promotion='async',
            mean_ttft_s=result['mean_client_ttft_s'],usage=result['usage'],
            whole=modes[0],split=modes[1],
            tpot_change_pct=100*(modes[1]['client_tpot_ms']/modes[0]['client_tpot_ms']-1),
            tps_change_pct=100*(modes[1]['batch_tokens_per_s']/modes[0]['batch_tokens_per_s']-1),
            segments=[stats([r for r in matched if r['block']==b]) for b in range(4)],
            verified=[r['verified'] for r in steps if 'verified' in r],
            max_sfa_abs=max(x['max_abs'] for x in checks),
            max_sfa_relative_rms=max(x['relative_rms'] for x in checks),
            loader_failures=[s['failures'] for s in steps[-1]['loader']],
            full_batch_steps=len(steps),max_alignment_lag_ms=max(r['max_sse_lag_ms'] for r in matched))
assert len(report['verified'])==2 and all(r['full_prompt_positions_per_lane']==context and r['lanes']==batch and r['misses']==128 and r['layers']==61 for r in report['verified'])
with (root/'matched_steps.csv').open('w') as out:
    writer=csv.DictWriter(out,fieldnames=matched[0])
    writer.writeheader()
    writer.writerows(matched)
(root/'summary.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
