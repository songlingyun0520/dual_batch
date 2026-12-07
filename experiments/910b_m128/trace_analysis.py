"""Pair device EVENT_WAIT with the immediately dependent SFA by execution order."""
import csv
import json
import statistics
import sys
import tarfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

root = Path(sys.argv[1])
batch = json.loads((root/'cache_audit.json').read_text())['max_num_seqs']
copies_per_layer = 2 * batch
per_layer = []
summary = {}
def analyze(trace, cut):
    groups = 2 if cut else 1
    pid = next(e['pid'] for e in trace if e.get('name')=='SparseFlashAttention')
    events = [e for e in trace if e.get('pid')==pid and e.get('ph')=='X'
              and e.get('name') not in ('CAPTURE_WAIT','CAPTURE_RECORD')]
    # Some CANN exports repeat identical records at profiling buffer boundaries.
    # Keep distinct events that happen to share a timestamp.
    by_identity = {}
    unique = []
    for e in events:
        key = (e['tid'], e['name'], e['ts'], e['dur'])
        bucket = by_identity.setdefault(key, [])
        if e not in bucket:
            bucket.append(e)
            unique.append(e)
    duplicates = len(events) - len(unique)
    events = unique
    origin = Decimal(str(events[0]['ts']))
    for e in events:
        e['start']=float(Decimal(str(e['ts']))-origin)
        e['end']=e['start']+float(e['dur'])
    events.sort(key=lambda e:e['start'])
    def select(name):
        return [e for e in events if e['name'].startswith(name)]
    sfa=select('SparseFlashAttention')
    li=select('LightningIndexerVllm')
    plan=select('_hot8k_publish_')
    rewrite=select('_rewrite_')
    assert len(sfa)==len(li)==len(plan)==len(rewrite)==4*61*groups
    # The 61-layer graph spans several physical compute streams.
    compute={e['tid'] for e in sfa}
    waits=[e for e in select('EVENT_WAIT') if e['tid'] in compute]
    copies=select('MEMCPY_ASYNC')
    counts=Counter(e['tid'] for e in copies)
    h2d=sorted(k for k,n in counts.items() if n==4*61*copies_per_layer//groups)
    assert len(h2d)==groups and len(waits)==len(sfa),(compute,counts,len(waits))
    # The completion stream waits for H2D, uploads status, records the external event.
    status=sorted(k for k,n in counts.items() if n==244 and k not in compute)
    assert len(status)==groups
    ready=[[e for e in select('EVENT_RECORD') if e['tid']==s] for s in status]
    transfers=[[e for e in copies if e['tid']==s] for s in h2d]
    count=copies_per_layer//groups
    samples=[]
    for i in range(244):
        step,layer=divmod(i,61)
        row=dict(cut=cut,step=step,layer=layer,wait0_us=0.,wait1_us=0.,li_us=0.,sfa_us=0.,
                 planner_us=0.,refill0_us=0.,refill1_us=0.,payload_copy_sum_us=0.)
        for g in range(2):
            for metric in ('to_first_copy','copy_span','to_ready','dma_over_other_kernel'):
                row[f'{metric}{g}_us']=0.
        for group in range(groups):
            j=i*groups+group
            attn,w,p=sfa[j],waits[j],plan[j]
            done=ready[group][i]
            payload=transfers[group][i*count:(i+1)*count]
            assert p['end']<=payload[0]['start'] and payload[-1]['end']<=done['end']+1
            assert p['end']<=w['start'] and done['start']<=attn['start']+1
            assert -1<=attn['start']-w['end']<100, (i,j,attn['start']-w['end'])
            row[f'wait{group}_us']=float(w['dur'])
            row[f'refill{group}_us']=done['end']-p['end']
            row['payload_copy_sum_us']+=sum(float(e['dur']) for e in payload)
            row[f'to_first_copy{group}_us']=payload[0]['start']-p['end']
            row[f'copy_span{group}_us']=payload[-1]['end']-payload[0]['start']
            row[f'to_ready{group}_us']=done['end']-payload[-1]['end']
            if groups==2:
                other = li[j+1] if group==0 else sfa[j-1]
                row[f'dma_over_other_kernel{group}_us']=sum(
                    max(0.,min(other['end'],e['end'])-max(other['start'],e['start'])) for e in payload)
            row['li_us']+=float(li[j]['dur'])
            row['sfa_us']+=float(attn['dur'])
            row['planner_us']+=p['end']-rewrite[j]['start']
        row['wait_us']=row['wait0_us']+row['wait1_us']
        per_layer.append(row)
        if step: samples.append(row)
    out=dict(duplicate_records_removed=duplicates,steps=3,layers_per_step=61,h2d_copies_per_layer=copies_per_layer)
    for k in samples[0]:
        if k.endswith('_us'):
            values=[r[k] for r in samples]
            out[k]=dict(mean=statistics.mean(values),median=statistics.median(values),
                        p95=statistics.quantiles(values,n=20,method='inclusive')[18])
    return out

archive=root/'device_trace.tar.gz'
if archive.exists():
    with tarfile.open(archive) as f:
        for item in f:
            cut=int(item.name.split('/traces/')[1].split('/')[0])
            summary[str(cut)]=analyze(json.load(f.extractfile(item)),cut)
else:
    for cut in (0,batch//2):
        path,=list((root/'traces'/str(cut)).rglob('trace_view.json'))
        with path.open() as f: summary[str(cut)]=analyze(json.load(f),cut)
assert set(summary)=={'0',str(batch//2)}
with (root/'device_layers.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=per_layer[0])
    w.writeheader()
    w.writerows(per_layer)
(root/'device_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
