"""Medical-AI timing evidence: explicit warmup, batch denominator and failure accounting."""
from stat_contract import finite,count,explicit
def quantile(v,q):
    v=sorted(v);p=(len(v)-1)*q;i=int(p);f=p-i;return v[i]*(1-f)+v[min(i+1,len(v)-1)]*f if v else None
def latency(p):
    explicit(p,'timing_scope','item_unit','hardware_description');rows=p['trials'];seen=set();used=[];warm=[]
    factor={'s':1,'ms':.001}.get(p['duration_unit'])
    if factor is None:raise ValueError('Explicit seconds or milliseconds required')
    for r in rows:
        if not r['trial_id'] or r['trial_id'] in seen:raise ValueError('Unique trial IDs required')
        seen.add(r['trial_id']);duration=finite(r['duration'])*factor;batch=count(r['batch_size']);done=count(r['completed_items'])
        if duration<=0 or batch==0 or done>batch or r['phase'] not in ('warmup','measurement'):raise ValueError('Invalid timing/batch/phase record')
        (warm if r['phase']=='warmup' else used).append(dict(seconds=duration,batch=batch,done=done))
    if not used:return dict(status='no_measurement_trials',warmup_trials=len(warm),latency_seconds=None,throughput=None)
    seconds=sum(r['seconds'] for r in used);d=[r['seconds'] for r in used];sizes=sorted({r['batch'] for r in used});completed=sum(r['done'] for r in used)
    return dict(status='sample_timing_summary',measured_trials=len(used),warmup_trials=len(warm),batch_sizes=sizes,total_measurement_seconds=seconds,
        trial_latency_seconds=dict(mean=sum(d)/len(d),p50=quantile(d,.5),p95=quantile(d,.95)),completed_items=completed,
        throughput_completed_items_per_second=completed/seconds if p.get('trials_run_sequentially') is True else None,
        incomplete_trials=sum(r['done']<r['batch'] for r in used),item_latency_seconds=None,
        scope='Batch wall time is not individual-item latency. Failure time retained; throughput requires non-overlapping sequential trial windows. Hardware/scope are supplied claims, not independently verified.')
