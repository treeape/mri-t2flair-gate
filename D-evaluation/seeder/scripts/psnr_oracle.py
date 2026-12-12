"""Explicit reconstruction-error aggregation; never infer intensity range or unit."""
import argparse,hashlib,json,math
from collections import defaultdict
from pathlib import Path

def finite(x):return type(x) in (int,float) and math.isfinite(x)
def encode(value):
    if value is None:return dict(value=None,state='unknown')
    if math.isinf(value):return dict(value=None,state='positive_infinity')
    return dict(value=value,state='finite')
def mean(values):return sum(values)/len(values) if values and all(v is not None for v in values) else None
def psnr(mse,data_range):return None if data_range is None else (float('inf') if mse==0 else 20*math.log10(data_range)-10*math.log10(mse))

def reconstruction(packet):
    rows=packet.get('images')
    if not isinstance(rows,list) or not rows:raise ValueError('Nonempty explicitly scoped image records required')
    seen=set();results=[];patients=defaultdict(list);sse_total=0;count_total=0;ranges=[]
    for row in rows:
        iid=row.get('image_id');patient=row.get('patient_id');count=row.get('evaluated_elements');sse=row.get('squared_error_sum');span=row.get('data_range')
        if not isinstance(iid,str) or not iid.strip() or iid in seen:raise ValueError('Distinct image IDs required')
        if not isinstance(patient,str) or not patient.strip():raise ValueError('Patient grouping must be explicit')
        if not isinstance(row.get('evaluation_region'),str) or not row['evaluation_region'].strip():raise ValueError('Evaluation region must be explicit')
        if type(count) is not int or count<=0 or not finite(sse) or sse<0:raise ValueError('Positive evaluated count and finite nonnegative squared-error sum required')
        if span is not None and (not finite(span) or span<=0):raise ValueError('Positive supplied intensity range required, or null if unknown')
        seen.add(iid);mse=sse/count;value=psnr(mse,span);patients[patient].append(value);sse_total+=sse;count_total+=count;ranges.append(span)
        results.append(dict(image_id=iid,patient_id=patient,evaluated_elements=count,evaluation_region=row['evaluation_region'],mse=mse,psnr_db=encode(value),data_range=span))
    per_patient={key:mean(values) for key,values in patients.items()}
    pooled_mse=sse_total/count_total
    common_range=ranges[0] if ranges[0] is not None and all(x==ranges[0] for x in ranges) else None
    metrics=dict(equal_image_mean_psnr_db=encode(mean([v for values in patients.values() for v in values])),
        equal_patient_mean_psnr_db=encode(mean(list(per_patient.values()))),
        psnr_of_pooled_mse_db=encode(psnr(pooled_mse,common_range)))
    return dict(images=results,patient_mean_psnr_db={p:encode(v) for p,v in per_patient.items()},metrics=metrics,pooled_mse=pooled_mse,
        unknown=[] if common_range is not None else ['Pooled-MSE PSNR has no supplied common intensity range. Unknown per-image ranges also prevent the corresponding mean; no imputation or dropping.'],
        scientific_score=None,limits='Different aggregations are distinct estimands, not interchangeable corrections. Equal-patient here means average per-image PSNR within each patient, then average patients. SSE/count must refer to the same declared evaluation region; cannot infer ROI, preprocessing, image arrays, SSIM, uncertainty or clinical benefit.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet');p.add_argument('output');a=p.parse_args();source=Path(a.packet)
    result=reconstruction(json.loads(source.read_text(encoding='utf-8-sig')));result['input_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    with Path(a.output).open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('Recomputed declared image/patient/pooled-error summaries; no clinical or solver score.')
