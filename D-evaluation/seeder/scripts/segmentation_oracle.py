"""Binary overlap definitions and explicit empty-case/aggregation policies."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path

def overlap(tp,fp,fn,empty_policy):
    total=2*tp+fp+fn
    if total==0:
        if empty_policy=='one':return dict(dice=1.0,iou=1.0,state='defined_empty_one')
        if empty_policy=='zero':return dict(dice=0.0,iou=0.0,state='defined_empty_zero')
        return dict(dice=None,iou=None,state='excluded_empty' if empty_policy=='exclude' else 'unknown_empty_convention')
    return dict(dice=2*tp/total,iou=tp/(tp+fp+fn),state='finite')

def mean_records(records,key):
    kept=[r for r in records if r['state']!='excluded_empty'];known=[r[key] for r in kept if r[key] is not None]
    return dict(value=sum(known)/len(known) if kept and len(known)==len(kept) else None,
                included=len(kept),excluded=len(records)-len(kept),unknown=len(kept)-len(known))

def segmentation(packet):
    policy=packet.get('both_empty_policy','unknown')
    if policy not in ('one','zero','exclude','unknown'):raise ValueError('Explicit supported empty convention required')
    if packet.get('counting_unit')!='voxel' or not isinstance(packet.get('foreground_definition'),str) or not packet['foreground_definition'].strip():raise ValueError('Explicit binary voxel foreground definition required')
    rows=packet.get('images')
    if not isinstance(rows,list) or not rows:raise ValueError('Nonempty image evidence required')
    seen=set();computed=[];groups=defaultdict(list);totals=[0,0,0]
    for row in rows:
        iid=row.get('image_id');patient=row.get('patient_id')
        if not isinstance(iid,str) or not iid or iid in seen or not isinstance(patient,str) or not patient:raise ValueError('Distinct image IDs and explicit patient groups required')
        if not isinstance(row.get('evaluation_region'),str) or not row['evaluation_region']:raise ValueError('Explicit evaluation region required')
        counts=[row.get(k) for k in ('tp','fp','fn')]
        if any(type(x) is not int or x<0 for x in counts):raise ValueError('Nonnegative integer voxel counts required')
        seen.add(iid);totals=[a+b for a,b in zip(totals,counts)];metrics=overlap(*counts,policy)
        computed.append(dict(image_id=iid,patient_id=patient,**metrics));groups[patient].append(metrics)
    per_patient={pid:{metric:mean_records(values,metric) for metric in ('dice','iou')} for pid,values in groups.items()}
    patient_macro={}
    for metric in ('dice','iou'):
        values=[];excluded=unknown=0
        for patient in per_patient.values():
            item=patient[metric]
            if not item['included']:excluded+=1
            elif item['value'] is None:unknown+=1
            else:values.append(item['value'])
        patient_macro[metric]=dict(value=sum(values)/len(values) if values and not unknown else None,included_patients=len(values)+unknown,excluded_patients=excluded,unknown_patients=unknown)
    return dict(images=computed,both_empty_policy=policy,image_macro={k:mean_records(computed,k) for k in ('dice','iou')},patient_macro=patient_macro,per_patient=per_patient,
        pooled_voxel=overlap(*totals,policy),pooled_counts=dict(zip(('tp','fp','fn'),totals)),scientific_score=None,
        limits='Binary voxel overlap only. Mean Dice is not generally the nonlinear conversion of mean IoU. Empty-case convention and averaging unit are study definitions, not universally mandated choices. No lesion detection, boundary distance, uncertainty or clinical validation inferred.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet');p.add_argument('output');a=p.parse_args();source=Path(a.packet)
    result=segmentation(json.loads(source.read_text(encoding='utf-8-sig')));result['input_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    with Path(a.output).open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('Recomputed explicit overlap definitions and denominators; no clinical score.')
