"""Audit supplied sample/group memberships and fit provenance; never rewrite execution."""
import argparse,hashlib,json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

def memberships(packet):
    rows=packet.get('records');declared=packet.get('declared_disjoint_by')
    if not isinstance(rows,list) or not rows:raise ValueError('Nonempty membership records required')
    if not isinstance(declared,list) or any(k not in ('sample_id','patient_id','site_id') for k in declared):raise ValueError('Explicit disjointness policy required')
    sets={k:defaultdict(set) for k in ('sample_id','patient_id','site_id')};missing=defaultdict(list);by_sample=defaultdict(set);identities={};duplicates=[];seen=set()
    for row in rows:
        sample=row.get('sample_id');split=row.get('split')
        if any(not isinstance(x,str) or not x.strip() for x in (sample,split)):raise ValueError('Sample and split IDs required')
        identity=(row.get('patient_id'),row.get('site_id'))
        if sample in identities and identities[sample]!=identity:raise ValueError('Conflicting identity for sample '+sample)
        identities[sample]=identity;by_sample[sample].add(split)
        key=(sample,split)
        if key in seen:duplicates.append(dict(sample_id=sample,split=split));continue
        seen.add(key)
        for field in sets:
            value=row.get(field)
            if value is None or value=='':missing[field].append(sample)
            elif not isinstance(value,str):raise ValueError('Identifiers must be strings')
            else:sets[field][split].add(value)
    splits=sorted({r['split'] for r in rows});overlaps=[];checks=[]
    for field in sets:
        field_overlaps=[]
        for first,second in combinations(splits,2):
            common=sorted(sets[field][first]&sets[field][second])
            if common:field_overlaps.append(dict(by=field,splits=[first,second],ids=common,count=len(common)))
        overlaps.extend(field_overlaps)
        if field in declared:
            state='contradicted' if field_overlaps else ('unknown' if missing[field] else 'consistent_with_supplied_records')
            checks.append(dict(by=field,status=state,missing_record_ids=missing[field]))
    fits=[]
    for operation in packet.get('fit_operations',[]):
        name=operation.get('name');ids=operation.get('fit_sample_ids');allowed=operation.get('allowed_splits')
        if not isinstance(name,str) or not name or not isinstance(allowed,list) or not allowed or any(not isinstance(s,str) or not s for s in allowed):raise ValueError('Fit operation needs name and explicit allowed splits')
        if ids is None:
            fits.append(dict(name=name,status='unknown',reason='Fit membership not supplied'));continue
        if not isinstance(ids,list) or any(not isinstance(i,str) for i in ids) or len(set(ids))!=len(ids):raise ValueError('Unique fit sample IDs required')
        unknown=[i for i in ids if i not in by_sample];outside=[dict(sample_id=i,splits=sorted(by_sample[i]-set(allowed))) for i in ids if i in by_sample and by_sample[i]-set(allowed)]
        fits.append(dict(name=name,status='contradicted' if outside else ('unknown' if unknown else 'consistent_with_supplied_records'),outside_allowed=outside,unknown_ids=unknown,allowed_splits=allowed))
    return dict(unique_samples=len(by_sample),split_counts={s:{field:len(sets[field][s]) for field in sets} for s in splits},overlaps=overlaps,declared_disjointness=checks,duplicate_rows=duplicates,
        fit_operations=fits,scientific_score=None,limits='Evidence audit only: no inference about absent IDs, site independence, actual model fitting beyond supplied provenance, or clinical generalization. Overlap and method deficiencies cannot be repaired by changing manuscript prose or relabelling records.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet');p.add_argument('output');a=p.parse_args();source=Path(a.packet)
    result=memberships(json.loads(source.read_text(encoding='utf-8-sig')));result['input_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    with Path(a.output).open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print('Audited supplied membership and fitting provenance; no actual experiment modified.')
