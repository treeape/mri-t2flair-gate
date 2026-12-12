"""ID-level cohort flow, overlapping exclusions and unknown outcome accounting."""

def cohort_flow(p):
    rows=p['records'];ids=[r['sample_id'] for r in rows]
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Unique nonempty sample records required')
    reason_set=set(p['declared_exclusion_reasons']);counts={r:0 for r in reason_set};excluded=[];included=[]
    for r in rows:
        if set(r['exclusion_reasons'])-reason_set:raise ValueError('Undeclared exclusion reason')
        if len(r['exclusion_reasons'])!=len(set(r['exclusion_reasons'])):raise ValueError('Duplicate reason in sample')
        if r['exclusion_reasons']:
            excluded.append(r)
            for reason in r['exclusion_reasons']:counts[reason]+=1
        else:included.append(r)
    patients=[r.get('patient_id') for r in included];missing=sum(r.get('outcome') is None for r in included)
    for r in included:
        if r.get('outcome') is not None and (type(r['outcome']) is not int or r['outcome'] not in (0,1)):raise ValueError('Outcome must be binary or null')
    return dict(screened_samples=len(rows),excluded_unique_samples=len(excluded),included_samples=len(included),exclusions_by_reason=counts,
        overlapping_exclusion_samples=sum(len(r['exclusion_reasons'])>1 for r in excluded),
        included_unique_patients=len(set(patients)) if all(x is not None and x!='' for x in patients) else None,
        outcome_known=len(included)-missing,outcome_missing=missing,positive_known=sum(r.get('outcome')==1 for r in included),
        scope='Counts at supplied sample level. Missing outcomes remain unknown; overlapping exclusions must not be summed as mutually exclusive. No missing-at-random assumption or imputation.')
