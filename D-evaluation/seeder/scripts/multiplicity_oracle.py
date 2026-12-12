"""Declared-family Holm and BH arithmetic; selection and dependency remain explicit."""
from stat_contract import probability

def multiplicity(p):
    family=p['family_ids'];items=p['tests'];ids=[x['id'] for x in items]
    if not family or len(set(family))!=len(family) or len(set(ids))!=len(ids):raise ValueError('Unique nonempty family and test IDs required')
    if set(family)!=set(ids):raise ValueError('Family incomplete or contains undeclared tests')
    alpha=probability(p.get('alpha',.05));values=[probability(x['p']) for x in items];m=len(values)
    order=sorted(range(m),key=lambda i:values[i]);holm=[None]*m;bh=[None]*m;cur=0
    for rank,i in enumerate(order):cur=max(cur,(m-rank)*values[i]);holm[i]=min(1,cur)
    cur=1
    for rank in range(m-1,-1,-1):
        i=order[rank];cur=min(cur,values[i]*m/(rank+1));bh[i]=min(1,cur)
    return dict(tests=[dict(id=x['id'],raw_p=values[i],holm_adjusted=holm[i],bh_adjusted=bh[i],holm_reject=holm[i]<=alpha,bh_reject=bh[i]<=alpha) for i,x in enumerate(items)],
        alpha=alpha,family_selection=p.get('family_selection','unknown'),dependency_assumption=p.get('dependency_assumption','unknown'),
        error_control_claim='Holm FWER under valid component p-values; BH FDR requires appropriate dependence assumptions. Numeric results do not verify those assumptions.',effect_size_inferred=False)
