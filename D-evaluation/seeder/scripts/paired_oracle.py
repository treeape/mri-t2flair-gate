"""Complete-ID paired binary comparison, exact McNemar on discordant pairs only."""
import math
from stat_contract import explicit

def paired(p):
    explicit(p,'analysis_unit','outcome_definition')
    arms=[]
    for key in ('a','b'):
        records=p[key];arm={}
        for r in records:
            i=r['unit_id']
            if not isinstance(i,str) or not i or i in arm:raise ValueError('Unique nonempty unit IDs required')
            if type(r['success']) is not bool:raise ValueError('Explicit Boolean success required')
            arm[i]=r['success']
        arms.append(arm)
    a,b=arms;common=sorted(a.keys()&b.keys());onlya=sorted(a.keys()-b.keys());onlyb=sorted(b.keys()-a.keys())
    if (onlya or onlyb) and p.get('missing_pair_policy')!='complete_pairs':return dict(status='unresolved_unmatched_units',only_a=onlya,only_b=onlyb,paired_n=len(common),exact_two_sided_p=None)
    cells={str(x)+str(y):0 for x in (0,1) for y in (0,1)}
    for i in common:cells[str(int(a[i]))+str(int(b[i]))]+=1
    n=len(common);ab=cells['10'];ba=cells['01'];d=ab+ba
    if d>10000:raise ValueError('Exact integer summation limit exceeded')
    pv=min(1,2*sum(math.comb(d,k) for k in range(min(ab,ba)+1))/(2**d)) if d else 1.0
    if not n:pv=None
    return dict(status='complete_pair_summary',paired_n=n,excluded_a=onlya,excluded_b=onlyb,cells=cells,
        paired_success_difference=(ab-ba)/n if n else None,discordant_n=d,exact_two_sided_p=pv if p.get('independent_pairs') is True else None,
        inference_scope='Conditional equal discordance probability; no clustering adjustment, no clinical importance inference')
