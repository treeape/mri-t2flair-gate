"""Right-censored single-event Kaplan-Meier, no left truncation/competing risks inference."""
from stat_contract import finite,explicit

def survival(p):
    explicit(p,'event_definition','time_unit','analysis_unit')
    if p.get('left_truncation') or p.get('competing_risks'):raise ValueError('This oracle supports neither delayed entry nor competing-event cumulative incidence')
    rows=p['records'];seen=set()
    for r in rows:
        if not r['unit_id'] or r['unit_id'] in seen:raise ValueError('Unique independent-unit records required')
        seen.add(r['unit_id'])
        if finite(r['time'])<0 or type(r['event']) is not bool:raise ValueError('Nonnegative time and explicit event Boolean required')
    if not rows:raise ValueError('Nonempty follow-up required')
    curve=[];s=1;greenwood=0
    for t in sorted(set(r['time'] for r in rows)):
        n=sum(r['time']>=t for r in rows);d=sum(r['time']==t and r['event'] for r in rows);c=sum(r['time']==t and not r['event'] for r in rows)
        if d:
            s*=1-d/n
            greenwood+=d/(n*(n-d)) if n>d else 0
        curve.append(dict(time=t,at_risk_before=n,events=d,censored=c,survival=s,greenwood_variance=s*s*greenwood if s>0 else 0))
    median=next((x['time'] for x in curve if x['survival']<=.5),None)
    return dict(n=len(rows),curve=curve,median=median,median_state='reached' if median is not None else 'not_reached',
        convention='Tied events use risk set immediately before time; same-time censoring follows events',
        assumptions='Independent units and non-informative censoring required for population interpretation; not verified from these records',event_free_not_cumulative_incidence=True)
