"""Independent-group binary risks: absolute/relative scales and zero-cell abstention."""
from stat_contract import count,explicit

def effects(p):
    explicit(p,'event_definition','group_a','group_b','sampling_design')
    a=count(p['events_a']);na=count(p['n_a']);b=count(p['events_b']);nb=count(p['n_b'])
    if a>na or b>nb:raise ValueError('Events exceed group size')
    if not na or not nb:return dict(status='unknown_empty_group',risk_difference=None,risk_ratio=None,odds_ratio=None)
    ra=a/na;rb=b/nb;rr=ra/rb if rb else None;den=(na-a)*b
    return dict(status='descriptive_sample_effects',risk_a=ra,risk_b=rb,risk_difference=ra-rb,percentage_point_difference=100*(ra-rb),risk_ratio=rr,
        relative_change_percent=100*(rr-1) if rr is not None else None,odds_ratio=a*(nb-b)/den if den else None,
        zero_cell_policy='No continuity correction; undefined ratio retained as null',causal_effect_verified=False,
        scope='A versus B orientation fixed. Case-control event fractions are sample fractions, not population risks. Relative change is not percentage-point change; neither establishes causality or clinical benefit.')
