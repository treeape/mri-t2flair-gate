"""Supplied-CI geometry for superiority/noninferiority/equivalence, no invented trial result."""
from stat_contract import finite,probability,explicit
def compare_interval(p):
    if p.get('effect_scale')!='additive_difference':raise ValueError('This oracle requires an explicit additive difference scale with null zero; ratio-scale margins are not supported')
    explicit(p,'effect_definition','better_direction');lo=finite(p['lower']);hi=finite(p['upper']);margin=finite(p['margin'])
    if lo>hi or margin<=0 or p['better_direction'] not in ('higher','lower'):raise ValueError('Ordered interval, positive prespecified margin and direction required')
    conf=probability(p['confidence']);alpha=probability(p['one_sided_alpha'])
    if not 0<alpha<.5 or not 0<conf<1:raise ValueError('Valid confidence and alpha required')
    sufficient=(p.get('interval_type')=='two_sided_equal_tailed' and conf+1e-12>=1-2*alpha and p.get('margin_prespecified') is True)
    ni=lo>-margin if p['better_direction']=='higher' else hi<margin;sup=lo>0 if p['better_direction']=='higher' else hi<0;eq=lo>-margin and hi<margin
    return dict(geometric_bounds=dict(noninferiority=ni,superiority=sup,equivalence=eq),conclusion_eligible=sufficient,
        supported_bound_conclusions=dict(noninferiority=ni,equivalence=eq) if sufficient else None,
        scope='Strict boundaries; A-minus-B/effect scale must be explicit. CI validity and trial assumptions are not verified. Nonsignificance is not equivalence, and a post-hoc margin cannot establish prespecified noninferiority.')
