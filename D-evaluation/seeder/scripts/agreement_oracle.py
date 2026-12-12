"""Single pair per independent unit: signed bias and descriptive normal-theory limits."""
import math,statistics
from stat_contract import finite,explicit

def agreement(p):
    explicit(p,'measurement_unit','difference_direction')
    if p['difference_direction'] not in ('a_minus_b','b_minus_a'):raise ValueError('Explicit signed difference direction required')
    rows=p['pairs'];ids=[r['unit_id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Repeated units require a repeated-measures method; do not treat as independent pairs')
    sign=1 if p['difference_direction']=='a_minus_b' else -1
    values=[sign*(finite(r['a'])-finite(r['b'])) for r in rows]
    if not values:raise ValueError('Nonempty pairs required')
    bias=statistics.mean(values);sd=statistics.stdev(values) if len(values)>1 else None
    allowed=p.get('independent_units') is True and p.get('approximately_normal_differences') is True
    loa=[bias-1.96*sd,bias+1.96*sd] if allowed and sd is not None else None
    return dict(n=len(values),signed_bias=bias,sample_sd=sd,limits_of_agreement=loa,
        bias_standard_error=sd/math.sqrt(len(values)) if p.get('independent_units') is True and sd is not None else None,
        acceptable_agreement=None,clinical_tolerance=p.get('prespecified_clinical_tolerance'),
        scope='Limits describe individual differences, not confidence interval of mean bias. No acceptable agreement conclusion without prespecified relevant tolerance and adequate uncertainty assessment.')
