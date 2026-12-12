"""Decimal reporting consistency without pretending rounded values are exact observations."""
from decimal import Decimal,ROUND_HALF_UP,ROUND_FLOOR,ROUND_CEILING

def decimal(x):
    d=Decimal(str(x))
    if not d.is_finite():raise ValueError('Finite decimal required')
    return d
def rounded_matches(actual,reported,places):
    if type(places) is not int or not 0<=places<=12:raise ValueError('Explicit decimal places 0..12 required')
    step=Decimal(1).scaleb(-places);r=decimal(reported)
    if r.quantize(step)!=r:raise ValueError('Reported value has more precision than declared')
    return decimal(actual).quantize(step,rounding=ROUND_HALF_UP)==r
def possible_count(reported,places,denominator,scale=100):
    if type(denominator) is not int or denominator<=0:raise ValueError('Positive integer denominator required')
    if scale not in (1,100):raise ValueError('Explicit fraction or percentage scale required')
    rounded_matches(0,reported,places);r=decimal(reported);step=Decimal(1).scaleb(-places)
    if not 0<=r<=scale:raise ValueError('Reported proportion outside scale')
    lo=max(0,int(((r-step/2)*denominator/scale).to_integral_value(rounding=ROUND_CEILING)));hi=min(denominator,int(((r+step/2)*denominator/scale).to_integral_value(rounding=ROUND_FLOOR)))
    while lo<=hi and not rounded_matches(Decimal(lo)*scale/denominator,r,places):lo+=1
    while hi>=lo and not rounded_matches(Decimal(hi)*scale/denominator,r,places):hi-=1
    return dict(possible=lo<=hi,min_count=lo if lo<=hi else None,max_count=hi if lo<=hi else None,number_of_possible_counts=max(0,hi-lo+1),rounding='decimal half away from zero',exact_count_inferred=lo if lo==hi else None)
