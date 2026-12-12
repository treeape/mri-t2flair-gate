"""Binary diagnostic 2x2 summaries; no prevalence transport or invented cells."""
from math import sqrt
from statistics import NormalDist
from stat_contract import count,probability,explicit

def proportion(k,n,confidence):
    if n==0:return dict(numerator=k,denominator=0,estimate=None,wilson_interval=None)
    z=NormalDist().inv_cdf((1+confidence)/2);p=k/n;d=1+z*z/n
    c=(p+z*z/(2*n))/d;h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return dict(numerator=k,denominator=n,estimate=p,wilson_interval=[max(0,c-h),min(1,c+h)])

def diagnostic(p):
    explicit(p,'positive_definition','analysis_unit','sampling_design')
    confidence=probability(p.get('confidence',.95))
    if not 0<confidence<1:raise ValueError('Confidence must be strictly inside (0,1)')
    tp,fp,tn,fn=[count(p[k],k) for k in ('tp','fp','tn','fn')]
    counts={'sensitivity':(tp,tp+fn),'specificity':(tn,tn+fp),'ppv_sample':(tp,tp+fp),'npv_sample':(tn,tn+fn),'accuracy':(tp+tn,tp+fp+tn+fn)}
    independent=p.get('independent_units') is True
    results={k:proportion(a,b,confidence) for k,(a,b) in counts.items()}
    if not independent:
        for r in results.values():r['wilson_interval']=None
    return dict(metrics=results,confidence=confidence,interval_assumption='independent binomial units explicitly declared' if independent else 'intervals not computed: independence absent or false',
        predictive_value_scope='Observed sample only; case-control enrichment or prevalence shift prevents direct population interpretation',clinical_utility_inferred=False)
