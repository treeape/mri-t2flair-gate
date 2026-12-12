"""Binary decision-curve arithmetic at explicit probability thresholds, not clinical advice."""
from stat_contract import probability,explicit

def decision_curve(p):
    explicit(p,'positive_definition','analysis_unit','sampling_design')
    y=p['labels'];s=[probability(x) for x in p['probabilities']]
    if not y or len(y)!=len(s) or any(type(x) is not int or x not in (0,1) for x in y):raise ValueError('Equal binary labels/probabilities required')
    thresholds=[probability(x) for x in p['thresholds']]
    if not thresholds or any(t in (0,1) for t in thresholds):raise ValueError('Thresholds strictly between 0 and 1 required')
    n=len(y);prevalence=sum(y)/n;out=[]
    for t in thresholds:
        tp=sum(v>=t and z==1 for v,z in zip(s,y));fp=sum(v>=t and z==0 for v,z in zip(s,y));w=t/(1-t)
        out.append(dict(threshold=t,tp=tp,fp=fp,model_net_benefit=tp/n-fp/n*w,treat_all=prevalence-(1-prevalence)*w,treat_none=0))
    return dict(n=n,sample_prevalence=prevalence,threshold_policy='predict positive at probability >= threshold',points=out,
        interpretation='Sample-scale arithmetic only; clinical threshold relevance, representativeness, calibration, censoring and uncertainty are not established. Case-control sampling needs appropriate prevalence correction.',population_net_benefit_verified=False)
