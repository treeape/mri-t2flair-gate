"""Declared estimands/assumptions only; descriptive evidence is not a clinical decision."""
import math,statistics
from statistics import NormalDist
from stat_contract import finite,probability,count,explicit
from survival_oracle import survival

def confidence(p):
    c=probability(p.get('confidence',.95))
    if not 0<c<1:raise ValueError('Interior confidence required')
    return c,NormalDist().inv_cdf((1+c)/2)
def rows(p):
    data=p['pairs'];ids=[r['id'] for r in data]
    if not data or any(not isinstance(x,str) or not x.strip() for x in ids) or len(set(ids))!=len(ids):raise ValueError('Unique nonempty paired units required')
    return [finite(r['a'])-finite(r['b']) for r in data]
def paired_continuous(p):
    d=rows(p);n=len(d);sd=statistics.stdev(d) if n>1 else None
    return dict(n=n,mean_difference=statistics.mean(d),sd_difference=sd,se_difference=sd/math.sqrt(n) if sd is not None and p.get('independent_pairs') is True else None,direction='a_minus_b',scope='Paired within-unit differences; never substitute unpaired arm SDs; inference requires independent pairs')
def log_ratio_interval(p):
    if p.get('scale')!='natural_log_ratio':raise ValueError('Natural-log ratio scale required')
    c,z=confidence(p);v=finite(p['estimate']);se=finite(p['standard_error'])
    if se<0:raise ValueError('Nonnegative SE required')
    if p.get('log_normal_approximation_justified') is not True:return dict(ratio=None,interval=None,status='assumption_not_declared')
    try:values=[math.exp(x) for x in (v,v-z*se,v+z*se)]
    except OverflowError:raise ValueError('Exponentiation overflow; no finite ratio evidence')
    if any(x==0 or not math.isfinite(x) for x in values):raise ValueError('Nonrepresentable ratio')
    return dict(ratio=values[0],interval=values[1:],confidence=c,scope='Exponentiated normal interval on natural-log scale; not a symmetric ratio-scale interval')
def mean_normal_interval(p):
    c,z=confidence(p);mean=finite(p['mean']);se=finite(p['standard_error'])
    if se<0:raise ValueError('Nonnegative SE required')
    if p.get('normal_approximation_justified') is not True:return dict(interval=None,status='assumption_not_declared')
    return dict(interval=[mean-z*se,mean+z*se],confidence=c,scope='Supplied SE and justified normal approximation; does not turn SD into SE or replace finite-sample t inference')
def fisher_correlation(p):
    r=finite(p['pearson_r']);n=count(p['independent_pairs']);c,z=confidence(p)
    if not -1<=r<=1:raise ValueError('Pearson r outside [-1,1]')
    if n<=3 or abs(r)==1 or p.get('bivariate_normal_assumption') is not True:return dict(interval=None,status='unsupported_boundary_or_assumption')
    center=math.atanh(r);se=1/math.sqrt(n-3)
    return dict(interval=[math.tanh(center-z*se),math.tanh(center+z*se)],confidence=c,scope='Fisher z approximation for independent bivariate-normal pairs; no repeated-measure or causal interpretation')
def study_data(p):
    data=p['studies'];ids=[r['id'] for r in data]
    if len(data)<2 or any(not isinstance(x,str) or not x for x in ids) or len(set(ids))!=len(ids):raise ValueError('At least two distinct studies required')
    if p.get('independent_studies') is not True or not p.get('common_effect_scale'):raise ValueError('Independent studies and common effect scale must be declared')
    y=[finite(r['effect']) for r in data];v=[finite(r['variance']) for r in data]
    if any(x<=0 for x in v):raise ValueError('Positive sampling variances required')
    return y,v
def fixed_meta(p):
    y,v=study_data(p);w=[1/x for x in v];total=sum(w);mean=sum(a*b for a,b in zip(y,w))/total;q=sum(b*(a-mean)**2 for a,b in zip(y,w));df=len(y)-1
    return dict(effect=mean,standard_error=math.sqrt(1/total),q=q,df=df,i_squared=max(0,(q-df)/q) if q else 0,scope='Inverse-variance common-effect summary; Q/I2 do not prove homogeneity and scales/independence are declared, not verified')
def random_meta_dl(p):
    y,v=study_data(p);fixed=fixed_meta(p);w=[1/x for x in v];c=sum(w)-sum(x*x for x in w)/sum(w);tau=max(0,(fixed['q']-fixed['df'])/c);wr=[1/(x+tau) for x in v]
    return dict(effect=sum(x*y for x,y in zip(wr,y))/sum(wr),standard_error=math.sqrt(1/sum(wr)),tau_squared=tau,scope='DerSimonian-Laird nonnegative tau2; conventional normal SE, not Hartung-Knapp, prediction interval or individual prognosis')
def person_time_rate(p):
    events=count(p['events']);time=finite(p['person_time']);scale=finite(p['report_per']);explicit(p,'time_unit','event_definition')
    if time<=0 or scale<=0:raise ValueError('Positive person-time and reporting scale required')
    return dict(rate=events/time*scale,report_per=scale,time_unit=p['time_unit'],risk=None,scope='Event/person-time rate can exceed one; not cumulative incidence or probability. No Poisson uncertainty without a model.')
def verification_bounds(p):
    tp,fp,tn,fn,up,un=[count(p[k]) for k in ('tp','fp','tn','fn','unverified_positive','unverified_negative')]
    vals=[]
    for x in (0,up):
        for y in (0,un):
            a,b,c,d=tp+x,fp+up-x,tn+un-y,fn+y
            vals.append((a/(a+d) if a+d else None,c/(b+c) if b+c else None))
    def bounds(i):
        v=[x[i] for x in vals if x[i] is not None]
        return [min(v),max(v)] if v else None
    return dict(sensitivity_bounds=bounds(0),specificity_bounds=bounds(1),scope='Worst-case binary truth assignments to unverified cases; undefined empty denominators excluded, not MAR estimates or confidence intervals')
def missing_risk_bounds(p):
    bounds=[]
    for k in ('a','b'):
        arm=p[k];n=count(arm['total']);obs=count(arm['observed']);events=count(arm['events'])
        if not 0<=events<=obs<=n or n==0:raise ValueError('events <= observed <= positive total required')
        bounds.append((events/n,(events+n-obs)/n))
    a,b=bounds
    return dict(risk_a_bounds=a,risk_b_bounds=b,risk_difference_bounds=[a[0]-b[1],a[1]-b[0]],scope='Worst-case all-randomized binary missing outcomes; no missing-at-random imputation, causal assumption or confidence interval')
def restricted_mean_survival(p):
    tau=finite(p['tau']);result=survival(p);last=max(r['time'] for r in p['records'])
    if tau<0 or tau>last:raise ValueError('Nonnegative horizon within observed follow-up required; no tail extrapolation')
    area=0;previous=0;s=1
    for row in result['curve']:
        t=min(row['time'],tau);area+=(t-previous)*s
        if row['time']>=tau:break
        previous=t;s=row['survival']
    return dict(rmst=area,tau=tau,time_unit=p['time_unit'],scope='Integral of right-censored Kaplan-Meier to fixed supported horizon; no standard error, competing risks or extrapolation')

EXTENSIONS={f.__name__:f for f in [log_ratio_interval,mean_normal_interval,fisher_correlation,fixed_meta,random_meta_dl,person_time_rate,verification_bounds,missing_risk_bounds,restricted_mean_survival]}
