"""Follow-up and study-unit evidence; definitions are explicit, clinical inference is not automatic."""
import math,statistics
from fractions import Fraction
from stat_contract import finite,probability,count,explicit
from survival_oracle import survival

def followup(p,competing=False):
    explicit(p,'analysis_unit','time_unit');rs=p['records'];ids=[r['id'] for r in rs]
    if not rs or any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):raise ValueError('Distinct follow-up unit IDs required')
    for r in rs:
        if finite(r['time'])<0:raise ValueError('Nonnegative follow-up required')
        if competing:count(r['cause'])
        elif type(r['event']) is not bool:raise ValueError('Boolean event required')
    return rs
def right_censoring_only(p,rs):
    if p.get('left_truncation') or p.get('recurrent_events') or any(finite(r.get('entry',0))!=0 for r in rs):raise ValueError('This estimator requires entry at zero and first-event records; delayed entry/recurrent events need another method')
def competing_incidence(p):
    rs=followup(p,True);causes=p['causes']
    right_censoring_only(p,rs)
    if not causes or any(type(c)!=int or c<=0 for c in causes) or len(set(causes))!=len(causes) or not {r['cause'] for r in rs}<=(set(causes)|{0}):raise ValueError('Declare all positive event causes; zero is censoring')
    s=1.;cif={str(c):0. for c in causes};curve=[]
    for t in sorted({r['time'] for r in rs}):
        risk=sum(r['time']>=t for r in rs);d=sum(r['time']==t and r['cause']!=0 for r in rs)
        for c in causes:cif[str(c)]+=s*sum(r['time']==t and r['cause']==c for r in rs)/risk
        s*=1-d/risk;curve.append(dict(time=t,event_free=s,cumulative_incidence=cif.copy()))
    return dict(curve=curve,scope='Aalen-Johansen for mutually exclusive first-event causes; right censoring only. Competing events are not independent censoring. No uncertainty or causal effect.')
def delayed_entry_km(p):
    rs=followup(p)
    if p.get('entry_convention')!='entry_lt_event_le_exit':raise ValueError('Explicit entry < event <= exit convention required')
    for r in rs:
        if not 0<=finite(r['entry'])<r['time']:raise ValueError('0 <= entry < exit required')
    s=1.;curve=[]
    for t in sorted({r['time'] for r in rs if r['event']}):
        risk=sum(r['entry']<t<=r['time'] for r in rs);d=sum(r['time']==t and r['event'] for r in rs);s*=1-d/risk;curve.append(dict(time=t,at_risk=risk,events=d,survival=s))
    return dict(curve=curve,scope='Left-truncated product-limit arithmetic; independent truncation/censoring required. No inference outside observable entry support.')
def risk_table(p):
    rs=followup(p);times=[finite(t) for t in p['times']]
    right_censoring_only(p,rs)
    if any(t<0 for t in times) or len(set(times))!=len(times):raise ValueError('Distinct nonnegative landmark times required')
    result=[]
    for t in times:
        result.append(dict(time=t,before_events_and_censoring=sum(r['time']>=t for r in rs),after_events_and_censoring=sum(r['time']>t for r in rs),events_at_time=sum(r['time']==t and r['event'] for r in rs),censored_at_time=sum(r['time']==t and not r['event'] for r in rs)))
    return dict(rows=result,scope='No delayed entry; before/after risk-table conventions both explicit. Not survivor counts inferred from rounded percentages.')
def reverse_km(p):
    rs=followup(p);right_censoring_only(p,rs)
    if p.get('competing_risks'):raise ValueError('Reverse KM here requires one explicitly defined event type')
    r=survival(dict(event_definition='end of potential follow-up',time_unit=p['time_unit'],analysis_unit=p['analysis_unit'],records=[dict(unit_id=x['id'],time=x['time'],event=not x['event']) for x in rs]))
    return dict(median_potential_followup=r['median'],median_state=r['median_state'],curve=r['curve'],scope='Reverse Kaplan-Meier swaps event/censor roles, reversed events precede reversed censoring at ties. Not median observed follow-up or survival.')
def conditional_survival(p):
    result=survival(p);a=finite(p['landmark']);b=finite(p['target']);last=max(r['time'] for r in p['records'])
    if not 0<=a<=b<=last:raise ValueError('0 <= landmark <= target within observed follow-up required')
    def at(t):return next((r['survival'] for r in reversed(result['curve']) if r['time']<=t),1.)
    sa,sb=at(a),at(b)
    return dict(survival_at_landmark=sa,survival_at_target=sb,conditional_probability=sb/sa if sa else None,scope='S(target)/S(landmark), conditional on surviving beyond landmark. Undefined when landmark survival is zero; not causal landmark analysis.')
def one_way_icc(p):
    m=p['measurements'];n=len(m);k=len(m[0]) if n else 0
    if n<2 or k<2 or any(len(r)!=k for r in m):raise ValueError('Balanced >=2 subjects by >=2 replicate measurements required')
    if p.get('model')!='one_way_random_absolute_single':raise ValueError('Explicit ICC(1,1) model required')
    m=[[finite(x) for x in r] for r in m];means=list(map(statistics.mean,m));grand=statistics.mean(means)
    between=k*sum((v-grand)**2 for v in means)/(n-1);within=sum(sum((v-mu)**2 for v in r) for r,mu in zip(m,means))/(n*(k-1));den=between+(k-1)*within
    return dict(icc_1_1=(between-within)/den if den else None,between_ms=between,within_ms=within,scope='Balanced one-way random absolute single-measure ICC; negative estimates retained. Not ICC(2), ICC(3), averaged-measure ICC or clinical acceptability.')
def hedges_g(p):
    a,b=p['a'],p['b'];na,nb=count(a['n']),count(b['n']);sa,sb=finite(a['sd']),finite(b['sd']);ma,mb=finite(a['mean']),finite(b['mean'])
    if min(na,nb)<2 or min(sa,sb)<0 or p.get('independent_groups') is not True:raise ValueError('Independent groups, n>=2 and nonnegative sample SD required')
    df=na+nb-2;pooled=math.sqrt(((na-1)*sa*sa+(nb-1)*sb*sb)/df);j=1-3/(4*df-1)
    return dict(cohens_d=(ma-mb)/pooled if pooled else None,hedges_g=j*(ma-mb)/pooled if pooled else None,pooled_sd=pooled,correction=j,scope='Approximate small-sample correction J=1-3/(4df-1), A minus B. Not paired d_z or raw-unit clinical importance.')
def combine_summary(p):
    groups=p['groups'];ids=[g['id'] for g in groups]
    if not groups or len(set(ids))!=len(ids) or p.get('disjoint_groups') is not True:raise ValueError('Distinct disjoint groups required')
    ns=[count(g['n']) for g in groups];means=[finite(g['mean']) for g in groups];sds=[finite(g['sd']) for g in groups]
    if any(n<2 for n in ns) or any(s<0 for s in sds):raise ValueError('n>=2 and sample SD required')
    n=sum(ns);mean=sum(a*b for a,b in zip(ns,means))/n
    ss=sum((a-1)*s*s+a*(mu-mean)**2 for a,s,mu in zip(ns,sds,means))
    return dict(n=n,mean=mean,sample_sd=math.sqrt(ss/(n-1)),scope='Disjoint sample summary including between-group dispersion; not average of SDs or inverse-variance pooling')
def cluster_design_effect(p):
    size=count(p['equal_cluster_size']);clusters=count(p['clusters']);rho=probability(p['icc'])
    if size<1 or clusters<2 or p.get('design')!='equal_size_exchangeable_clusters':raise ValueError('Equal cluster-size exchangeable design required')
    de=1+(size-1)*rho
    return dict(design_effect=de,nominal_n=size*clusters,variance_equivalent_n=size*clusters/de,scope='Planning approximation for nonnegative ICC and equal clusters; not observed independent degrees of freedom or exact cluster-trial power')
def attrition_inflation(p):
    n=count(p['required_complete']);loss=probability(p['expected_loss_fraction'])
    if n<1 or loss==1:raise ValueError('Positive target and loss fraction below one required')
    # Decimal-string rational avoids ceil of 100.00000000000001.
    denominator=1-Fraction(str(loss));required=Fraction(n,1)/denominator;recruit=(required.numerator+required.denominator-1)//required.denominator
    return dict(required_recruitment=recruit,complete_target=n,scope='Ceiling of complete target/(1-loss); expected loss assumption, not achieved enrollment or guaranteed power')

EXTENSIONS={f.__name__:f for f in [competing_incidence,delayed_entry_km,risk_table,reverse_km,conditional_survival,one_way_icc,hedges_g,combine_summary,cluster_design_effect,attrition_inflation]}
