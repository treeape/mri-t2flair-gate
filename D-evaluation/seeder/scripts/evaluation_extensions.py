"""Detection, resampling, protocol and transport checks with explicit evidence scopes."""
import itertools,math,statistics
from datetime import datetime
from statistics import NormalDist
from stat_contract import finite,count,probability,explicit

def volume_overlap_bounds(p):
    a=count(p['reference_voxels']);b=count(p['predicted_voxels']);n=count(p['roi_voxels'])
    if max(a,b)>n:raise ValueError('Mask volume exceeds shared ROI')
    lo=max(0,a+b-n);hi=min(a,b)
    return dict(intersection_bounds=[lo,hi],dice_bounds=[2*lo/(a+b),2*hi/(a+b)] if a+b else None,relative_volume_difference=(b-a)/a if a else None,scope='Same ROI and voxel grid. Volume agreement does not identify spatial overlap; both-empty Dice requires its own convention.')
def match_packet(p):
    targets=p['targets'];pred=p['predictions'];edges=p['eligible_pairs']
    for ids in (targets,pred):
        if any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):raise ValueError('Distinct nonempty detection/reference IDs required')
    if len(targets)+len(pred)>400:raise ValueError('Teaching matching size budget exceeded')
    if any(len(e)!=2 or e[0] not in pred or e[1] not in targets for e in edges):raise ValueError('Edge must link declared prediction to reference')
    adj={i:[] for i in pred}
    for a,b in edges:
        if b not in adj[a]:adj[a].append(b)
    assigned={}
    def augment(i,visited):
        for j in adj[i]:
            if j in visited:continue
            visited.add(j)
            if j not in assigned or augment(assigned[j],visited):assigned[j]=i;return True
        return False
    for i in pred:augment(i,set())
    return dict(tp=len(assigned),fp=len(pred)-len(assigned),fn=len(targets)-len(assigned),pairs=sorted([[v,k] for k,v in assigned.items()]),scope='Maximum-cardinality one-to-one matching on declared eligibility edges. Does not infer localization tolerance or maximize overlap/tie quality.')
def froc(p):
    images=p['images'];ids=[r['id'] for r in images]
    if not images or any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):raise ValueError('Complete distinct image denominator, including lesion-free images, required')
    thresholds=[finite(t) for t in p['thresholds']]
    if not thresholds or len(set(thresholds))!=len(thresholds):raise ValueError('Distinct score thresholds required')
    # Validate all records, even detections that fall below every requested threshold.
    for im in images:
        ds=im['detections'];match_packet(dict(targets=im['targets'],predictions=[d['id'] for d in ds],eligible_pairs=im['eligible_pairs']))
        for d in ds:finite(d['score'])
    out=[];lesions=sum(len(im['targets']) for im in images)
    for t in thresholds:
        tp=fp=0
        for im in images:
            retained=[d['id'] for d in im['detections'] if d['score']>=t];r=match_packet(dict(targets=im['targets'],predictions=retained,eligible_pairs=[e for e in im['eligible_pairs'] if e[0] in retained]));tp+=r['tp'];fp+=r['fp']
        out.append(dict(threshold=t,lesion_sensitivity=tp/lesions if lesions else None,false_positives_per_image=fp/len(images),tp=tp,fp=fp))
    return dict(points=out,images=len(images),lesions=lesions,scope='Lesion-level sensitivity and all-image FP denominator; no TN count, specificity or patient-level accuracy inferred')
def differences(p):
    ds=[finite(x) for x in p['differences']]
    if not ds or p.get('independent_pairs') is not True:raise ValueError('Nonempty independent paired differences required')
    return ds
def paired_sign_test(p):
    ds=differences(p);nonzero=[x for x in ds if x!=0];n=len(nonzero);k=sum(x>0 for x in nonzero)
    if n>1000:raise ValueError('Exact integer computation budget exceeded')
    return dict(nonzero_n=n,ties_excluded=len(ds)-n,positive=k,exact_two_sided_p=min(1,2*sum(math.comb(n,i) for i in range(min(k,n-k)+1))/2**n) if n else None,scope='Conditional sign test excludes exact zero ties; tests equal positive/negative probability, not mean difference or magnitude')
def paired_signflip(p):
    ds=differences(p)
    if len(ds)>18 or p.get('null_sign_exchangeable') is not True:raise ValueError('Explicit sign-exchangeable null and <=18 pairs required')
    observed=abs(sum(ds));extreme=0;tol=1e-12*max(1,observed)
    for signs in itertools.product((-1,1),repeat=len(ds)):
        extreme+=abs(sum(x*s for x,s in zip(ds,signs)))>=observed-tol
    return dict(mean_difference=statistics.mean(ds),exact_two_sided_p=extreme/(2**len(ds)),enumerated=2**len(ds),scope='Complete sign-flip enumeration, absolute mean statistic, equality included. Requires randomization/sign-symmetry justification; not an unpaired shuffle.')
def monte_carlo_p(p):
    b=count(p['at_least_as_extreme']);n=count(p['random_draws'])
    if n<1 or b>n or p.get('randomized_null_sampling') is not True:raise ValueError('Valid random null draw counts required; not complete enumeration')
    return dict(p_value=(b+1)/(n+1),minimum_reportable_p=1/(n+1),scope='Plus-one Monte Carlo estimate includes observed arrangement; supplied extremeness/tail definition and exchangeable null must be justified. Never report p=0 from finite random draws.')
def simultaneous_normal_ci(p):
    items=p['estimates'];family=p['family_ids'];ids=[x['id'] for x in items];c=probability(p['family_confidence'])
    if not 0<c<1 or not family or len(set(family))!=len(family) or len(set(ids))!=len(ids) or set(family)!=set(ids):raise ValueError('Complete distinct family and interior coverage required')
    if p.get('marginal_normal_intervals_valid') is not True:raise ValueError('Valid marginal normal intervals must be declared')
    z=NormalDist().inv_cdf(1-(1-c)/(2*len(items)));out=[]
    for x in items:
        v=finite(x['estimate']);se=finite(x['standard_error'])
        if se<0:raise ValueError('Nonnegative standard error required')
        out.append(dict(id=x['id'],interval=[v-z*se,v+z*se]))
    return dict(intervals=out,z=z,family_confidence=c,scope='Bonferroni union-bound simultaneous intervals, no independence requirement; does not verify marginal validity or post-selection coverage')
def ratio_equivalence(p):
    lo,hi,ml,mh=[finite(p[k]) for k in ('lower','upper','margin_lower','margin_upper')];c=probability(p['confidence']);alpha=probability(p['one_sided_alpha'])
    if not 0<lo<=hi or not 0<ml<1<mh or not 0<alpha<.5 or not 0<c<1:raise ValueError('Positive ordered ratio CI, margins straddling one and valid levels required')
    if p.get('scale')!='ratio' or p.get('direction') not in ('a_over_b',):raise ValueError('Explicit A/B ratio scale required')
    eligible=p.get('margin_prespecified') is True and p.get('interval_type')=='two_sided_equal_tailed' and c+1e-12>=1-2*alpha
    return dict(geometric_equivalence=lo>ml and hi<mh,conclusion_eligible=eligible,supported_equivalence=(lo>ml and hi<mh) if eligible else None,scope='Strict supplied ratio-scale TOST interval geometry. Does not establish margin justification, trial validity or superiority.')
def endpoint_chronology(p):
    planned=p['registered'];reported=p['reported'];ids=[r['id'] for r in planned];out=[]
    if not planned or not reported:raise ValueError('Nonempty registered/reported endpoint evidence required')
    for r in planned+reported:explicit(r,'id','measure','timepoint','population','role')
    if len(set(ids))!=len(ids) or len({r['id'] for r in reported})!=len(reported):raise ValueError('Distinct endpoint IDs required')
    def date(x):
        d=datetime.fromisoformat(x)
        if d.tzinfo is None:raise ValueError('Timezone-aware evidence timestamps required')
        return d
    cutoff=date(p['first_outcome_access']);original={r['id']:r for r in planned}
    for r in reported:
        old=original.get(r['id']);changed=old is None or any(old.get(k)!=r.get(k) for k in ('measure','timepoint','population','role'))
        documented=date(r['documented_at']);pre=old is not None and date(old['registered_at'])<cutoff and not changed
        if changed:pre=documented<cutoff and r.get('amendment_record') is True
        out.append(dict(id=r['id'],changed_from_original=changed,prespecification_supported=pre,change_before_outcome_access=documented<cutoff if changed else None))
    missing=[r['id'] for r in planned if r['id'] not in {x['id'] for x in reported}]
    return dict(endpoints=out,unreported_registered_endpoints=missing,scope='Compares supplied endpoint definitions and timestamp evidence only. Missing protocol evidence is not proof of fraud; no ethical or causal certification.')
def validation_provenance(p):
    train=p['development'];test=p['evaluation'];required=('patient_ids','site_ids')
    for arm in (train,test):
        for k in required:
            if not isinstance(arm[k],list) or any(not isinstance(x,str) or not x for x in arm[k]):raise ValueError('Explicit ID lists required')
    patients=sorted(set(train['patient_ids'])&set(test['patient_ids']));sites=sorted(set(train['site_ids'])&set(test['site_ids']))
    complete=p.get('identity_linkage_complete') is True
    if not complete:return dict(independence='observed_overlap_with_incomplete_linkage' if patients else 'unknown_identity_linkage',geographic_external_supported=False if patients else None,temporal_external_supported=False if patients else None,observed_patient_overlap=patients)
    cutoff=datetime.fromisoformat(train['last_data_time']);first=datetime.fromisoformat(test['first_data_time'])
    if cutoff.tzinfo is None or first.tzinfo is None:raise ValueError('Timezone-aware dataset dates required')
    locked=p.get('model_locked_before_evaluation') is True and p.get('evaluation_used_for_tuning') is False
    nonempty=all(train[k] and test[k] for k in required)
    return dict(independence='overlap' if patients else ('disjoint_declared_complete_ids' if nonempty else 'unknown_empty_ids'),observed_patient_overlap=patients,shared_sites=sites,geographic_external_supported=bool(nonempty and not patients and not sites and locked),temporal_external_supported=bool(nonempty and not patients and first>cutoff and locked),scope='Declared complete identity linkage and model lock only; geographic and temporal validation differ. New filenames alone do not prove independence or transportability.')
def target_net_benefit(p):
    se=probability(p['sensitivity']);sp=probability(p['specificity']);prev=probability(p['target_prevalence']);t=probability(p['threshold'])
    if not 0<t<1:raise ValueError('Interior clinical probability threshold required')
    if p.get('conditional_rates_transportable') is not True:return dict(net_benefit=None,status='transport_not_established')
    weight=t/(1-t);nb=se*prev-(1-sp)*(1-prev)*weight
    return dict(net_benefit=nb,treat_all=prev-(1-prev)*weight,treat_none=0,scope='Target-prevalence arithmetic under transported conditional rates at this threshold. Clinical threshold and population applicability are assumptions, not validated benefit.')

EXTENSIONS={f.__name__:f for f in [volume_overlap_bounds,match_packet,froc,paired_sign_test,paired_signflip,monte_carlo_p,simultaneous_normal_ci,ratio_equivalence,endpoint_chronology,validation_provenance,target_net_benefit]}
