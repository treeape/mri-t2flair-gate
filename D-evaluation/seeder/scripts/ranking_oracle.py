"""Recompute explicitly defined binary ranking metrics from supplied teaching data.

Standard library only. No automatic extraction from prose and no clinical score.
AP is the non-interpolated recall-increment weighted definition, not PR trapezoids.
"""
import argparse,hashlib,json,math
from pathlib import Path

def number(x):return type(x) in (int,float) and math.isfinite(x)

def ranking_metrics(labels,scores,weights=None,positive_label=1,higher_scores_positive=True):
    if not labels or len(labels)!=len(scores):raise ValueError('Nonempty aligned labels and scores required')
    if type(positive_label) is not int or positive_label not in (0,1) or type(higher_scores_positive) is not bool:raise ValueError('Explicit binary class and score direction required')
    if any(type(y) is not int or y not in (0,1) for y in labels):raise ValueError('Binary integer labels only')
    if any(not number(s) for s in scores):raise ValueError('Scores must be finite; no guessed missing values')
    weights=[1.0]*len(labels) if weights is None else weights
    if len(weights)!=len(labels) or any(not number(w) or w<0 for w in weights):raise ValueError('Aligned finite nonnegative weights required')
    if not any(weights):raise ValueError('At least one positive weight required')
    rows=sorted([(s if higher_scores_positive else -s,y==positive_label,w) for y,s,w in zip(labels,scores,weights) if w>0],reverse=True)
    positive=sum(w for s,y,w in rows if y);negative=sum(w for s,y,w in rows if not y)
    groups=[]
    for score,y,w in rows:
        if not groups or groups[-1][0]!=score:groups.append([score,0.0,0.0])
        groups[-1][1 if y else 2]+=w
    tp=fp=ap=trap=concordant=0.0;previous_recall=0.0;previous_precision=1.0;points=[]
    for score,p,n in groups:
        concordant+=n*tp+.5*n*p;tp+=p;fp+=n
        precision=tp/(tp+fp);recall=tp/positive if positive else None
        if positive:
            delta=recall-previous_recall;ap+=delta*precision;trap+=delta*(precision+previous_precision)/2
            previous_recall=recall;previous_precision=precision
        points.append(dict(threshold=score if higher_scores_positive else -score,precision=precision,recall=recall,tp_weight=tp,fp_weight=fp))
    unknown=[]
    if not positive:unknown.append('No positive reference weight: AP/PR recall not identified; no silent zero convention.')
    if not positive or not negative:unknown.append('ROC AUC requires both reference classes with positive weight.')
    return dict(average_precision=ap if positive else None,pr_auc_trapezoidal=trap if positive else None,
        roc_auc=concordant/(positive*negative) if positive and negative else None,
        positive_weight=positive,negative_weight=negative,threshold_points=points,unknown=unknown,
        definition='Grouped tied thresholds; AP=sum(delta_recall*precision); trapezoidal PR area is reported separately.',
        scientific_score=None)

def audit_packet(packet):
    for key in ('analysis_unit','positive_label','higher_scores_positive','labels','scores'):
        if key not in packet:raise ValueError('Missing explicit evidence field '+key)
    if not isinstance(packet['analysis_unit'],str) or not packet['analysis_unit'].strip():raise ValueError('Analysis unit must be explicit')
    result=ranking_metrics(packet['labels'],packet['scores'],packet.get('weights'),packet['positive_label'],packet['higher_scores_positive'])
    claims=[]
    for item in packet.get('claims',[]):
        metric=item['metric']
        if metric not in ('average_precision','pr_auc_trapezoidal','roc_auc'):raise ValueError('Unsupported claim metric')
        value=item['value'];tol=item['absolute_tolerance']
        if not number(value) or not number(tol) or tol<0:raise ValueError('Finite claim and nonnegative explicit tolerance required')
        actual=result[metric]
        claims.append(dict(metric=metric,claimed=value,recomputed=actual,tolerance=tol,status='unknown' if actual is None else ('consistent' if abs(value-actual)<=tol else 'inconsistent')))
    result.update(analysis_unit=packet['analysis_unit'],claims=claims,
        limits='Supplied data only. No inference of independence, population transportability, clinical benefit, uncertainty intervals or study truth.')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet');p.add_argument('output');a=p.parse_args()
    source=Path(a.packet);result=audit_packet(json.loads(source.read_text(encoding='utf-8-sig')))
    result['input_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    with Path(a.output).open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('Computed declared ranking metrics; no scientific or human score.')
