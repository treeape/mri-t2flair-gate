"""Explicit diagnostic estimands from supplied arrays; no clinical transport assumed."""
import math,statistics
from stat_contract import finite,probability,count,explicit

def binary(p):
    y=p['labels'];s=[finite(x) for x in p['scores']]
    if not y or len(y)!=len(s) or any(type(x)!=int or x not in (0,1) for x in y):raise ValueError('Binary labels and equal finite scores required')
    return y,s
def div(a,b):return a/b if b else None
def matrix(p):
    m=p['matrix'];k=len(m)
    if k<2 or any(len(r)!=k for r in m):raise ValueError('Square confusion matrix with >=2 classes required')
    if p.get('orientation')!='rows_true_columns_predicted':raise ValueError('Explicit matrix orientation required')
    for r in m:
        for v in r:count(v)
    return m,k,sum(map(sum,m))

def likelihood_transport(p):
    se=probability(p['sensitivity']);sp=probability(p['specificity']);prev=probability(p['target_prevalence'])
    eligible=p.get('conditional_rates_transportable') is True
    return dict(lr_positive=div(se,1-sp),lr_negative=div(1-se,sp),
        target_ppv=div(se*prev,se*prev+(1-sp)*(1-prev)) if eligible else None,
        target_npv=div(sp*(1-prev),sp*(1-prev)+(1-se)*prev) if eligible else None,
        transport_assumption_declared=eligible,scope='Bayes arithmetic conditional on supplied prevalence and transportable sensitivity/specificity; not validated transport or patient advice')

def binary_association(p):
    tp,fp,tn,fn=[count(p[k]) for k in ('tp','fp','tn','fn')];n=tp+fp+tn+fn
    se=div(tp,tp+fn);sp=div(tn,tn+fp);den=(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
    observed=div(tp+tn,n);expected=div((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp),n*n)
    return dict(balanced_accuracy=(se+sp)/2 if se is not None and sp is not None else None,
        mcc=(tp*tn-fp*fn)/math.sqrt(den) if den else None,
        kappa=(observed-expected)/(1-expected) if expected is not None and expected<1 else None,
        scope='Undefined absent-class/constant margins remain null; these metrics are not clinical utility')

def threshold_confusion(p):
    y,s=binary(p);t=finite(p['threshold']);op=p['operator']
    if op not in ('>=','>','<=','<'):raise ValueError('Explicit threshold tie and direction policy required')
    pred=[{'>=':v>=t,'>':v>t,'<=':v<=t,'<':v<t}[op] for v in s]
    return {name:sum(a==actual and b==guess for a,b in zip(y,pred)) for name,actual,guess in [('tp',1,True),('fn',1,False),('fp',0,True),('tn',0,False)]}

def partial_roc(p):
    y,s=binary(p);limit=probability(p['max_fpr'])
    if limit<=0:raise ValueError('Positive max_fpr required')
    pos=sum(y);neg=len(y)-pos
    if not pos or not neg:return dict(raw_partial_auc=None,standardized_partial_auc=None)
    x=[0.];z=[0.];tp=fp=0
    for t in sorted(set(s),reverse=True):
        tp+=sum(a for a,b in zip(y,s) if b==t);fp+=sum(1-a for a,b in zip(y,s) if b==t);x.append(fp/neg);z.append(tp/pos)
    area=0.
    for a,b,c,d in zip(x,x[1:],z,z[1:]):
        if a>=limit:continue
        end=min(b,limit);height=c+(d-c)*(end-a)/(b-a) if b>a else d
        area+=(end-a)*(c+height)/2
    minimum=.5*limit**2
    return dict(raw_partial_auc=area,standardized_partial_auc=.5*(1+(area-minimum)/(limit-minimum)),max_fpr=limit,scope='McClish standardization; high score means positive; no threshold selection or uncertainty inferred')

def top_k(p):
    classes=p['classes'];scores=p['scores'];truth=p['truth'];k=count(p['k'])
    if len(set(classes))!=len(classes) or not 1<=k<=len(classes) or not truth or len(truth)!=len(scores):raise ValueError('Unique classes, valid k and aligned rows required')
    if p.get('tie_policy')!='higher_class_index':raise ValueError('Explicit top-k score-tie policy required')
    hits=[]
    for t,row in zip(truth,scores):
        if t not in classes or len(row)!=len(classes):raise ValueError('Unknown class or wrong score width')
        row=[finite(x) for x in row];rank=sorted(range(len(row)),key=lambda i:(row[i],i),reverse=True)
        hits.append(classes.index(t) in rank[:k])
    return dict(top_k_accuracy=sum(hits)/len(hits),hits=hits,scope='Single-label supplied class order; higher index breaks exact score ties')

def ordinal_kappa(p):
    m,k,n=matrix(p);mode=p['weighting']
    if mode not in ('linear','quadratic') or p.get('class_order_declared') is not True:raise ValueError('Ordinal class order and weighting required')
    power=1 if mode=='linear' else 2
    observed=sum(abs(i-j)**power*m[i][j] for i in range(k) for j in range(k))
    rows=list(map(sum,m));cols=[sum(r[j] for r in m) for j in range(k)]
    expected=sum(abs(i-j)**power*rows[i]*cols[j] for i in range(k) for j in range(k))/n if n else 0
    return dict(weighted_kappa=1-observed/expected if expected else None,weighting=mode,scope='Ordinal disagreement weights; not clinical severity or agreement limits')

def multiclass_probability(p):
    classes=p['classes'];truth=p['truth'];rows=p['probabilities']
    if len(classes)<2 or len(set(classes))!=len(classes) or not truth or len(rows)!=len(truth):raise ValueError('Complete unique classes and aligned rows required')
    bs=[];loss=[]
    for t,row in zip(truth,rows):
        if t not in classes or len(row)!=len(classes):raise ValueError('Unknown class or wrong width')
        row=[probability(x) for x in row]
        if not math.isclose(sum(row),1,abs_tol=1e-12,rel_tol=0):raise ValueError('Each probability row must sum to one; no implicit normalization')
        idx=classes.index(t);bs.append(sum((v-int(j==idx))**2 for j,v in enumerate(row)));loss.append(-math.log(row[idx]) if row[idx] else None)
    return dict(brier_sum_classes=statistics.mean(bs),log_loss=statistics.mean(loss) if None not in loss else None,log_loss_state='positive_infinity' if None in loss else 'finite',scope='Brier sums over classes (binary result is twice positive-class-only Brier); no clipping')

def multilabel_metrics(p):
    truth=p['truth'];pred=p['predicted'];classes=p['classes']
    if not truth or len(truth)!=len(pred) or not classes or len(set(classes))!=len(classes):raise ValueError('Aligned samples and unique complete class set required')
    tp=fp=fn=0;exact=0;hamming=0
    for a,b in zip(truth,pred):
        if len(set(a))!=len(a) or len(set(b))!=len(b) or not set(a+b)<=set(classes):raise ValueError('Unique known labels required')
        a,b=set(a),set(b);tp+=len(a&b);fp+=len(b-a);fn+=len(a-b);exact+=a==b;hamming+=len(a^b)
    return dict(subset_accuracy=exact/len(truth),hamming_loss=hamming/(len(truth)*len(classes)),micro_f1=div(2*tp,2*tp+fp+fn),scope='Multi-label sets, not one-hot classes; all-empty F1 undefined')

def weighted_effective_n(p):
    w=[finite(x) for x in p['weights']]
    if not w or any(x<0 for x in w) or sum(w)<=0:raise ValueError('Nonnegative finite weights with positive total required')
    # Scale first to avoid overflow and preserve Kish scale invariance.
    w=[x/max(w) for x in w]
    return dict(kish_effective_n=sum(w)**2/sum(x*x for x in w),observations=len(w),scope='Weight concentration diagnostic only; not cluster-adjusted degrees of freedom or proof of independence')

def fold_aggregation(p):
    folds=p['folds'];seen=set();values=[];total=correct=0
    for f in folds:
        if not isinstance(f['id'],str) or not f['id'] or f['id'] in seen:raise ValueError('Distinct fold IDs required')
        seen.add(f['id']);n=count(f['n']);c=count(f['correct'])
        if n==0 or c>n:raise ValueError('Nonempty folds and correct <= n required')
        values.append(c/n);total+=n;correct+=c
    if not folds:raise ValueError('Nonempty folds required')
    return dict(equal_fold_accuracy=statistics.mean(values),pooled_accuracy=correct/total,fold_sd=statistics.stdev(values) if len(values)>1 else None,standard_error=None,scope='Shared training sets can correlate folds; fold SD is not automatically SE or an independent-sample CI')

EXTENSIONS={f.__name__:f for f in [likelihood_transport,binary_association,threshold_confusion,partial_roc,top_k,ordinal_kappa,multiclass_probability,multilabel_metrics,weighted_effective_n,fold_aggregation]}
