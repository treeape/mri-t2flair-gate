"""Single-label complete-class confusion matrix with explicit zero-division convention."""
from stat_contract import count
def multiclass(p):
    classes=p['classes'];m=p['matrix'];n=len(classes);policy=p['zero_division']
    if not n or len(set(classes))!=n or len(m)!=n or any(len(r)!=n for r in m):raise ValueError('Unique complete class order and square confusion matrix required')
    if p.get('orientation')!='rows_true_columns_predicted' or p.get('task')!='single_label':raise ValueError('Explicit matrix orientation and single-label task required')
    if policy not in ('zero','unknown'):raise ValueError('Explicit zero or unknown convention required')
    for row in m:
        for x in row:count(x)
    total=sum(map(sum,m));correct=sum(m[i][i] for i in range(n));per=[]
    def div(a,b):return a/b if b else (0 if policy=='zero' else None)
    for i,c in enumerate(classes):
        tp=m[i][i];support=sum(m[i]);predicted=sum(r[i] for r in m);per.append(dict(label=c,support=support,predicted=predicted,precision=div(tp,predicted),recall=div(tp,support),f1=div(2*tp,support+predicted)))
    result={}
    for key in ('precision','recall','f1'):
        result[key]=dict(macro=sum(x[key] for x in per)/n if all(x[key] is not None for x in per) else None,
            support_weighted=sum(x[key]*x['support'] for x in per if x['support'])/total if total and all(x[key] is not None for x in per if x['support']) else None)
    return dict(total=total,correct=correct,accuracy=correct/total if total else None,per_class=per,aggregates=result,
        micro_precision_recall_f1=correct/total if total else None,zero_division=policy,
        scope='All classes included, one true/predicted class per item. Class order not ordinal; no clinical cost weights or multilabel interpretation inferred.')
