"""Binary probability scores and explicitly binned ECE; not a universal calibration test."""
import math
from stat_contract import probability,explicit

def calibration(p):
    explicit(p,'positive_definition','analysis_unit')
    y=p['labels'];s=[probability(x) for x in p['probabilities']]
    if not y or len(y)!=len(s) or any(type(x) is not int or x not in (0,1) for x in y):raise ValueError('Equal nonempty binary-label/probability arrays required')
    edges=[probability(x) for x in p['bin_edges']]
    if len(edges)<2 or edges[0]!=0 or edges[-1]!=1 or any(a>=b for a,b in zip(edges,edges[1:])):raise ValueError('Strictly increasing edges covering [0,1] required')
    bins=[];ece=0;n=len(y)
    for i,(a,b) in enumerate(zip(edges,edges[1:])):
        ix=[j for j,v in enumerate(s) if a<=v and (v<b or i==len(edges)-2 and v==1)]
        conf=sum(s[j] for j in ix)/len(ix) if ix else None;freq=sum(y[j] for j in ix)/len(ix) if ix else None
        if ix:ece+=len(ix)/n*abs(conf-freq)
        bins.append(dict(lower=a,upper=b,n=len(ix),mean_probability=conf,event_fraction=freq))
    losses=[-math.log(v if t else 1-v) if (v if t else 1-v)>0 else None for t,v in zip(y,s)]
    return dict(n=n,brier=sum((v-t)**2 for t,v in zip(y,s))/n,log_loss=sum(losses)/n if None not in losses else None,
        log_loss_state='positive_infinity' if None in losses else 'finite',probability_clipping=False,ece=ece,bins=bins,
        bin_policy='[left,right), last bin includes 1',scope='Descriptive scores on supplied sample; ECE depends on bins and does not prove calibration, discrimination or clinical utility')
