import math
def finite(x,name='number'):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):raise ValueError('Finite '+name+' required')
    return float(x)
def count(x,name='count'):
    if isinstance(x,bool) or not isinstance(x,int) or x<0:raise ValueError('Nonnegative integer '+name+' required')
    return x
def probability(x):
    x=finite(x)
    if not 0<=x<=1:raise ValueError('Probability outside [0,1]')
    return x
def explicit(packet,*keys):
    for k in keys:
        if not isinstance(packet.get(k),str) or not packet[k].strip():raise ValueError('Explicit '+k+' required')
