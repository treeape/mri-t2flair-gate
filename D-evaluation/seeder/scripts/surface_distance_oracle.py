"""Explicit finite physical point-set distances; do not infer voxel boundary conventions."""
import math
from stat_contract import finite,explicit
def percentile(v,q):
    v=sorted(v);x=(len(v)-1)*q;i=int(x);f=x-i;return v[i]*(1-f)+v[min(i+1,len(v)-1)]*f
def surface(p):
    explicit(p,'coordinate_frame','physical_unit','point_sampling_definition')
    if p['physical_unit'] not in ('mm','cm','m'):raise ValueError('Known physical unit required; voxel indices are not physical coordinates')
    a=p['points_a'];b=p['points_b']
    if not a or not b:return dict(status='unknown_empty_point_set',hausdorff=None,hd95_pooled=None,hd95_max_directed=None)
    dim=len(a[0])
    if dim not in (2,3) or any(len(x)!=dim for x in a+b):raise ValueError('Consistent 2D/3D coordinates required')
    if len(a)*len(b)>2000000:raise ValueError('Point-pair budget exceeded; use an explicitly validated spatial implementation')
    a=[[finite(v) for v in row] for row in a];b=[[finite(v) for v in row] for row in b]
    def nearest(x,y):return [min(math.sqrt(sum((u-v)**2 for u,v in zip(pt,qt))) for qt in y) for pt in x]
    ab=nearest(a,b);ba=nearest(b,a)
    return dict(status='finite_point_set_summary',physical_unit=p['physical_unit'],n_a=len(a),n_b=len(b),hausdorff=max(max(ab),max(ba)),
        hd95_pooled=percentile(ab+ba,.95),hd95_max_directed=max(percentile(ab,.95),percentile(ba,.95)),
        mean_pooled=sum(ab+ba)/(len(ab)+len(ba)),mean_equal_direction=(sum(ab)/len(ab)+sum(ba)/len(ba))/2,
        scope='Uniform supplied-point weighting with linear sample percentiles; pooled and maximum-directed HD95 differ. No voxel-surface extraction, area weighting, registration validity or clinical benefit inferred.')
