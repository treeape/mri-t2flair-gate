"""Explicit voxel-to-world teaching evidence; do not infer a NIfTI transform or unit."""
import argparse,hashlib,json,math
from pathlib import Path

def finite(x):return type(x) in (float,int) and math.isfinite(x)
def determinant(a):
    return a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0])

def geometry(packet):
    if packet.get('index_convention')!='zero_based_voxel_centers':raise ValueError('Explicit supported voxel-center convention required')
    if not isinstance(packet.get('coordinate_frame'),str) or not packet['coordinate_frame'].strip():raise ValueError('Coordinate frame must be supplied')
    a=packet['voxel_to_world']
    if not isinstance(a,list) or len(a)!=4 or any(not isinstance(r,list) or len(r)!=4 or any(not finite(v) for v in r) for r in a):raise ValueError('Finite 4x4 affine required')
    if a[3]!=[0,0,0,1]:raise ValueError('Projective transforms are not supported')
    det=determinant(a)
    if det==0 or not math.isfinite(det):raise ValueError('Singular or numerically invalid affine')
    units={'mm':1.0,'m':1000.0,'micron':.001};unit=packet.get('world_unit');scale=units.get(unit)
    if unit not in (*units,'unknown',None):raise ValueError('Unsupported spatial unit')
    count=packet.get('foreground_voxels')
    if count is not None and (type(count) is not int or count<0):raise ValueError('Nonnegative integer mask voxel count required')
    points=packet.get('voxel_points',[])
    if any(not isinstance(p,list) or len(p)!=3 or any(not finite(x) for x in p) for p in points):raise ValueError('Finite 3D voxel coordinates required')
    world=[[sum(a[i][j]*p[j] for j in range(3))+a[i][3] for i in range(3)] for p in points]
    lengths=[math.sqrt(sum(a[i][j]**2 for i in range(3))) for j in range(3)]
    # General affine voxel volume is |det(A)|, not the product of column lengths when sheared.
    volume=abs(det)*scale**3 if scale is not None else None
    result=dict(coordinate_frame=packet['coordinate_frame'],world_unit=unit,world_points=world,
        world_points_mm=[[v*scale for v in p] for p in world] if scale is not None else None,
        axis_step_lengths_in_world_unit=lengths,voxel_volume_mm3=volume,
        mask_volume_ml=volume*count/1000 if volume is not None and count is not None else None,
        spatial_orientation_sign=1 if det>0 else -1,unknown=[] if scale is not None else ['Spatial unit absent/unknown; do not label coordinates mm or report physical volume.'],
        scientific_score=None,limits='Supplied affine and binary voxel count only. No choice between qform/sform, registration verification, anatomical laterality inference, partial-volume model or clinical conclusion.')
    distances=[]
    for pair in packet.get('distance_pairs',[]):
        if not isinstance(pair,list) or len(pair)!=2 or any(type(i) is not int or i<0 or i>=len(points) for i in pair):raise ValueError('Distance pair indexes must refer to supplied points')
        first,second=(world[i] for i in pair);d=math.sqrt(sum((x-y)**2 for x,y in zip(first,second)))
        distances.append(dict(point_indices=pair,distance_mm=d*scale if scale is not None else None))
    result['point_distances']=distances
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet');p.add_argument('output');a=p.parse_args()
    source=Path(a.packet);result=geometry(json.loads(source.read_text(encoding='utf-8-sig')));result['input_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    with Path(a.output).open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('Computed explicit geometric evidence; unknown units stay unknown.')
