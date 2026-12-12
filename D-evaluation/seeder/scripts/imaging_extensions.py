"""Small explicit image-geometry/intensity evidence packets, never guessed acquisition metadata."""
import math,statistics
from stat_contract import finite,count,explicit

def vector(v,n=3):
    if len(v)!=n:raise ValueError('Wrong vector dimension')
    return [finite(x) for x in v]
def grid(p):
    shape=p['shape'];spacing=vector(p['spacing'])
    if len(shape)!=3 or any(count(x)<1 for x in shape) or min(spacing)<=0:raise ValueError('Positive 3D shape and spacing required')
    explicit(p,'physical_unit');return shape,spacing
def modality_rescale(p):
    explicit(p,'input_unit','output_unit');s=finite(p['slope']);b=finite(p['intercept']);values=[finite(x) for x in p['stored_values']]
    if not values or s==0 or p.get('rescale_already_applied') is not False:raise ValueError('Nonempty stored values, nonzero slope and unapplied rescale declaration required')
    return dict(values=[s*x+b for x in values],output_unit=p['output_unit'],scope='One supplied modality rescale; no automatic HU inference, VOI windowing or second application to already scaled values')
def coordinate_convention(p):
    source,target=p['source_frame'],p['target_frame'];allowed={'RAS','LPS'}
    if source not in allowed or target not in allowed:raise ValueError('Only explicitly declared RAS/LPS physical frames supported')
    explicit(p,'physical_unit');points=[vector(x) for x in p['points']];sign=[-1,-1,1] if source!=target else [1,1,1]
    return dict(points=[[a*b for a,b in zip(row,sign)] for row in points],target_frame=target,scope='Coordinate convention conversion only, not patient registration, voxel reorientation or proof of anatomical laterality')
def grid_extent(p):
    shape,spacing=grid(p)
    return dict(voxel_support_extent=[n*s for n,s in zip(shape,spacing)],first_to_last_center_extent=[(n-1)*s for n,s in zip(shape,spacing)],physical_unit=p['physical_unit'],scope='Axis-aligned extent along grid axes; voxel support versus center separation. Neither proves acquired resolution.')
def resample_origin(p):
    shape,spacing=grid(p);new=p['new_shape'];new_spacing=vector(p['new_spacing']);origin=vector(p['origin']);d=p['direction']
    if len(new)!=3 or any(count(n)<1 for n in new) or min(new_spacing)<=0 or len(d)!=3:raise ValueError('Positive output grid and direction matrix required')
    d=[vector(r) for r in d]
    if any(abs(sum(d[k][i]*d[k][j] for k in range(3))-int(i==j))>1e-10 for i in range(3) for j in range(3)):raise ValueError('Orthonormal direction required')
    mode=p['alignment']
    if mode not in ('first_voxel_center','grid_center'):raise ValueError('Explicit alignment convention required')
    shift=[((a-1)*b-(c-1)*e)/2 for a,b,c,e in zip(shape,spacing,new,new_spacing)] if mode=='grid_center' else [0,0,0]
    return dict(new_origin=[origin[i]+sum(d[i][j]*shift[j] for j in range(3)) for i in range(3)],scope='Same orthonormal direction, declared alignment; changing spacing alone does not preserve both first-center and center-of-grid location')
def crop_coordinates(p):
    shape,spacing=grid(p);start=p['crop_start'];size=p['crop_shape'];points=p['old_indices']
    if len(start)!=3 or len(size)!=3 or any(count(a)+count(b)>n or b<1 for a,b,n in zip(start,size,shape)):raise ValueError('Crop must lie inside original grid')
    d=p['direction'];origin=vector(p['origin'])
    if len(d)!=3:raise ValueError('3x3 direction required')
    d=[vector(r) for r in d]
    if any(abs(sum(d[k][i]*d[k][j] for k in range(3))-int(i==j))>1e-10 for i in range(3) for j in range(3)):raise ValueError('Orthonormal direction required')
    indices=[]
    for row in points:
        row=vector(row)
        if any(not a<=x<a+b for x,a,b in zip(row,start,size)):raise ValueError('Point outside selected crop')
        indices.append([x-a for x,a in zip(row,start)])
    return dict(new_origin=[origin[i]+sum(d[i][j]*start[j]*spacing[j] for j in range(3)) for i in range(3)],new_indices=indices,scope='Crop-origin translation preserves physical points; no resampling, padding, registration or implicit zero-origin reset')
def dicom_window(p):
    c=finite(p['center']);w=finite(p['width']);values=[finite(x) for x in p['values']]
    if p.get('function')!='LINEAR' or w<1:raise ValueError('DICOM LINEAR requires width>=1; LINEAR_EXACT and SIGMOID differ')
    def win(x):
        if x<=c-.5-(w-1)/2:return 0.
        if x>c-.5+(w-1)/2:return 1.
        return (x-(c-.5))/(w-1)+.5
    return dict(display_fraction=[win(x) for x in values],scope='DICOM LINEAR normalized display fraction after modality transform; not changed stored HU, not MONOCHROME1 inversion')
def acquisition_acceleration(p):
    full=count(p['full_phase_lines']);sample=p['sampled_line_indices'];acs=p['calibration_line_indices']
    if full<1 or any(type(x)!=int or not 0<=x<full for x in sample+acs) or len(set(sample))!=len(sample) or len(set(acs))!=len(acs):raise ValueError('Distinct valid phase-line indices within full grid required')
    acquired=set(sample)|set(acs)
    if not acquired:raise ValueError('At least one acquired line required')
    return dict(acquired_unique_lines=len(acquired),line_acceleration=full/len(acquired),scope='Cartesian one-dimensional unique phase-line count includes overlapping ACS once. Not wall-clock speedup, 2D/3D acceleration or SNR guarantee.')
def denormalize_error(p):
    scale=finite(p['scale']);offset=finite(p['offset']);sse=finite(p['normalized_sse']);n=count(p['elements']);explicit(p,'original_unit')
    if scale<=0 or sse<0 or n<1 or p.get('shared_affine_transform') is not True:raise ValueError('Shared positive affine scale, nonnegative SSE and positive count required')
    return dict(original_sse=sse*scale*scale,original_rmse=math.sqrt(sse/n)*scale,original_unit=p['original_unit'],scope='Original = normalized*scale+offset, same transform applied to prediction/reference. Offset cancels; independently normalized images do not satisfy this identity.')
def global_ssim(p):
    a=[finite(x) for x in p['reference']];b=[finite(x) for x in p['prediction']];span=finite(p['data_range']);k1=finite(p.get('k1',.01));k2=finite(p.get('k2',.03))
    if len(a)!=len(b) or len(a)<2 or min(span,k1,k2)<=0 or p.get('covariance')!='population':raise ValueError('Aligned >=2 samples, positive constants/range and population covariance required')
    ma,mb=statistics.mean(a),statistics.mean(b);va=statistics.pvariance(a);vb=statistics.pvariance(b);cov=sum((x-ma)*(y-mb) for x,y in zip(a,b))/len(a);c1=(k1*span)**2;c2=(k2*span)**2
    return dict(global_ssim=(2*ma*mb+c1)*(2*cov+c2)/((ma*ma+mb*mb+c1)*(va+vb+c2)),scope='Single global window with population moments; not mean local/3D/multiscale SSIM or the default of arbitrary libraries')
def normalized_rmse(p):
    a=[finite(x) for x in p['reference']];b=[finite(x) for x in p['prediction']];mode=p['normalization']
    if not a or len(a)!=len(b) or mode not in ('euclidean','range','mean'):raise ValueError('Aligned arrays and explicit supported normalization required')
    mse=statistics.mean((x-y)**2 for x,y in zip(a,b));den={'euclidean':math.sqrt(statistics.mean(x*x for x in a)),'range':max(a)-min(a),'mean':statistics.mean(a)}[mode]
    return dict(rmse=math.sqrt(mse),denominator=den,nrmse=math.sqrt(mse)/den if den>0 else None,scope='Reference-based normalization; nonpositive denominator remains unknown. NRMSE conventions are not interchangeable.')

EXTENSIONS={f.__name__:f for f in [modality_rescale,coordinate_convention,grid_extent,resample_origin,crop_coordinates,dicom_window,acquisition_acceleration,denormalize_error,global_ssim,normalized_rmse]}
