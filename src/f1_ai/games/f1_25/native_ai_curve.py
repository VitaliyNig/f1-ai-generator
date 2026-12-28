"""F1 25 local AI-lane cubic, decoded from BuildGraph and SampleFrame.

BuildGraph 0x14067da27..0x14067dc40 rescales the outer neighbours using
full XYZ chord lengths. SampleFrame 0x14067a120 applies the stored ascending
polynomial with a global factor .5. Runtime matrix witness SHA256:
15ce97488620c830a8ffc240390cd6b1ad3c059b324ab4289efd4d6280d8a798.
This is the lane geometry, not a vehicle controller or lane-selection model.
"""
import numpy as np

METHOD='f1-25-native-local-rescaled-catmull-rom/1'
BASIS=np.array([[0.,2.,0.,0.],[-1.,0.,1.,0.],[2.,-5.,4.,-1.],[-1.,3.,-3.,1.]])
MATRIX_SHA='15ce97488620c830a8ffc240390cd6b1ad3c059b324ab4289efd4d6280d8a798'


def gate_tangents(points):
    p=np.asarray(points,float);delta=np.diff(p,axis=0);length=np.linalg.norm(delta,axis=1)
    if np.any(length<1e-5):raise ValueError('Degenerate native gate tangent')
    unit=delta/length[:,None];tangent=np.vstack([unit[0],unit[:-1]+unit[1:],unit[-1]])
    tangent[:,1]=0;norm=np.linalg.norm(tangent,axis=1)
    if np.any(norm<1e-7):raise ValueError('Reversed native gate tangent')
    return tangent/norm[:,None]


def coefficients(points):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<4 or not np.isfinite(p).all():raise ValueError('Invalid native AI lane points')
    a,b,c,d=(p[i:len(p)-3+i].copy() for i in range(4))
    length=np.linalg.norm(c-b,axis=1);previous=np.linalg.norm(b-a,axis=1);following=np.linalg.norm(d-c,axis=1)
    if np.any(np.minimum.reduce([length,previous,following])<1e-5):raise ValueError('Degenerate native AI lane segment')
    a=b+(a-b)*(length/previous)[:,None];d=c+(d-c)*(length/following)[:,None]
    # Keep unhalved native coefficient convention; evaluation applies .5.
    return np.einsum('ij,njc->nic',BASIS,np.stack([a,b,c,d],axis=1))


def evaluate(coeff,t,derivative=0):
    coeff=np.asarray(coeff,float);t=np.asarray(t,float)
    if coeff.shape[-2:]!=(4,3) or derivative not in (0,1,2):raise ValueError('Invalid native AI cubic query')
    if derivative==0:return .5*sum(coeff[...,i,:]*t[...,None]**i for i in range(4))
    if derivative==1:return .5*sum(i*coeff[...,i,:]*t[...,None]**(i-1) for i in range(1,4))
    return .5*(2*coeff[...,2,:]+6*coeff[...,3,:]*t[...,None])


def _sample_counts(coeff,step):
    """Bound speed along every cubic before allocating the sample grid."""
    b0=evaluate(coeff,np.zeros(len(coeff)));b3=evaluate(coeff,np.ones(len(coeff)))
    b1=b0+evaluate(coeff,np.zeros(len(coeff)),1)/3;b2=b3-evaluate(coeff,np.ones(len(coeff)),1)/3
    edges=[np.linalg.norm(y-x,axis=1) for x,y in ((b0,b1),(b1,b2),(b2,b3))]
    # Uniform parameter spacing needs a SPEED bound, not just total arc
    # length. The Bezier derivative is a convex combination of 3*edges.
    upper=3*np.max(np.array(edges),axis=0)
    return np.maximum(3,np.ceil(upper/step).astype(int)+1)


def sample(points,step=.2,counts=None,*,segments=None,with_curvature=True):
    """Sample both sides of each selected knot using the full lane's counts.

    An optional mask only limits which segments are evaluated. Segment and
    phase indices stay in the original basis. Callers may omit curvature
    when they only need station positions and horizontal tangents.
    """
    coeff=coefficients(points)
    if not np.isfinite(step) or step<=0:raise ValueError('Invalid native curve sampling distance')
    if counts is None:
        counts=_sample_counts(coeff,step)
    counts=np.asarray(counts,int)
    if counts.shape!=(len(coeff),) or np.any(counts<3):raise ValueError('Invalid native AI segment sampling counts')
    # Include BOTH one-sided endpoint derivatives/curvatures at every knot.
    active=np.arange(len(coeff))
    if segments is not None:
        mask=np.asarray(segments)
        if mask.dtype!=np.bool_ or mask.shape!=counts.shape or not mask.any():
            raise ValueError('Invalid native AI segment mask')
        active=active[mask]
    sizes=counts[active]
    phases={n:np.linspace(0,1,n) for n in np.unique(sizes)}
    parameter=np.concatenate([phases[n] for n in sizes]);index=np.repeat(active,sizes)
    selected=coeff[index];position=evaluate(selected,parameter);tangent=evaluate(selected,parameter,1)
    speed=np.linalg.norm(tangent[:,[0,2]],axis=1)
    if np.any(speed<1e-7):raise ValueError('Native AI lane contains a stationary cusp')
    curvature=None
    if with_curvature:
        second=evaluate(selected,parameter,2)
        curvature=abs(tangent[:,0]*second[:,2]-tangent[:,2]*second[:,0])/speed**3
    return dict(points=position,tangent=tangent,curvature=curvature,phase=index+1+parameter,segment=index+1,counts=counts)


def coefficient_max_curvature(coeff):
    """The same bound for an explicit native coefficient/corridor blend."""
    from numpy.polynomial import polynomial as Poly
    coeff=np.asarray(coeff,float)
    if coeff.ndim!=3 or coeff.shape[1:]!=(4,3) or not len(coeff) or not np.isfinite(coeff).all():raise ValueError('Invalid native AI cubic coefficients')
    result=[]
    for i,c in enumerate(coeff):
        dx=np.array([c[1,0],2*c[2,0],3*c[3,0]])*.5;dz=np.array([c[1,2],2*c[2,2],3*c[3,2]])*.5
        ax,az=Poly.polyder(dx),Poly.polyder(dz)
        cross=Poly.polysub(Poly.polymul(dx,az),Poly.polymul(dz,ax));speed=Poly.polyadd(Poly.polymul(dx,dx),Poly.polymul(dz,dz))
        stationary=Poly.polysub(2*Poly.polymul(Poly.polyder(cross),speed),3*Poly.polymul(cross,Poly.polyder(speed)))
        roots=Poly.polyroots(stationary)
        at=np.r_[0.,1.,[r.real for r in roots if abs(r.imag)<1e-8 and 0<r.real<1]]
        speed_roots=Poly.polyroots(Poly.polyder(speed));critical=np.r_[0.,1.,[r.real for r in speed_roots if abs(r.imag)<1e-8 and 0<r.real<1]]
        if min(Poly.polyval(critical,speed))<1e-12:raise ValueError('Native AI cubic has no regular planar tangent')
        values=abs(Poly.polyval(at,cross))/Poly.polyval(at,speed)**1.5;j=int(np.argmax(values))
        result.append(dict(segment=i+1,parameter=float(at[j]),curvature=float(values[j])))
    return max(result,key=lambda r:r['curvature'])
