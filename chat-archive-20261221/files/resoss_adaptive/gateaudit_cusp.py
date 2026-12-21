"""Threshold example for fixed 321-category scores with four-knot interpolation.

Pairs the exact interval checks of gateaudit_cusp_interval with a numerical
second-order coefficient, computed independently via the original innovation
basis. Uses both the normalized Gaussian 'second' and the frozen pilot.
"""
from common import np, save
from gate_curve import DESIGN, encode_many, base_state, slow_features
from gateaudit_cusp_interval import checked, ROOT_BRACKET
from gateaudit_jets import full, fields, SQ
from gateaudit_curve import solve_interpolation, rotation, CUBES
from gateaudit_density import resolution, reference
from gateaudit_mix import protect, gate
from scipy.special import logsumexp
from itertools import permutations

Z = np.array([1.315+.12j,.05-1.315j])
GAIN = np.array([ROOT_BRACKET.mid(),-.79])
D = DESIGN['I']
STD = D.nu*np.sqrt(D.tau)
ANGLE = 9.*STD/160.


def coefficient():
    q2,slope,_,_ = checked()
    n = D.K*32
    # Preceding thermal and bridge variation. The clock projections retain
    # the final innovation in the centering despite only n-1 steps.
    directions = np.eye(3*n)
    before = full(Z,GAIN,D,np.full(n-1, ANGLE/n),directions)[0][1]
    phi = ANGLE*(n-1)/n
    dq = SQ*(before[:,0]*np.cos(phi)-before[:,1]*np.sin(phi))
    v = dq@dq
    dt,decay,_,_ = fields(D)
    scale = -7.5*D.m*4**(D.m-1)*q2*slope**2*v*decay[0]*dt*GAIN[0]/SQ
    direction = 1j*np.exp(1j*(np.pi/16.+ANGLE/n-ANGLE))
    leading = scale*np.array([direction.real,direction.imag,0.,0.])
    E,V,B = base_state(Z[None],GAIN[None],D,np.array([ANGLE]))
    L = np.linalg.cholesky(V[0])
    Wlead = np.linalg.solve(L,leading)
    obs = rotation(D,np.array([ANGLE]))[0]@(E[0]+B[0]+L@(Wlead/np.linalg.norm(Wlead)))
    end = full(Z,GAIN,D,np.full(n,ANGLE/n),directions)[0][1]
    w = np.linalg.solve(L,end.T@dq)
    lead = Wlead*(108./3125.)
    raw = 2.*np.einsum('i,j,k->ijk',lead,w,w)/v
    tensor = raw+raw.transpose(2,0,1)+raw.transpose(1,2,0)
    return v,lead,tensor,obs


def component_state(fields,angles,obs):
    W = np.zeros((len(angles),4,4))
    a,b = np.tril_indices(4)
    W[:,a,b] = fields[:,8:18]
    logdet = np.trace(W,axis1=1,axis2=2)
    W[:,np.arange(4),np.arange(4)] = np.exp(np.diagonal(W,axis1=1,axis2=2))
    y = rotation(D,angles).transpose(0,2,1)@obs
    x = np.einsum('nij,nj->ni',W,y-fields[:,:4])
    t = np.empty((len(angles),4,4,4))
    for n,abc in enumerate(CUBES):
        for a,b,c in set(permutations(abc)):
            t[:,a,b,c] = fields[:,18+n]
    u = fields[:,4:8]
    ll = reference(x[:,None],u,t)[:,0]+(logdet-2.*np.log(2.*np.pi))[:,None]
    return ll,x-u,u,t


def derivatives(r,u,t,a,U):
    # d/du(log Gaussian) and derivative of each Hermite multiplier.
    def skew(z,v):
        v3 = lambda e,q: np.einsum('ijk,i,j,k',e,q,z,z)
        tr = lambda e,q: np.einsum('ijj,i',e,q)
        s = v3(t,z)/6.-tr(t,z)/2.
        ds = v3(U,z)/6.-tr(U,z)/2.-v3(t,v)/2.+tr(t,v)/2.
        odd = (1.-np.tanh(np.tanh(s)))*(1.-np.tanh(s)**2)*ds
        return s,ds,odd
    s,ds,odd = skew(r,a)
    small = skew(r/np.sqrt(.78),a/np.sqrt(.78))[2]
    h,dh = (t*t).sum()/6.,(t*U).sum()/3.
    poly = (1.+s)*ds/(1.+s+s*s/2.)-dh/(2.+h)
    Cinv = np.linalg.inv(np.eye(4)+np.outer(u,u))
    bias = (1.+u@Cinv@r)*(a@Cinv@r)-a@Cinv@u
    return np.array([0.,r@a,r@a+odd,r@a+poly,r@a/.78+small,0.,0.,bias])


def encode(p):
    return encode_many(Z[None],GAIN[None],D,p)[0]


def interpolated(angles,u,level):
    intervals = (160*level+32)*(1 if u==4.5 else 2)
    step = 2.*u*STD/intervals
    p = (np.arange(intervals+1)-intervals//2)*step
    use,weights = solve_interpolation(p,angles)
    assert abs(weights[161]-np.array([-6.,108.,27.,-4.])/125.).max()<1.e-10
    # Inspect only knots actually queried by the 321 evaluation categories.
    unique,inverse = np.unique(use.ravel(),return_inverse=True)
    knots = encode(p[unique])
    part = knots[inverse.reshape(use.shape)]
    return step,np.einsum('nki,nk->ni',part,weights)


def main():
    variance,lead,tensor,y = coefficient()
    norm = np.linalg.norm(lead)
    points,mass = resolution(320)
    angle = points*STD
    # Specify the mathematical clock mesh exactly at the crossing.
    angle[161] = ANGLE
    guard = lambda l: protect(np.array([[l]]),y[None])[0,0]
    total = lambda l: guard(logsumexp(l,b=mass))
    full = encode(angle)
    full_ll = component_state(full,angle,y)[0]
    full_log = total(full_ll[:,1])
    prior = gate(slow_features(Z[None],GAIN[None],D)[2])[0]
    blend = lambda q:logsumexp(q,b=prior,axis=1)
    fixed_pilot = total(blend(full_ll))
    packed = np.array([tensor[a,b,c] for a,b,c in CUBES])
    out = []
    for span in (4.5,9.):
        base = encode(np.clip(angle,-span*STD,span*STD))
        values,r,u,t = component_state(base,angle,y)
        raw = values[:,1]
        mixture = total(raw)
        limit = norm*mass[161]*(1.-1.e-4)*np.exp(raw[161]-mixture)
        ell = blend(values)
        pilot = total(ell)
        grad = derivatives(r[161],u[161],t[161],lead,tensor)
        x0,u0,t0 = r[161]+u[161],u[161],t[161]
        shift_ll = lambda z: reference(x0[None,None],(u0+z*lead)[None],(t0+z*tensor)[None])[0,0]
        eps = 1.e-4
        gradient_error = np.max(abs((shift_ll(eps)-shift_ll(-eps))/(2.*eps)-grad))
        assert gradient_error<1.e-9
        limit_p = (1.-1.e-4)*mass[161]*np.exp(values[161]-pilot)@(prior*grad)
        print('span',span,'pre-variance',variance,'local coefficient',norm,
              'protected coefficient',limit,'clipping',mixture-full_log,
              'pilot coefficient',limit_p,'pilot clipping',pilot-fixed_pilot,flush=True)
        for j in (1,2,4,8,16,32,64,128,256,512):
            h,values = interpolated(angle,span,j)
            ll = component_state(values,angle,y)[0]
            scores = ll[:,1]
            shift = (values[161,4:8]-base[161,4:8])/h**2
            diff = (values[161,18:]-base[161,18:])/h**2
            tensor_err = np.linalg.norm(diff-packed)/np.linalg.norm(packed)
            cond = (scores[161]-raw[161])/h**2
            mean = (total(scores)-mixture)/h**2
            pilot_step = (total(blend(ll))-pilot)/h**2
            err = np.linalg.norm(shift-lead)/norm
            row = dict(span=span,j=j,h=h,variance=variance,reference=norm,shift=np.linalg.norm(shift),
                       vector_relative_error=err,conditional=cond,mixture_reference=limit,
                       mixture=mean,clipping=mixture-full_log,tensor_relative_error=tensor_err,
                       pilot_reference=limit_p,pilot=pilot_step,pilot_clipping=pilot-fixed_pilot,
                       gradient_error=gradient_error)
            if j==256:
                assert max(err,tensor_err,abs(cond/norm-1.),abs(pilot_step/limit_p-1.))<.05
            print(j,'shift, tensor %.4g %.4g conditional %.7g aggregate %.7g pilot %.7g'%(
                  err,tensor_err,cond,mean,pilot_step),flush=True)
            out.append(row)
    save('gateaudit_cusp',out)


if __name__=='__main__':
    main()
