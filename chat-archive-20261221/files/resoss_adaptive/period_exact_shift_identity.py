"""Check clock-shift identities on one-dimensional conditional posteriors.

Fix one observed period and the orthogonal clock complement. Integrate the
clock direction joining the centre and lagged shifts. This tests exact
finite-step identities only. No empirical scaling limit is inferred.
"""
from pathlib import Path
import json
import period_exact as ex
from period_exact import np
import period_local_shift as local
import period_global_shift as whole
import period_global as first
import period_shift as shift

TAU = .12


def integrate(data,m,y,endpoint,u,w,degree):
    # Gauss-Legendre composite integration on [-14,14] in a standard
    # Gaussian coordinate, keeping both physical endpoint and sensor fixed.
    weights, gauss = np.polynomial.legendre.leggauss(degree)
    t = (np.arange(-14.,14.,.25)[:,None]+.125*(1.+weights)).ravel()
    quad = np.broadcast_to(gauss,(112,degree)).ravel()*.125
    a,s = shift.clock_stats(data,w)
    a,s = float(a[0]),float(s[0])
    if s < 1.e-12:
        raise ValueError("Degenerate shift difference")
    n = len(t)
    draw = [np.repeat(x,n,axis=0) for x in data]
    draw[8] += ((t-a/np.sqrt(s))/np.sqrt(s))[:,None,None,None]*w
    q,p,F,gamma,det,nu,sigma,_,clock,_ = draw
    h = TAU/32
    g = np.exp(-2*gamma*h)
    b = np.sqrt(F*(1.-g*g))
    x = np.zeros((n,2,33))
    v = np.zeros_like(x)
    x[:,:,0],v[:,:,0] = q,p
    frames = []
    for j in range(32):
        if not j%2:
            frames.append(x.copy())
        angle = 2*np.pi/32*np.array([1.,m])+h*det+np.sqrt(h)*nu*clock[:,0,:,j]
        c,r = np.cos(angle)[:,:,None],np.sin(angle)[:,:,None]
        v *= g[:,:,None]
        v[:,:,j+1] += b
        x,v = c*x+r*v,c*v-r*x
    X = np.stack([x,v],axis=2)
    A = np.stack(frames,axis=2)
    phi = 2*np.pi/16*np.array([1,m])[:,None]*np.arange(16)
    sensor = (np.sqrt(2.)/16*np.stack([np.cos(phi),-np.sin(phi)],axis=1))[None]@A
    M = np.concatenate([X,sensor],axis=2)
    noise = np.stack([sigma*0,sigma*0,sigma**2,sigma**2],axis=2)
    C = M[:,:,:,1:]@M[:,:,:,1:].swapaxes(-2,-1)+noise[:,:,:,None]*np.eye(4)
    observation = np.stack([np.sqrt(2.)*endpoint.real,-np.sqrt(2.)*endpoint.imag,
                            y[:,0,:].real,y[:,0,:].imag],axis=2)
    residual = observation-M[:,:,:,0]
    # Generate one compatible heat/sensor draw per clock for the local API.
    # No integration weight is taken from that simulated representative.
    Et = X[:,:,:,1:].swapaxes(-2,-1)
    eta = (Et@np.linalg.solve(C[:,:,:2,:2],residual[:,:,:2,None]))[...,0]
    err = (residual[:,:,2:]-(sensor[:,:,:,1:]@eta[...,None])[...,0])/sigma[:,:,None]
    draw[7] = eta[:,None,:,:]
    draw[9] = err[:,None,:,:]
    given = np.repeat(y,n,axis=0)
    actual,steps = ex.stats(draw,m,TAU)
    mismatch = max(abs(actual-given).max(),abs(shift.starts(draw,m,TAU)[:,1]-endpoint).max())
    if mismatch>1.e-9:
        raise ArithmeticError(("Incompatible observations",mismatch))
    rows = []
    for mode in ("block","global"):
        j = 0 if mode=="block" else 2
        V = C[:,:,j:,j:]
        R = residual[:,:,j:]
        loglik = -.5*(np.linalg.slogdet(V)[1]+(R*np.linalg.solve(V,R[...,None])[...,0]).sum(-1)).sum(-1)
        loglik -= .5*t*t
        posterior = np.exp(loglik-loglik.max())*quad
        prob = posterior/posterior.sum()
        e = steps[:,0,6] if j==0 else first.from_observations(draw,m,given,TAU)
        # The common second-order basis cancels in the direction difference.
        raw = np.column_stack([e,np.zeros_like(e)])
        trials = []
        for d in (u,u+w):
            vel = np.repeat(d,n,axis=0)
            if not j:
                parts = local.directional(draw,m,vel,TAU)[:,0]
            else:
                parts = whole.directional(draw,m,given,vel,TAU)
            trials.append(shift.combine(raw,parts,shift.clock_stats(draw,vel)))
        d1,d2 = (trials[1]-trials[0]).T
        z = np.sqrt(s)*(t-prob@t)
        target = 4*s*(prob@(trials[0][:,0]*z))+2*s*s
        observed = prob@(d2*z*z)
        rows.append(dict(mode=mode,degree=degree,observations=mismatch,squared_direction=s,
                         shift1=prob@d1,shift2=prob@d2,first_pair=prob@(d1*z)-s,
                         second_pair=observed-target,second_reference=target))
    return rows


def main():
    rows = []
    for m in (1,2,3):
        for k,clock in enumerate(("independent","shared")):
            seed = 1463000000+100*m+10*k
            data = shift.draws(1,1,m,seed,TAU,clock=clock)
            data[2][:] = .72
            data[3][:] = .21
            data[5][:] = .5*np.array([1,m])
            data[6][:] = .13
            y = ex.stats(data,m,TAU)[0]
            end = shift.starts(data,m,TAU)[:,1]
            u = shift.direction(shift.lagged(data,y,TAU),data,m,TAU)
            w = shift.direction(y,data,m,TAU)-u
            for degree in (8,12):
                for record in integrate(data,m,y,end,u,w,degree):
                    rows.append(dict(m=m,clock=clock,seed=seed,**record))
    maxima = {key:max(abs(r[key]) for r in rows if r["degree"]==12)
              for key in ("observations","shift1","shift2","first_pair","second_pair")}
    print(maxima,flush=True)
    if max(maxima.values())>1.e-7:
        raise ArithmeticError(maxima)
    f = Path(__file__).resolve().parent/"results"/"period_exact_shift_identity.json"
    f.write_text(json.dumps(dict(maximum_12=maxima,rows=rows),indent=2,allow_nan=False)+"\n",
                 encoding="utf-8")


if __name__=="__main__":
    main()
