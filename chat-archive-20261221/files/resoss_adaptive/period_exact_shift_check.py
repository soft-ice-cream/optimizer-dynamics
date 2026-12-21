"""Validate period_local_shift with fixed observations and complex Cauchy integrals.

The independent evaluator uses the full dense forward response of both modes.
Complex continuation is used here only to validate analytic production jets.
"""
import period_local_shift as local
import period_exact as ex
from period_exact_check import trajectory
import period_core as pc
from period_exact import np
from pathlib import Path
import json


def evaluate(data, m, k, start, obs, v, tau, t):
    """Return log conditional likelihood and E[H_k|B,c+t v] at complex t."""
    _,_,F,gamma,delta,nu,sigma,eta,clock,_ = (u[0] for u in data)
    h = tau/(32*len(clock))
    a = np.exp(-2*gamma*h)
    b = np.sqrt(-F*np.expm1(-4*gamma*h))
    n = len(t)
    angle = ((2*np.pi/32*np.array([1,m])+delta*h)[None,:,None]
             + np.sqrt(h)*nu[None,:,None]*(clock[k]+t[:,None,None]*v))
    co,si = np.cos(angle),np.sin(angle)
    x = np.zeros((n,2,33),complex)
    p = np.zeros_like(x)
    x[:,:,0] = start[0]
    p[:,:,0] = start[1]
    history = []
    for j in range(32):
        history.append(x)
        p = p*a[None,:,None]
        p[:,:,j+1] += b
        c,s = co[:,:,j,None],si[:,:,j,None]
        x,p = c*x+s*p, c*p-s*x
    hist = np.stack(history,axis=2)
    omega = 2*np.pi*np.array([1,m])[:,None]*np.arange(16)/16
    C = np.sqrt(2.)/16*np.stack([np.cos(omega),-np.sin(omega)],axis=1)
    both = C[None]@hist[:,:,::2]
    maps = np.concatenate([x[:,:,None,:],p[:,:,None,:],both],axis=2)
    R = maps[:,:,:,1:]
    cov = R@R.swapaxes(-2,-1)
    cov[:,:,2:,2:] += np.eye(2)*sigma[None,:,None,None]**2
    residual = obs.reshape(4,2).T[None]-maps[:,:,:,0]
    invz = np.linalg.solve(cov,residual[...,None])
    # Analytic continuation uses transpose, never conjugation.
    log = -.5*(np.log(np.linalg.det(cov))+(residual*invz[...,0]).sum(-1)).sum(-1)
    post = np.eye(32)-R.swapaxes(-2,-1)@np.linalg.solve(cov,R)
    eta_bar = (R.swapaxes(-2,-1)@invz)[...,0]
    steps = hist[:,:,:,1:]
    mean = hist[:,:,:,0]+(steps@eta_bar[...,None])[...,0]
    cov_qe = steps[:,0]@post[:,0]
    var = (cov_qe*steps[:,0]).sum(-1)
    joint = np.diagonal(cov_qe,axis1=-2,axis2=-1)
    # Conditional normal polynomial by recursion in the low mode.
    moments = [np.ones_like(mean[:,0]),mean[:,0]]
    for r in range(2,m+1):
        moments.append(mean[:,0]*moments[-1]+(r-1)*var*moments[-2])
    low = eta_bar[:,0]*moments[m-1]
    if m > 1:
        low += (m-1)*joint*moments[m-2]
    score = -h*m*a[0]/b[0]*low*mean[:,1]-h*a[1]/b[1]*eta_bar[:,1]*moments[m]
    if not k:
        score[:,0] *= .5
    return np.stack([log,score.sum(-1)],axis=1)


def reference(data,m,k,start,obs,v,tau,radius,samples=16):
    circle = np.exp(2j*np.pi*np.arange(samples)/samples)
    r = radius/max(1.,np.max(abs(v)))
    values = evaluate(data,m,k,start,obs,v,tau,circle*r)
    values -= values.mean(0)
    d = (values/circle[:,None]).mean(0)/r
    d2 = 2*(values[:,0]/circle**2).mean()/r**2
    return np.array([d[0],d2,d[1]])


def check(m,K,clock,tau,seed):
    data = pc.draws(1,K,m,seed,tau=tau,clock=clock)
    rng = np.random.default_rng(seed+1)
    v = rng.standard_normal(data[8].shape)/np.sqrt(32)
    if clock == "shared":
        v[:,:,1,:] = v[:,:,0,:]
    v[:,0,:,:] = 1./np.sqrt(32)
    if K >= 3:
        v[:,1,:,:] = 0.
        v[:,1,:,7] = 1.
        v[:,2] *= 4.
    result = local.directional(data,m,v,tau)[0]
    zero = local.directional(data,m,0*v,tau)
    twice = local.directional(data,m,-2*v,tau)[0]
    scaling = abs(twice-result*np.array([-2.,4.,-2.])).max()
    if np.max(abs(zero)) != 0. or scaling > 1.e-10:
        raise ArithmeticError((zero,scaling))
    _,terms = ex.stats(data,m,tau)
    q,p = data[0][0],data[1][0]
    err,rel,contour,imag = np.zeros((4,3))
    e0 = 0.
    for k in range(K):
        obs = trajectory(data,m,k,(q,p),tau=tau)[0]
        if k < 5 or k == K-1 or (k+1)%12 == 0:
            u = reference(data,m,k,(q,p),obs,v[0,k],tau,.04)
            w = reference(data,m,k,(q,p),obs,v[0,k],tau,.02)
            t = evaluate(data,m,k,(q,p),obs,v[0,k],tau,np.array([0.]))[0,1]
            e0 = max(e0,abs(terms[0,k,6]-t))
            err = np.maximum(err,abs(result[k]-u.real))
            rel = np.maximum(rel,abs(result[k]-u.real)/(1.+abs(u.real)))
            contour = np.maximum(contour,abs(u.real-w.real))
            imag = np.maximum(imag,abs(u.imag))
        q,p = obs[:2],obs[2:4]
    ret = dict(m=m,K=K,clock=clock,tau=tau,seed=seed,abs=err.tolist(),
               scaled=rel.tolist(),two_contours=contour.tolist(),imag=imag.tolist(),
               first_projection=e0,homogeneous=scaling)
    if np.max(rel) > 1.e-6 or e0 > 1.e-8:
        raise ArithmeticError(ret)
    return ret


def main():
    records = []
    for m in (1,2,3):
        for j,clk in enumerate(("independent","shared")):
            for i,(K,tau) in enumerate(((1,.48),(12,.72),(96,.72))):
                records.append(check(m,K,clk,tau,1462100000+1000*m+100*j+10*i))
    maxima = {k:np.max([x[k] for x in records],axis=0).tolist() for k in list(records[0])[5:]}
    print(maxima,flush=True)
    dest = Path(__file__).resolve().parent/"results"/"period_exact_shift_check.json"
    dest.write_text(json.dumps(dict(maxima=maxima,cases=records),indent=2,allow_nan=False)+"\n",
                    encoding="utf8")


if __name__ == "__main__":
    main()
