"""Independent dense, noncentral Gaussian moment and linear-likelihood checks."""
from functools import lru_cache
from pathlib import Path
import json
import period_exact as pe
from period_exact import np
import period_core as pc


def trajectory(data, m, k, start, theta=0., tau=.72):
    """Forward affine map for a free period or a genuinely coupled m=1 period."""
    if m != 1 and theta:
        raise ValueError("Exact nonzero Gaussian law needs a linear coupling")
    _, _, F, gamma, det, nu, sigma, eta, clocks, err = [x[0] for x in data]
    h = tau/(32*len(eta))
    rate = np.exp(-2*gamma*h)
    sd = np.sqrt(F*(1.-rate**2))
    x = np.zeros((2,65))
    p = np.zeros_like(x)
    x[:,0], p[:,0] = start[0], start[1]
    angles = ((2*np.pi/32*np.array([1,m])+det*h)[:,None]+np.sqrt(h)*nu[:,None]*clocks[k])
    states = []
    for t in range(32):
        states.append(x.copy())
        c, s = np.cos(angles[:,t,None]), np.sin(angles[:,t,None])
        scale = .5 if t == 0 and k == 0 else 1.
        p = rate[:,None]*(p-theta*h*scale*x[::-1])
        p[0,t+1] += sd[0]
        p[1,t+33] += sd[1]
        x,p = c*x+s*p,c*p-s*x
    P = np.stack(states,1)
    fft = np.sqrt(2.)*np.fft.fft(P[:,::2],axis=1)/16
    sensed = np.stack([fft[0,1],fft[1,m]])
    mapping = np.vstack([x,p,sensed.real,sensed.imag])
    N = np.diag(np.r_[np.zeros(4),sigma**2,sigma**2])
    overall = mapping[:,1:]@mapping[:,1:].T+N
    obs = mapping@np.r_[1.,eta[k].ravel()]+np.r_[np.zeros(4),err[k].T.ravel()*np.tile(sigma,2)]
    weights = np.broadcast_to((-h*rate/sd)[:,None],(2,32)).copy()
    if not k:
        weights[:,0] *= .5
    return obs, mapping, overall, P, weights


def dense_moments(obs, mapping, overall, P, weights, m):
    """No use of endpoint whitening or the bivariate Stein identities.

    Stack the full two-mode state and innovation array, solve the direct
    Gaussian conditioning formula, then recursively integrate all monomials.
    """
    response = mapping[:,1:]
    mean = response.T@np.linalg.solve(overall,obs-mapping[:,0])
    posterior = np.eye(64)-response.T@np.linalg.solve(overall,response)
    lift = np.vstack([P[:,:,1:].reshape(64,64),np.eye(64)])
    center = lift@mean+np.r_[P[:,:,0].reshape(-1),np.zeros(64)]
    K = lift@posterior@lift.T

    @lru_cache(None)
    def moment(indices):
        if not indices:
            return 1.
        f, rest = indices[0], indices[1:]
        total = center[f]*moment(rest)
        for j,t in enumerate(rest):
            total += K[f,t]*moment(rest[:j]+rest[j+1:])
        return total

    terms = []
    ed = 0.
    for t in range(32):
        for coeff,idx,noise in (
            (m*weights[0,t], (t,)*(m-1)+(t+32,), t+64),
            (weights[1,t], (t,)*m, t+96)):
            terms.append((coeff,idx+(noise,)))
            ed += coeff**2*moment(idx+idx)
    eh = sum(x*moment(i) for x,i in terms)
    ehh = sum(x*y*moment(tuple(sorted(i+j))) for x,i in terms for y,j in terms)
    return np.array([eh,ehh-ed,ehh-eh*eh,ed])


def run_case(m, K, clock, seed):
    data = pc.draws(1,K,m,seed,clock=clock)
    y,s = pe.stats(data,m)
    labels = pe.from_steps(s)[0]
    starts,records = [],[]
    ref = []
    sensor = []
    q = data[0][0]
    p = data[1][0]
    for k in range(K):
        starts.append((q,p))
        args = trajectory(data,m,k,(q,p))
        r = args[0]
        records.append(r)
        sensor.append(r[4:6]+1j*r[6:8])
        ref.append(dense_moments(*args,m))
        q,p = r[:2],r[2:4]
    diff = np.abs(np.array(ref)-s[0,:,6:10]).max(axis=0)
    obs_diff = abs(np.array(sensor)-y[0]).max()
    if max(obs_diff,*diff) > 5.e-9:
        raise ArithmeticError((seed,diff,obs_diff))
    ret = dict(m=m,K=K,clock=clock,seed=seed,sensor=obs_diff,first=diff[0],
               second_density=diff[1],conditional_variance=diff[2],mean_D=diff[3])
    if m == 1:
        # The nonlinear case has no finite-strength Gaussian likelihood.
        # For m=1 compare both labels to derivatives of the joint density of
        # observed endpoints and sensor readings, holding data fixed.
        def lp(t):
            result = 0.
            for i in range(K):
                _,mat,C,_,_ = trajectory(data,m,i,starts[i],theta=t)
                v = records[i]-mat[:,0]
                sign,ld = np.linalg.slogdet(C)
                if sign != 1.:
                    raise ValueError("Bad density determinant")
                result -= .5*(ld+v@np.linalg.solve(C,v))
            return result
        t = .001
        base = lp(0.)
        a,b,c,d = [np.exp(lp(r*t)-base) for r in (-2,-1,1,2)]
        d1 = (a-8*b+8*c-d)/(12*t)
        d2 = (-a+16*b-30+16*c-d)/(12*t*t)
        ret.update(first_fd=abs(labels[0]-d1), second_fd=abs(labels[1]-d2))
        if ret["first_fd"]>1.e-5 or ret["second_fd"]>1.e-5:
            raise ArithmeticError(ret)
    return ret


def main():
    records = []
    for m in (1,2,3):
        for K in (1,3):
            for j,clk in enumerate(("independent","shared")):
                rec = run_case(m,K,clk,1460001000+100*m+10*K+j)
                records.append(rec)
    errors = {k:max(x.get(k,0.) for x in records) for k in list(records[0])[4:]}
    print(errors,flush=True)
    dest = Path(__file__).resolve().parent/"results"/"period_exact_check.json"
    dest.write_text(json.dumps(dict(max_abs=errors,cases=records),indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
