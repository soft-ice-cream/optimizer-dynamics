"""Additional last-window diagnostic at a fixed, non-small time of the averaged model."""
from check_energy import (np, json, OUT, CASES, DATA, A, B, C, G1, G2, S1, S2, L1, L2, V)

N = 24576
BATCH = 512
SEED = 8732113
H = .48
WINDOW = .0001
T = .01

def simulate(x, y, ell, chi, horizon, dw):
    dt = horizon/len(dw)
    for inc in dw:
        w1 = S1*(inc[:,0]+1j*inc[:,1])[:,None]
        w2 = S2*(inc[:,2]+1j*inc[:,3])[:,None]
        r = np.exp(1j*chi)
        k1 = L1*x+2*C*x.conj()*y*r.conj()
        k2 = L2*y+C*x*x*r
        x1 = x+dt*k1+w1
        y1 = y+dt*k2+w2
        chi = chi+inc[:,4,None]*np.sqrt(V)
        r = np.exp(1j*chi)
        x = x+.5*dt*(k1+L1*x1+2*C*x1.conj()*y1*r.conj())+w1
        y = y+.5*dt*(k2+L2*y1+C*x1*x1*r)+w2
        ell = ell+.5*dt*L2*(2*ell+dt*L2*ell+w2)+w2
    return x,y,ell,chi

def constants(a,b):
    # Conditional bridge variance coefficient and upper bound on the remainder.
    x = abs(a)
    y = abs(b)
    k = abs(C)
    R = 8/12*(k*x*y*S1)**2*2+(2*(1j*b.conj()*C*a*a).real)**2*V/12
    d = 2*S1**2+4*S2**2
    r = max(S1**2,2*S2**2)
    m = np.sqrt(x*x+2*y*y+(d+14*r)*T)
    q = abs(L1)*m+2*k*m*m
    b4 = 8**.25*S1+q*np.sqrt(T)
    b8 = 384**.125*S1+q*np.sqrt(T)
    P = b4*b4+2*x*q+2*x*S1*np.sqrt(2*V)+np.sqrt(3)/2*x*x*V
    k2 = k/2*(P+abs(L2)*m*m)
    k4 = k*(abs(L2)*m*m*np.sqrt(T)/2+2/3*((m+x)*b8+3**.25*x*x*np.sqrt(V)))
    l4 = abs(L2)*(y+8**.25*S2*np.sqrt(T))
    K = 2*y*k2+2*8**.25*S2*k4+2*l4*k*m*m+k*k*m**4
    return R,K

def measure(prefix, tail, bridge):
    h = WINDOW
    psi0 = np.zeros_like(B.real)
    x,y,ell,chi = simulate(A,B,B,psi0,H-h,prefix)
    bx,by = x,y*np.exp(-1j*chi)
    Vbr, K = constants(bx,by)
    valid = Vbr > 4*K*K*h
    lower = np.where(valid,h**3*(Vbr-2*K*np.sqrt(h*Vbr)),0.)
    _,end,local,_ = simulate(x,y,y,chi,h,tail)
    # Linear comparator run over all of [0,H].
    dt = h/len(tail)
    for z in tail:
        w2 = S2*(z[:,2]+1j*z[:,3])[:,None]
        ell = ell+.5*dt*L2*(2*ell+dt*L2*ell+w2)+w2
    j1 = (bridge[:,0]+1j*bridge[:,1])[:,None]
    jb = bridge[:,4,None]*np.sqrt(V)
    q = np.where(valid,2*(by.conj()*(2*C*bx*S1*j1+1j*C*bx*bx*jb)).real,0.)
    target = abs(end)**2
    # For the covariance diagnostic only, subtract terms orthogonal to the bridge.
    # This does not change E[2YQ-Q^2]. It avoids subtracting two noisy test errors.
    diff = target-abs(local)**2-2*h*(by.conj()*C*bx*bx).real
    gain = 2*diff*q-q*q
    return np.stack([valid, lower, q, gain, target-abs(ell)**2, Vbr*valid*h**3],-1)

def run():
    g = np.random.default_rng(SEED)
    def normal(h,m):
        return g.standard_normal((m,BATCH,5))*np.sqrt(h/m)
    def coarse(a):
        return a.reshape(-1,2,BATCH,5).sum(1)
    grids = {'fine':[], 'coarse':[]}
    for _ in range(N//BATCH):
        p = normal(H-WINDOW,512)
        w = normal(WINDOW,128)
        m = len(w)
        lam = WINDOW*(.5-(np.arange(m)+.5)/m)
        bridge = (w*lam[:,None,None]).sum(0)
        bridge += g.standard_normal((BATCH,5))*WINDOW**1.5/(np.sqrt(12)*m)
        grids['fine'].append(measure(p,w,bridge))
        grids['coarse'].append(measure(coarse(p),coarse(w),bridge))
    out = dict(seed=SEED,paths=N,H=H,window=WINDOW,parameters=DATA,T=T)
    for key, chunks in grids.items():
        out[key] = {}
        data = np.concatenate(chunks)
        assert data.shape==(N,len(CASES),6) and np.isfinite(data).all()
        for j,(case,rho,psi) in enumerate(CASES):
            valid,lb,q,gain,err,lead = data[:,j].T
            var0 = np.var(err,ddof=1)
            se = np.std(gain,ddof=1)/np.sqrt(N)
            out[key][case] = dict(rho=rho,psi=psi,pass_rate=valid.mean(),
                avg_bound_at_discrete_states=lb.mean(),gain=gain.mean(),gain_se=se,
                gain_over_linear_variance=gain.mean()/var0,linear_variance=var0,
                leading_variance=lead.mean(),q_mean_z=q.mean()/q.std(ddof=1)*np.sqrt(N),
                q_squared=np.mean(q*q))
            print(key,case,'pass %.4f bound %.3g gain %.3g se %.3g relative %.3g' %
                  (valid.mean(),lb.mean(),gain.mean(),se,gain.mean()/var0))
    (OUT/'terminal_check.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':
    run()
