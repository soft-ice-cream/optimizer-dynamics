"""Temporal moments seen by the five-scalar directional derivative."""
from common import np,record,save
import harmonic_alt as ha
import harmonic_alt_stein as hs

def B(u):
    return .5*np.stack((np.column_stack((-u.imag,u.real)),
                        np.column_stack((-u.real,-u.imag))),axis=1)

def stats(y):
    k=np.arange(ha.T);r=np.arange(ha.P);c=ha.C[:ha.P]
    t=y.reshape(-1,ha.T,ha.P)@np.exp(-1j*ha.W*r)
    v=t/abs(t)
    a=v*(np.cumsum(v.conj(),1)-v.conj())-k
    s=a.sum(1);w=a@k;q=(t.conj()*a).sum(1)
    left=ha.P*.5*B(s)
    slope=ha.P*.5*B(w)+(c.T@((r/ha.P)[:,None]*c))@B(s)
    power=np.column_stack((-q.imag,q.real))
    return left,slope,power

def actual(y,D):
    return (ha.C.T@D,(ha.C.T*(ha.K/ha.P))@D,2.*np.einsum('bi,bij->bj',y,D))

def rms(a):return float(np.mean(a**2)**.5)

def study():
    g=np.random.default_rng(1362300000)
    y=g.normal(size=(128,ha.N))
    a=stats(y)
    b=actual(y,hs.transport(y)-ha.CD/ha.S)
    errors=[float(np.max(abs(s-t))) for s,t in zip(a,b)]
    y0=(y@ha.FRAME)@ha.FRAME.T
    rows=[]
    frame=float(np.max(abs(actual(y0,hs.transport(y)-ha.CD/ha.S)[2]-b[2])))
    assert max(errors+[frame])<1.e-9
    k=np.arange(ha.T)
    h=np.arange(ha.T-1)
    w=(h+1.)*(ha.T-1.-h)
    phi=np.cumsum(g.normal(size=(128,ha.T)),axis=1)
    z=np.column_stack((np.ones(ha.T),k,k*k))
    basis=np.linalg.qr(z)[0]
    resid=phi-(phi@basis)@basis.T
    val=np.diff(resid,axis=1)@np.column_stack((w,w*h))
    assert abs(val).max()<1.e-9
    record('harmonic_alt_moment_check',dict(projection=errors,frame_energy=frame,
                                          chirp_weighted=abs(val).max()))
    for delta in [.1,.01,.001,.0001]:
        p=delta*phi
        y=np.cos(ha.W*ha.K[None]+np.repeat(p,ha.P,axis=1))
        A=hs.transport(y)
        for mode in ('slope','chirp'):
            R=A-hs.transport(y,variant=mode)
            t=actual(y,R)
            rows.append(dict(delta=delta,mode=mode,carrier=rms(t[0]),time=rms(t[1]),energy=rms(t[2])))
    print(rows)
    save('harmonic_alt_moment',rows)
if __name__=='__main__':study()
