"""Compare ordinary calibration tangents with direct centered differences."""
from rotorx_tangent import *
from scipy.special import softmax
def direct(hist,ref,m,gap,h=.08,temp=1.,N=1024):
    x=unit_energy(np.column_stack([hist[:,:,0],ref]))
    y=unit_energy(hist[:,:,1])
    t=H-1+gap
    w=2.*np.pi*np.arange(N)/N
    phase=char(-w[:,None]*np.r_[I,t])
    sx=x@phase.T
    sy=y@(phase[:,:-1]**m).T
    ell=-(H+1)*np.log(H+1+h-abs(sx)**2)-H*np.log(H+h-abs(sy)**2)
    f=sy*angular(abs(sy)**2,h)*char(m*t*w)
    return np.sum(f*softmax(temp*ell,axis=1),axis=1)
def check():
    rng=np.random.default_rng(2300830011)
    rows=[]
    for m in (2,3,4):
        hist=char(np.arange(H)[None,:,None]*np.array([1,m]))+rng.normal(size=(9,H,2))
        ref=char(rng.normal(size=9))
        hist[0]=0.;ref[0]=0.
        for gap in HORIZONS:
            calc=evaluate(hist,ref,m,gap,N=1024,limit=1.e6,methods=())
            a=1.e-5
            p=direct(hist,ref,m,gap,h=.08+a)-direct(hist,ref,m,gap,h=.08-a)
            t=direct(hist,ref,m,gap,temp=1.+a)-direct(hist,ref,m,gap,temp=1.-a)
            rows.append(dict(m=m,gap=gap,n=len(ref),
                precision=abs(calc['precision']-p/(2.*a)).max(),
                temperature=abs(calc['temperature']-t/(2.*a)).max()))
    worst=max(max(r['temperature'],r['precision'])for r in rows)
    print('worst',worst)
    if worst>1.e-6:raise ArithmeticError(worst)
    write('rate_check',rows)
if __name__=='__main__':check()
