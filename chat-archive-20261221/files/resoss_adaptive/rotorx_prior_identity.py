"""A common random velocity increment is exactly a heat flow of the prior."""
from rotorx_prior_data import *
from rotorx_prior import UNIFORM,CENTERS,WIDTH,weights_matrix
@lru_cache(None)
def second(step,N):
    w=step*WIDTH
    d=angle(2.*np.pi*np.arange(N)[None,:]/N-step*CENTERS[:,None])
    u=[];v=[]
    for j in (-1,0,1):
        x=(d+2.*np.pi*j)/w
        a=np.exp(-.5*x**2)
        u.append(a);v.append(a*(x**2-1.)/w**2)
    dd=sum(v)/sum(u).mean(axis=1,keepdims=True)
    p=(1.-UNIFORM)*weights_matrix()@dd
    assert np.max(abs(p.mean(axis=1)))<1.e-8
    return p
def heat(hist,ref,m,gap,step,fold,N=8192,h=.08):
    t=H-1+gap
    x=unit_energy(np.column_stack([hist[:,:,0],ref]))
    y=unit_energy(hist[:,:,1])
    omega=2.*np.pi*np.arange(N)/N
    j=(m*np.arange(N))%N
    px=np.fft.fft(x[:,:H],n=N)+x[:,[-1]]*char(-omega*t)
    py=np.fft.fft(y,n=N)[:,j]
    lx=-(H+1)*np.log(H+1+h-abs(px)**2)
    ly=-H*np.log(H+h-abs(py)**2)
    logprior=bank(step,N)[fold]
    weight=softmax(lx+ly+logprior,axis=1)
    pred=py*char(omega*m*t)*angular(abs(py)**2)
    mean=np.sum(weight*pred,axis=1)
    heat_score=second(step,N)[fold]*np.exp(-logprior)/(2.*t)
    tangent=np.sum(weight*(pred-mean[:,None])*heat_score,axis=1)
    return mean,tangent
def verify():
    rows=[]
    for tag in ('rotor','d05','d10','d15','d20','d25','d30','tail','far'):
        step=rate.DURATION.get(tag,.2)
        for m in (2,3,4):
            d,fold=active_rows(tag,m)
            z=get(tag,m)
            pred=combine(z,'speed',m)
            for j,gap in enumerate(rate.GRIDS[tag]):
                sel=np.arange(11*j+3,len(fold),139)
                hist,ref=observations(tag,m,j,d)
                f,v=heat(hist[sel],ref[sel],m,gap,step,fold[sel])
                e1=abs(f-z['base'][sel,j]);e2=abs(v-pred[sel,j])
                rows.append(dict(tag=tag,m=m,j=j,gap=gap,n=len(sel),base=e1.max(),
                                 residual=e2.max(),value=abs(v).mean(),largest=abs(v).max()))
    worst=max(r['residual']for r in rows)
    print('heat identity',sum(r['n']for r in rows),'max difference',worst,flush=True)
    if worst>1.e-4:raise ArithmeticError(worst)
    write('prior_identity',rows)
if __name__=='__main__':verify()
