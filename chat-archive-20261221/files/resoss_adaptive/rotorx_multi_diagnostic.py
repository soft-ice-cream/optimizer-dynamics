"""Paired cross-transducer diagnostics using historical measurements only."""
from rotorx_report import *
from itertools import combinations,product
def histories():
    fields=[]
    for m in (2,3,4):
        d=data('rotor'+str(m))
        if m==2:
            ref=d
            fields.append(d['hist'][:,:,0])
        for name in ('ids','source','sensor','note'):
            assert np.array_equal(ref[name],d[name])
        assert np.array_equal(ref['hist'][:,:,0],d['hist'][:,:,0])
        fields.append(d['hist'][:,:,1])
    ids=ref['ids'].reshape(-1,4)
    assert np.all(ids==ids[:,[0]])
    assert np.all(ref['sensor'].reshape(-1,4)==np.arange(4))
    assert len(np.unique(ref['source']))==len(ids)
    z=np.stack(fields,axis=1).reshape(-1,4,4,H).transpose(0,2,1,3)
    assert np.min(abs(z))>0.
    return z,ids[:,0]
def transforms(z):
    a=unit(z)
    acc=a[:,:,:,2:]*a[:,:,:,1:-1].conj()**2*a[:,:,:,:-2]
    b=np.diff(np.log(abs(z)),n=2,axis=3)
    t=np.arange(1,5)[None,:,None,None]
    phase=acc.imag/t
    return phase,b,acc.real
def pairs():
    cross=[(i,j)for i,j in product(range(4),repeat=2)if i!=j]
    linked=[(i,i)for i in range(4)]
    yield 1,'same',0,0,cross
    for m in (2,3,4):
        yield m,'same',m-1,m-1,cross
        yield m,'own',0,m-1,linked
        yield m,'other',0,m-1,cross
def measure(x,y,lag):
    def cut(a,b):
        if not lag:return a,b
        left=np.concatenate([a[:,:,:-lag],a[:,:,lag:]],axis=2)
        right=np.concatenate([b[:,:,lag:],b[:,:,:-lag]],axis=2)
        return left,right
    a,b=cut(x,y);n=len(a)
    assert n==50
    same=np.mean(a*b)
    null=(n*np.mean(a.mean(0)*b.mean(0))-same)/(n-1.)
    a=a-a.mean(0,keepdims=True);b=b-b.mean(0,keepdims=True)
    c=np.mean(a*b)*n/(n-1.)
    assert abs(same-null-c)<1.e-10
    var=np.sqrt(np.mean(a*a)*np.mean(b*b))*n/(n-1.)
    return c,var,same,null
def run():
    z,ids=histories()
    phase,amp,concentration=transforms(z)
    rows=[];main=[];lagged=[];detail=[];bins=[]
    g=np.unique(ids)
    assert len(g)==24
    for name,a in [('phase',phase),('amplitude',amp)]:
        for m,config,k,l,index in pairs():
            p,q=np.array(index).T
            x=a[:,k,p];y=a[:,l,q]
            for lag in (0,1,2,3):
                stats=[]
                for group in g:
                    inside=ids==group
                    c,v,same,null=measure(x[inside],y[inside],lag)
                    c0=concentration[inside][:,k,p].mean()
                    c1=concentration[inside][:,l,q].mean()
                    stats.append((c,v,c0,c1))
                    rows.append(dict(domain=name,m=m,pair=config,lag=lag,group=group,n=inside.sum(),
                         cov=c,rho=c/v,same=same,other=null,scale=v,coherence_x=c0,coherence_y=c1))
                    if lag==0:
                        for j,(r,s)in enumerate(index):
                            c2,v2,_,_=measure(x[inside][:,[j]],y[inside][:,[j]],lag)
                            detail.append(dict(domain=name,m=m,pair=config,group=group,r=r,s=s,
                                     cov=c2,rho=c2/v2,scale=v2))
                c,v,c0,c1=np.array(stats).T
                ratio=c/v
                lo,hi=confidence(c)
                line=dict(domain=name,m=m,pair=config,lag=lag,cov=c.mean(),lo=lo,hi=hi,
                     wins=(c>0.).sum(),rho=ratio.mean(),median=np.median(ratio),pooled=c.mean()/v.mean(),
                     p=exact(c),holm='',**boot(g,c))
                lagged.append(line)
                if lag==0:main.append(line)
                for tag,sel in [('high',(c0>=.5)&(c1>=.5)),('low',(c0<.5)|(c1<.5))]:
                    if np.any(sel):
                        bins.append(dict(domain=name,m=m,pair=config,lag=lag,tag=tag,n=sel.sum(),cov=c[sel].mean(),
                                  rho=ratio[sel].mean(),median=np.median(ratio[sel]),wins=np.sum(c[sel]>0.)))
    holm(main);assert len(main)==20
    for r in main:
        print(r['domain'],r['m'],r['pair'],round(r['rho'],5),int(r['wins']),round(r['holm'],6),flush=True)
    write('multi_history',rows)
    write('multi_history_main',main)
    write('multi_history_lags',lagged)
    write('multi_history_pair',detail)
    write('multi_history_bins',bins)
if __name__=='__main__':run()
