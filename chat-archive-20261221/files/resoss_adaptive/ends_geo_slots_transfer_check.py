"""Dense finite-difference audit of the two-branch derivative features."""
from common import np,save
from scipy.special import logsumexp
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from mixture_limit import D0,V0
from ends_audit_local import frame
import ends_geo_slots_transfer as transfer

def dense(args,x,m,common,v):
    z,h,r,trend,w=args[:5]
    r=x['r']
    gamma=.5*D0/r-.1375*r+.05*v[5:]
    a=x['s']*np.exp(v[:2])
    d=D0*np.exp(v[2:4])
    vel=V0*np.exp(v[4])
    g=r*np.array([[1.,m]])
    c=vel*g[:,:,None]*g[:,None,:]
    if not common:c=c*np.eye(2)[None]
    C=np.zeros((len(z),len(w),4,4))
    C[:,:,[0,1,2,3],[0,1,2,3]]=np.tile(a[:,None,:]+d[None,None,:]*w[None,:,None],2)
    C[:,:,2:,2:]+=w[None,:,None,None]*c[:,None]
    Z=np.concatenate([z.real-trend[None,:,None]*gamma[:,None],z.imag],axis=-1)
    H=np.concatenate([h.real,h.imag],axis=-1)
    W=np.linalg.inv(C)
    inner=lambda U,V:np.einsum('nji,njik,njk->n',U,W,V,optimize=True)
    log0=-.5*(np.linalg.slogdet(C)[1].sum(1)+inner(Z,Z))
    ll=np.column_stack([-.5*inner(Z+sign*H,Z+sign*H)for sign in (-1.,1.)])
    logp=logsumexp(ll,axis=1)-np.log(2.)-.5*np.linalg.slogdet(C)[1].sum(1)
    return logp,log0,Z,C,W

def case(i,design,n=8):
    m,K,c=design;tau=c/K
    seed=3012000000+100*i
    g=np.random.default_rng(seed+1)
    y=simulate(draws(n,K,m,seed),m,AMP*g.choice([-1.,1.],size=n),tau)[0]
    args=frame(y,m,tau)
    raw=transfer.features(args,m,'flat')
    x=transfer.features(args,m,'fish')
    f=x['features'];q=raw['features']
    vals=dict(i=i,m=m,K=K,c=c,seed=seed,n=n)
    h=1.e-5
    shifted=transfer.features(frame(y*np.array([1.,-1.]),m,tau),m,'fish')
    vals['symmetry']=np.max(abs(shifted['features']-f))
    s=np.zeros((n,2));z=np.zeros((n,2))
    for common in (0,1):
        s[:,common],z[:,common],Z,C,W=dense(args,x,m,common,np.zeros(7))
        scores=[];info=[]
        for direction in np.eye(7):
            a,_,U,A,_=dense(args,x,m,common,h*direction)
            b,_,V,B,_=dense(args,x,m,common,-h*direction)
            scores.append((a-b)/(2.*h))
            T=(A-B)/(2.*h)
            E=(U-V)/(2.*h)
            G=W@T
            first=np.einsum('nji,njik,njk->n',E,W,E,optimize=True)
            second=.5*(G*np.swapaxes(G,-1,-2)).sum((1,2,3))
            info.append(first+second)
        g=np.column_stack(scores);u=np.column_stack(info)
        j=16+14*common
        err=lambda a,b:np.max(abs(a-b)/(1.+abs(a)))
        vals['score'+str(common)]=err(g,q[:,j:j+14:2])
        vals['info'+str(common)]=err(np.log1p(u),f[:,j+1:j+14:2])
        vals['scale'+str(common)]=err(g/np.sqrt(1.+u),f[:,j:j+14:2])
    vals['odds']=np.max(abs(f[:,49]-np.clip(s[:,1]-s[:,0],-20.,20.)))
    vals['null']=np.max(abs(f[:,48]-np.clip(z[:,1]-z[:,0],-20.,20.)))
    assert max(list(vals.values())[6:])<1.e-6,vals
    return vals

def run():
    from ends_geo_slots_transfer_study import BASE,HELD
    rows=[case(i,d)for i,d in enumerate(BASE+HELD)]
    save('ends_geo_slots_transfer_check',rows)
    print({k:max(v[k]for v in rows)for k in list(rows[0])[6:]})

if __name__=='__main__':run()
