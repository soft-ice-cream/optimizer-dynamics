"""Falsifiable scaling test of frozen versus exact microstep response frames."""
from common import np,save
from period_core import draws,quadrature,S
from ends_geo_pf_smooth import chart
import ends_geo_model as model
import ends_geo_pf_laplace as lap

def level(data,m,eps,kind):
    n=len(data[0]);h=chart.static(data)
    x=(data[0]-1j*data[1])/np.sqrt(2.)
    r=abs(x);phase=np.angle(x)
    resp=chart._responses(r[:,None],phase[:,None],model.carrier(m),m,eps)
    coef=quadrature(m)
    out=[]
    for i in range(n):
        X=np.empty(4);X[::2]=r[i];X[1::2]=phase[i]
        Y=np.empty(8);J=np.empty((8,5));B=np.empty((8,2,2,S))
        H=np.zeros_like(B)
        for a in range(8):
            l=(a%4)//2
            H[a,0,l]=np.sqrt(h[i,l]*h[i,l+2])*resp[i,0,0,a//4,a%4]
            u=0 if h[i,6]>.5 else l
            H[a,1,u]=h[i,5]*resp[i,0,1,a//4,a%4]
        noise=float(kind=='random')
        sign=0. if kind=='free'else (1. if i%2 else -1.)
        lap._block(X,h[i],m,eps,phase[i],phase[i],r[i],sign,False,coef,
             noise*data[7][i,0],noise*data[8][i,0],0.,0.,0.,Y,J,B)
        B[4:]-=B[:4]
        exact=B.reshape(8,-1)/np.sqrt(eps)
        ref=H.reshape(8,-1)/np.sqrt(eps)
        R=np.linalg.qr(ref.T)[0]
        Q=np.linalg.qr(exact.T)[0]
        overlap=np.linalg.norm(Q-R@(R.T@Q))**2/8.
        residue=np.linalg.norm(exact-(exact@R)@R.T)**2/np.linalg.norm(exact)**2
        diff=np.linalg.norm(exact-ref)/np.linalg.norm(ref)
        minsv=np.linalg.svd(ref,compute_uv=False)[-1]
        out.append((overlap,residue,diff,minsv))
    a=np.array(out)
    return dict(angle=a[:,0].mean(),residue=a[:,1].mean(),relative=a[:,2].mean(),
                minsv=a[:,3].min(),maxangle=a[:,0].max())

def run():
    rows=[];slopes=[]
    for m in (1,2,3):
        seed=3008699100+m
        d=draws(96,12,m,seed)
        for kind in ('free','coupled','random'):
            a=[]
            for j in range(10):
                eps=.06*2.**(-j)
                a.append(dict(m=m,seed=seed,kind=kind,eps=eps,**level(d,m,eps,kind)))
            rows.extend(a)
            slope=lambda k:np.polyfit(np.log([z['eps']for z in a[-5:]]),
                                     np.log([z[k]for z in a[-5:]]),1)[0]
            slopes.append(dict(m=m,kind=kind,angle=slope('angle'),residue=slope('residue'),
                               relative=slope('relative'),minsv=a[0]['minsv']))
            print(m,kind,*[round(slope(k),5)for k in ('angle','residue','relative')])
    save('ends_geo_pf_basis_scaling',rows)
    save('ends_geo_pf_basis_slopes',slopes)

if __name__=='__main__':run()
