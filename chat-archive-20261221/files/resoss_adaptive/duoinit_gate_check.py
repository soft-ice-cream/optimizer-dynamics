"""High-order integration and deterministic reconstruction of the compact gate."""
from common import np,time,save,sys
import duoinit_core as dc
import duoinit_gate as fast
import duo_precision as slow
from duo_moments import correct,grid,fields,poly,powers
from duo_obs import teacher
def sup(x):return float(abs(x).max())
def compare(law,M,t,scores,degree):
    B,T=fast.gate(law,M,degree)
    C,U=slow.gate(law,M,degree)
    V,R=slow.gate(law,M,degree,scale=2.)
    D,S=fast.gate(law,M,degree,scale=2.)
    a,b,c,d=[correct(t,scores,r,degree)for r in (B,C,V,D)]
    return dict(order_max=slow.order(law['s'],law['H']).max(),fast_ref=sup(a-c),slow_ref=sup(b-c),
                fast_refined=sup(a-d),refined_pair=sup(d-c),B_ref=sup(B-V),B_base=sup(C-V),
                Bmax=sup(V),mean=sup(T-R),mean_base=sup(U-R),mean_ref=sup(S-R),rms=np.mean((a-c)**2)**.5)
def reconstruction(degree,s):
    # Check all precomputed Gram monomials on Dirac measures. At each point,
    # trace(DU_i DU_j) and U_i.grad P_j are independent of the density.
    z=np.random.default_rng(s).uniform(-.96,.96,(64,2))
    coeff,upper,ids,_=fast.matrices(degree)
    x=np.polynomial.legendre.legvander(z,2*degree+2)
    v=x[:,0,ids[0]]*x[:,1,ids[1]]
    a,b,c,d,r=np.split(v@coeff,len(upper[0])*np.arange(1,5),axis=1)
    P,U,V=fields(z,degree)
    h=1.e-4
    def derivative(k):
        u=np.zeros_like(z)
        u[:,k]=h
        g=[fields(z+j*u,degree)for j in (2,1,-1,-2)]
        return [(-x+8*y-8*a+b)/(12*h)for x,y,a,b in zip(*g)]
    px,ux,vx=derivative(0)
    py,uy,vy=derivative(1)
    i,j=upper
    check_a=ux[:,i]*ux[:,j]+vy[:,i]*vy[:,j]+uy[:,i]*vx[:,j]+vx[:,i]*uy[:,j]
    check_r=U[:,:,None]*px[:,None,:5]+V[:,:,None]*py[:,None,:5]
    return max(sup(a-check_a),sup(b-U[:,i]*U[:,j]),sup(c-U[:,i]*V[:,j]-U[:,j]*V[:,i]),
               sup(d-V[:,i]*V[:,j]),sup(r-check_r.reshape(len(z),-1)))
def run():
    out=[]
    for degree in range(2,7):
        e=reconstruction(degree,2430000000+degree)
        assert e<1.e-8,(degree,e)
        print('order',degree,'pointwise interpolation check',e)
        out.append(dict(degree=degree,pointwise=e))
    save('duoinit_gate_basis',out)
    results=[]
    for i,tau in enumerate((.0025,.03,.12,.72)):
        for m in (1,2,3):
            s=2430010000+1000*i+100*m
            data=dc.draws(256,12,m,s,tau)
            t=np.random.default_rng(s+1).uniform(-.8,.8,(256,2))
            y,e=dc.labels(data,m,t,tau)
            law=dc.static_law(data,m,y,tau)
            prev=teacher(data,m,y,tau)
            for kind,L in [('H',law),('M',law),('teacher',prev)]:
                for degree in ([2,3,4,5,6] if (kind=='H' and m==3 and i==3)else [4]):
                    M=L['H'if kind=='H'else 'M']
                    r=compare(L,M,t,e['minimum'if kind=='teacher'else 'reduced'],degree)
                    results.append(dict(i=i,m=m,tau=tau,seed=s,n=len(t),degree=degree,kind=kind,**r))
                    print(m,tau,kind,degree,'error',r['fast_ref'],r['slow_ref'],r['refined_pair'],flush=True)
    save('duoinit_gate_check',results)
    print('max degree four errors',{k:max(r[k]for r in results if r['degree']==4)for k in list(results[0])[7:]})
def stress():
    g=np.random.default_rng(2430100000)
    out=[]
    for size in (1.,10.,50.,200.,500.,1000.):
        n=12
        u=g.normal(size=(n,2,2))
        H=size*u@u.swapaxes(1,2)
        H/=np.linalg.eigvalsh(H)[:,1,None,None]/size
        u=g.normal(size=(n,2,2))
        M=H+size*u@u.swapaxes(1,2)*.1
        s=size*g.uniform(-1.25,1.25,(n,2))
        L=dict(s=s,H=H)
        t=g.uniform(-.8,.8,(n,2))
        for kind in ('prior','mode'):
            if kind=='mode':
                mu=fast.gate(L,H)[1]
                t=.8*mu[:,:2]
            score=s-np.einsum('nij,nj->ni',H,t)
            r=compare(L,M,t,score,4)
            print(size,kind,r['fast_ref'],r['slow_ref'],r['refined_pair'],r['Bmax'],flush=True)
            out.append(dict(size=size,kind=kind,**r))
    save('duoinit_gate_stress',out)
if __name__=='__main__':{'run':run,'stress':stress}[sys.argv[1]]()
