"""Separate paired Monte Carlo, exact Gaussian quadrature and fresh conditional resampling.
Runs after crossdyn_gradient.py. It does not rebuild or replace the original estimates.
"""
from crossdyn_gradient import *

def check():
    rows=[]
    for law in ('duffing','mixed'):
        raw=[r for r in table('crossdyn_gradient') if r['law']==law and r['pivot']=='clock']
        for u in range(REPS):
            d=load(path(CACHE,law,u))
            tr=select(d['train'],N)
            q=tr['conditioning']
            D,G=ca.conditional_basis(q[:,:2],q[:,1:].T[:2].max(0),order=6)
            t,w=grid(64)
            a,b=tr['chart'].T
            prob=softmax(w+t*(a[:,None]-.5*t*b[:,None]),axis=1)
            m=prob@ca.polynomials(t,6)[1]
            B=(D@np.linalg.solve(G,m[...,None]))[:,:2,0]
            residual=softmax(tr['base'].astype(float),axis=1)@leg(grid(48)[0])-ca.integrated(tr,'reduced')
            amp=[]
            for j in range(0,N,256):
                src=draws(256,int(d['seed'])+j//256)
                v=directions(tr['obs'][j:j+256],src,law)[...,0]
                x=SIGMA_DET*np.sqrt(TAU/(K*S))/src[5]
                amp.append(S*v.sum(1)*x/np.sqrt(1.+K*S*x*x))
            z=B*np.concatenate(amp)[:,None]
            sq=lambda x:np.sum(x*x,axis=-1)
            pred=sq(z)
            gh2=.5*(sq(residual-z)+sq(residual+z))-sq(residual)
            # Conditional variability of one draw, for the original mean difference.
            var=2.*pred**2+4.*np.sum(z*residual,axis=1)**2
            seed_sim=1847000000+10000*list(LAW).index(law)+u
            norm=np.random.default_rng(seed_sim).normal(size=(N,128))
            alt=(sq(residual[:,None,:]+norm[:,:,None]*z[:,None,:])-sq(residual)[:,None]).mean()
            if abs(pred.mean()-float(raw[u]['predicted']))>1.e-10 or np.max(abs(pred-gh2))>1.e-10:
                raise ArithmeticError('Conditional covariance discrepancy')
            rows.append(dict(law=law,u=u,sim_seed=seed_sim,expected=pred.mean(),real=float(raw[u]['observed']),
                             gh2_error=np.max(abs(pred-gh2)),conditional_variance=var.sum()/N**2,
                             new_mean=alt,new_gap=alt-pred.mean()))
    save('crossdyn_gradient_conditional',rows)
    for law in ('duffing','mixed'):
        a=[r for r in rows if r['law']==law]
        se=np.sqrt(sum(r['conditional_variance']for r in a))/REPS
        gap=np.mean([r['real']-r['expected']for r in a])
        new=np.mean([r['new_gap']for r in a])
        err=max(r['gh2_error'] for r in a)
        print(law,'original conditional z',gap/se,'new gap',new,'new z',new*np.sqrt(128.)/se,
              'GH2 max',err,flush=True)
if __name__=='__main__':check()
