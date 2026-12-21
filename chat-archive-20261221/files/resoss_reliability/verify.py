"""Independent checks of exact SDE discretization, conditioning, symmetry and scores."""
from physics import *
import csv,json,time
from scipy.special import expit
from scipy.linalg import cho_factor,cho_solve
from compare import proj

def batch_gain(pos,s,k):
    # Independent Van Loan discretization followed by batch Gaussian conditioning.
    w=2*np.pi*np.array([1.15,1.61])
    A=np.block([[np.zeros((2,2)),np.eye(2)],[-np.diag(w**2),-np.diag(2*DAMP*w)]])
    def one(sign):
        gain=np.sqrt(4*DAMP*w**3)
        D=np.zeros((4,4))
        D[2:,2:]=np.outer(gain,gain)*np.array([[1,.9*sign],[.9*sign,1]])
        G=expm(np.block([[A,D],[np.zeros((4,4)),-A.T]])/FS)
        F=G[:4,:4]
        Q=G[:4,4:]@F.T
        P=np.linalg.solve(np.eye(16)-np.kron(F,F),Q.ravel()).reshape(4,4)
        f0,q0,p0,*_=system(sign=sign)
        assert np.allclose(F,f0) and np.allclose(Q,q0) and np.allclose(P,p0)
        return F,Q,P
    F,Q,P=one(1)
    _,Qs,_=one(s)
    size=N+k
    # Build full covariance for all observations, no Kalman updates.
    mats=[np.array([[1,pos,0.,0.],[0.,1.,0.,0.]])[:(2 if j<N else 1)] for j in range(size)]
    L=2*N+k
    K=np.zeros((L,L))
    B=np.empty((4,0))
    col=0
    for j,C in enumerate(mats):
        if j:
            P=F@P@F.T+(Q if j<N else Qs)
            B=F@B
        end=col+len(C)
        K[col:end,:col]=C@B
        K[:col,col:end]=(C@B).T
        K[col:end,col:end]=C@P@C.T+np.diag([.18**2,.12**2][:len(C)])
        B=np.column_stack([B,P@C.T])
        col=end
    fac=cho_factor(K,lower=True)
    coeff=cho_solve(fac,B[1])
    return coeff,P[1,1]-B[1]@coeff,fac

def run():
    err=[];ve=[];lik=[]
    dr=drivers(882365,7,'nominal')
    for pos in (0.,.25,1.):
        a,r,y=observations(dr,pos)
        hist=history(a,r,pos)
        for end in (1,16,96):
            b=np.concatenate([np.stack([a[:N],r],axis=1).reshape(2*N,-1),a[N:N+end]])
            batchll=[];online=[]
            for s in [1,-1]:
                u,v,l=conditional(hist,a,pos,s)
                g,c,f=batch_gain(pos,s,end)
                err.append(np.max(np.abs(g@b-u[end-1])))
                ve.append(abs(v[end-1,0]-c))
                batchll.append(-.5*(b*cho_solve(f,b)).sum(axis=0)-np.log(np.diag(f[0])).sum())
                online.append(l[end-1])
                tail=a.copy()
                tail[N+end:]+=1.e4
                u2,_,l2=conditional(history(tail,r,pos),tail,pos,s)
                np.testing.assert_array_equal(u[:end],u2[:end])
                np.testing.assert_array_equal(l[:end],l2[:end])
            lik.append(np.max(abs((batchll[0]-batchll[1])-(online[0]-online[1]))))
    assert max(err+ve+lik)<1.e-8
    a,r,y=observations(dr,0.)
    m,P=history(a,r,0.)
    Punc=P.copy()
    Punc[::2,1::2]=Punc[1::2,::2]=0
    inherited=[]
    for pp in [P,Punc]:
        z=lambda s:conditional((m,pp),a,0.,s)
        u,v,l=z(1)
        w,d,q=z(-1)
        b,bv,_=conditional((m,pp),a,0.,update=False)
        np.testing.assert_array_equal(l,q)
        mix=(u+w)/2
        np.testing.assert_allclose(mix,z(0)[0],atol=1e-10)
        # Direct variance reduction from updating the common boundary error.
        inherited.append(dict(max_mean_gap=float(np.max(abs(mix-b))),mean_variance_gain=float((bv-z(0)[1]).mean())))
    assert inherited[0]['max_mean_gap']>.001 and inherited[1]['max_mean_gap']<1.e-10
    rows=list(csv.DictReader((OUT/'metrics.csv').open()))
    with np.load(OUT/'paired_loss.npz') as f:
        for row in rows:
            z=f[row['panel']+'_'+row['method']][POS.index(float(row['pos']))]
            np.testing.assert_allclose([z[0].mean(),z[1].mean(),z.mean()],
                       [float(row[k]) for k in ('stay','flip','mse')],rtol=1e-6)
    with np.load(OUT/'mismatch_pairs.npz') as f:
        for row in csv.DictReader((OUT/'mismatch.csv').open()):
            z=f[row['condition']+'_'+row['method']]
            pos=POS if len(z)==6 else [.1,.5]
            if row['pos']!='avg':z=z[pos.index(float(row['pos']))]
            np.testing.assert_allclose(z.mean(),float(row['mse']),rtol=1e-6)
    mc=max(float(abs(float(r['z']))) for r in csv.DictReader((OUT/'identities.csv').open()))
    assert mc<4.5
    with np.load(OUT/'transfer_losses.npz') as f:
        for row in csv.DictReader((OUT/'transfer.csv').open()):
            z=f[row['split']+'_'+row['method']]
            if row['pos']!='all':z=z[:,POS.index(float(row['pos'])):POS.index(float(row['pos']))+1]
            np.testing.assert_allclose([z.mean(),z[:,:,0].mean(),z[:,:,1].mean()],
                    [float(row[k]) for k in ('mse','stay','flip')],rtol=1e-6)
        for row in csv.DictReader((OUT/'transfer_pairs.csv').open()):
            part=row['split']
            ax=(1,2,3) if part=='test' else (0,1,2)
            a,b=[f[part+'_'+row[k]].mean(axis=ax,dtype=np.float64) for k in ('method','reference')]
            assert len(a)==int(row['units']) and (a<b).sum()==int(row['wins'])
            w=np.random.default_rng(7291).multinomial(len(a),np.full(len(a),1/len(a)),size=5000)
            lo,hi=np.percentile(100*(1-(w@a)/(w@b)),[2.5,97.5])
            np.testing.assert_allclose([100*(1-a.mean()/b.mean()),lo,hi],
                    [float(row[k]) for k in ('gain','low','high')],atol=1e-5)
    report=dict(rows=len(rows),max_abs_batch_mean_error=max(err),max_abs_variance_error=max(ve),
                max_abs_log_ratio_error=max(lik),tail_invariant=True,mc_max_abs_z=mc,
                center_correlated=inherited[0],center_independent=inherited[1])
    (OUT/'checks.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__': run()
