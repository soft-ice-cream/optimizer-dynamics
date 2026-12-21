"""Exact frozen quadratic future with uniform minibatches. Parameter eigenbasis, full matrices."""
from spectrum import *
from probe import torch,DEV,ten
def sim(Q,l,e,b=MOM,T=L):
    n,c,p=Q.shape
    H=torch.diag(l)
    X=H.clone();Y=H*0;Z=H*0
    xd=l.clone();yd=l*0;zd=l*0
    flat=Q.reshape(-1,p)
    for _ in range(T-1):
        N=X+Y
        M=N+Y.T+Z
        # Q_i^T Q_i is the sample Gauss-Newton matrix in the eigenbasis.
        # Compute E[H_i M H_i] without materialising n p-by-p matrices.
        block=(flat@M).view(n,c,p)@Q.transpose(1,2)
        s=flat.T@(block@Q).reshape(-1,p)/n
        mean=l[:,None]*M*l
        R=N*l
        X=H+X-e*(R+R.T)+e**2*(mean+(s-mean)/B)
        X=(X+X.T)*.5
        Y=b*(N-e*l[:,None]*M)
        Z=b*b*M
        # Companion ablation: drop inter-mode covariance after each update.
        md=xd+2*yd+zd
        second=(Q*md)@Q.transpose(1,2)
        diag=(Q*(second@Q)).sum((0,1))/n
        mdh=md*l*l
        aux=xd+yd
        xd=l+xd-2*e*aux*l+e**2*(mdh+(diag-mdh)/B)
        yd=b*(aux-e*l*md)
        zd=b*b*md
    return (X+Y+Y.T+Z)/T,(xd+2*yd+zd)/T
def run():
    tic=time.perf_counter();rows=[]
    print(DEV)
    for item in load('spectrum'):
        task,r,t=[int(item[k])for k in ('task','r','t')]
        key=f'{task}_{r}_{t}.npz';e=float(item['eta'])
        with np.load(OUT/('probe_'+key))as a,np.load(OUT/('s_'+key))as state:
            x,y=a['x'],a['y']
            n=len(x)
            def dbl(q):return ten(q,torch.float64)
            X,Y,U,V=[dbl(q)for q in (x,y,state['U'],state['V'])]
            feat=(X@U).tanh()
            logits=feat@V[:-1]+V[-1]
            pred=logits.softmax(1)if task==0 else logits.sigmoid()if task==1 else logits
            c=Y.shape[1]
            A=(1.-feat.square())[:,None,:]*V[:-1].T[None]
            qfeat=torch.cat([feat,torch.ones_like(X[:,:1])],1)
            J=torch.cat([(X[:,None,:,None]*A[:,:,None,:]).reshape(n,c,-1),
                  (qfeat[:,None,:,None]*torch.eye(c,dtype=X.dtype,device=X.device)[None,:,None,:]).reshape(n,c,-1)],2)
            C=((pred-Y)[:,None,:]@J).squeeze(1)
            if task==0:Q=pred.sqrt()[:,:,None]*(J-pred[:,None,:]@J)
            elif task==1:Q=(pred*(1.-pred)).sqrt()[:,:,None]*J
            else:Q=J
            del J
            Q=Q.reshape(n*c,-1)
            LAM,W=torch.linalg.eigh(Q.T@Q/n)
            LAM=LAM.clamp_min(0.)
            l=LAM.cpu().numpy()
            p=len(l)
            h=(C@W).cpu().numpy()
            proj=(Q@W).reshape(n,c,p)
            del Q,W
            M,md=sim(proj,LAM,e)
            M=M.cpu().numpy();md=md.cpu().numpy()
            assert np.isfinite(M).all() and np.isfinite(md).all()
            q=np.einsum('nd,nd->n',np.einsum('nd,de->ne',h,M),h)
            assert q.min()>-1.e-8
            d=np.sqrt(q.clip(0))
            diag=np.sqrt(((h*h)*md).sum(1).clip(0))
            full=np.sqrt(((h*h)*(l*response(l,e))).sum(1).clip(0))
            assert np.allclose(prob(full),a['winFull'],atol=1e-8)
            probes=dict(uniform=a['uniform'],norm=a['norm'],full=a['winFull'],
                        diag=prob(diag),random=prob(d))
            np.savez(OUT/('random_'+key),**probes)
        off=M-np.diag(np.diag(M))
        roots=abs(1+MOM-e*l)<2*np.sqrt(MOM)
        rot=np.logical_and(roots[:,None],roots[None,:])
        scale=(M*M).sum()
        osc=(off[rot]**2).sum()
        phi=np.arccos(np.clip((1+MOM-e*l)/(2*np.sqrt(MOM)),-1,1))
        # Descriptive scale: one radian or less of relative phase over the 16-step window.
        near=rot & ((np.abs(phi-phi[:,None])*L)<=1.)
        row=dict(task=task,r=r,t=t,eta=e,offdiag=(off*off).sum()/scale,
             rot_cross=osc/scale,slow_cross=(off[near]**2).sum()/scale,
             numrot=roots.sum(),meanabs=np.mean(abs(M)),base=np.einsum('i,ij,j->',h.mean(0),M,h.mean(0)))
        def chi(v):return np.sum((prob(d,0)-v)**2/np.maximum(v,1.e-180))
        for name,v in probes.items():
            row[name]=e**2/(2*B)*((d*d/v).sum()/n**2-row['base'])
        row.update(chi_norm=chi(prob(np.linalg.norm(h,axis=1),0)),chi_full=chi(prob(full,0)),chi_diag=chi(prob(diag,0)),
                   ideal=e**2/(2*B)*(d.mean()**2-row['base']))
        assert row['ideal']<=min(row[k]for k in probes)+1.e-10
        rows.append(row)
        print(key,round(time.perf_counter()-tic,2),flush=True)
    save('random_cov',rows)
if __name__=='__main__':run()
