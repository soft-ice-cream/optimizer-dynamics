"""Post-hoc decomposition. No optimization. Reuses the previous fixed GRU and test sets."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'resoss_rederive'))
from confirm import TESTS, BLOCKS, R, N, OUT, score, design, gram_slices
from readout import flat, expit
from bridge import np, F, true_path
from cost import fast

def gradients(d,g,tape,m):
    """Per-history gradients of the four-lag MSE with all 7044 tied parameters."""
    steps,layers,b=tape
    A,B,C=m.transpose(2,0,1)
    err=np.stack([d+g*A-B,g+d*A.conj()-C],-1)
    u=.5*np.stack([err.real,err.imag],-1)
    n=len(d)
    y=layers[-1][2].reshape(n,4,2,2)
    norm=1+(y*y).sum(-1,keepdims=True)
    v=((u-y*(y*u).sum(-1,keepdims=True)/norm)/np.sqrt(norm)).reshape(n,4,4)
    J=[]
    for i,(x,w,pre) in enumerate(reversed(layers)):
        if i:
            sig=expit(pre)
            v*=sig*(1+(1-sig)*pre)
        J.extend([(v.swapaxes(-1,-2)@x).reshape(n,-1),v.sum(1)])
        v=v@w
    v=v[:,:,:32].sum(1)
    ins=[];rec=[]
    for x,h,r,z,u,wh in reversed(steps):
        dn=v*(1-z)*(1-u*u)
        dr=dn*wh*r*(1-r)
        dz=v*(h-u)*z*(1-z)
        ins.append(np.concatenate([dr,dz,dn],-1))
        rec.append(np.concatenate([dr,dz,dn*r],-1))
        v=v*z+rec[-1]@b
    for j,seq in enumerate((ins,rec)):
        vecs=np.stack(seq,1)
        xx=np.stack([step[j] for step in reversed(steps)],axis=1)
        J.extend([(vecs.swapaxes(-1,-2)@xx).reshape(n,-1),vecs.sum(1)])
    result=np.concatenate(J,-1)
    assert result.shape==(n,7044)
    return result

def diagnostics(stress):
    test=design(8192,TESTS[stress],bool(stress),True)
    w=[];v=[];grads=[]
    for i in range(BLOCKS):
        with np.load(OUT/('block_%d_%02d.npz'%(stress,i))) as f:
            w.append([f[m+'_w'] for m in ('step','anti')])
            v.append([f[m+'_g'].mean() for m in ('step','anti')])
        seed=(8255300 if stress else 8251300)+100*i
        p,d,g,_,anchor,tape=design(N,seed,bool(stress))
        # One new independent future per history estimates the TOTAL baseline gradient variance.
        fresh=9125900+200*stress+i
        rb=F(true_path(p,fresh,.06),p['sigma'][:,None])
        m=(rb+fast(p,fresh,False))*anchor
        j=gradients(d,g,tape,m)
        if i==0:
            # Exact consistency with the previously validated full 24-column Gram.
            M=m.copy()
            M[:,:,1]-=d;M[:,:,2]-=g
            q=flat(M);H=gram_slices(d,g,tape)
            norm=np.einsum('bi,bij,bj->b',q,H,q)
            np.testing.assert_allclose(norm,(j*j).sum(1),rtol=1e-10,atol=1e-11)
        grads.append(j)
    w=np.array(w);v=np.array(v)
    norm=np.array([[score(x,test)[1] for x in block] for block in w])
    total_grad=np.concatenate(grads).var(axis=0,ddof=1).sum()
    def calc(a,b,total):
        return dict(within_step=a,within_anti=b,between=total-a,total_step=total,
            share_step=a/total,conditional_gain=1-b/a,overall_gain=(a-b)/total,
            max_relative_overhead=(a-b)/(total-a+b))
    def predict(ids):
        within=norm[ids].mean(0)
        between=score(w[ids,0].mean(1),test)[1]-within[0]/R
        return calc(*within,between+within[0])
    allids=np.arange(BLOCKS)
    est=predict(allids)
    leave=[predict(np.delete(allids,i))['overall_gain'] for i in allids]
    return dict(readout=est,readout_omit_one_range=[min(leave),max(leave)],
        gradient=calc(*v.mean(0),total_grad))
if __name__=='__main__':
    results={s:diagnostics(i) for i,s in enumerate(['standard','stress'])}
    print(json.dumps(results,indent=2))
    (HERE/'decomposition.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
