"""Numerical sensitivity only. Continuous circular residuals, unchanged developer-set checkpoints."""
from probe import ROOT,GRID,np,torch,PhaseMemory,load_development,input_arrays,weights,forward
from features import encode,pair,complex_of,unit,LENGTH,HYP,target
from coordinates import canonical,rotated
from train import names,SEEDS
from pathlib import Path
import json
def smooth_bank(p,t):
    """Use circular increments. A vanishing lag moment smoothly removes drift information."""
    last=p[:,-1]
    phase=[p[:,-l:].mean(1) for l in (1,3,LENGTH)]
    velocity=[np.ones(len(p),complex) for _ in phase]
    statistics=[]
    for l in (2,4,LENGTH):
        a=p[:,-l:]
        d=(a[:,1:]*a[:,:-1].conj()).mean(1)
        r=abs(d)**2/(abs(d)**2+1.e-6)
        v0=np.where(abs(d)==0,1.,unit(d))
        phase.append(r*last);velocity.append(v0)
        res=a.mean(1)*last.conj()
        statistics.extend([res.real,res.imag,abs(res),d.real,d.imag,abs(d)])
        if l>2:
            u=np.arange(1-l,1)
            tc=u-u.mean()
            vel=v0.copy()
            for _ in range(2):
                align=a*vel[:,None]**(-u[None])
                correction=(align*align.mean(1,keepdims=True).conj()).imag
                change=(correction@tc)/(tc@tc)
                vel=vel*np.exp(1j*change)
            b=(a*vel[:,None]**(-u[None])).mean(1)
            aln=r*b*last.conj()
            phase+=[r*last,r*b];velocity+=[vel,vel]
            statistics.extend([aln.real,aln.imag,abs(aln),r*vel.real,r*vel.imag,
                               r*(vel*v0.conj()).imag])
    return np.stack(phase,1)[:,None,:]*np.stack(velocity,1)[:,None,:]**np.array(t)[None,:,None],np.stack(statistics,1)
def make(past,visible,k=2,gaps=GRID,shared=False):
    p,x,undo=canonical(np.asarray(past,complex),np.asarray(visible,complex),k,gaps,'shared' if shared else 'original')
    p=p.copy();x=x.copy()
    p[p==0]=0j;x[x==0]=0j
    d=encode(p,x,gaps,k)
    u,v=unit(p).transpose(2,0,1);ref=unit(x)
    a,y,t=u,v,v*u.conj()**k
    ze,ge=smooth_bank(y,gaps)
    zt,gt=smooth_bank(t,gaps)
    zu,gu=smooth_bank(a,gaps)
    d['hist']=np.column_stack([ge,gt,gu,d['env']]).astype('f')
    d['cand']=pair(np.concatenate((ze,zt*ref[:,:,None]**k),2)).astype('f')
    d['mom_cand']=pair(np.stack((ze,zu**k,zt),axis=2)).astype('f')
    e=ref[:,:,None]*zu[:,:,[0,4,8]].conj()
    d['evidence']=np.concatenate((d['evidence'][...,:1],pair(e).reshape(*x.shape,-1),
                                      pair(e**k).reshape(*x.shape,-1)),axis=-1).astype('f')
    if shared:
        anchor=(abs(a[:,1:]*a[:,:-1])>.5).any(1)
        undo=undo*anchor[:,None]
    return d,undo
def evaluate(model,h,x,k=2,gaps=GRID):
    if model.net.kind not in ('proj','blend','selection'):raise ValueError('unsupported model type')
    d,r=make(h,x,k,gaps,shared=model.frame=='shared')
    inp={key:torch.from_numpy(np.ascontiguousarray(d[key])).to(model.device) for key in names(model.net.kind)}
    return forward(model.net,(inp,r))
def run():
    ds=load_development()
    hist,ref=input_arrays(ds)
    truth=complex_of(target(ds))
    wt=weights(ds['ids'],ds['note'])
    def risk(p):return float(np.average((abs(p-truth)**2).mean(1),weights=wt))
    eps=np.asarray([1.e-14,1.e-12,1.e-9,1.e-6,1.e-4,1.e-3])
    h=np.ones((len(eps),12,2),complex)
    h[:,-1,1]=-np.exp(1j*eps)
    x=np.ones((len(eps),len(GRID)),complex)
    results={}
    for name in ['proj','shared_proj','blend','selection']:
        rows=[]
        for s in SEEDS:
            model=PhaseMemory(name,s)
            a=abs(model(h,x)-model(h.conj(),x)).max(1)
            b=abs(evaluate(model,h,x)-evaluate(model,h.conj(),x)).max(1)
            primary=model(hist,ref)
            new=evaluate(model,hist,ref)
            alt=hist.copy();alt[alt==0]=complex(-0.,-0.)
            signed=float(abs(evaluate(model,alt,ref)-new).max())
            one=evaluate(model,hist[:50],ref[:50,2:3],gaps=(4,))
            sep=float(abs(one-new[:50,2:3]).max())
            row=dict(seed=s,branch_before=a.tolist(),branch_after=b.tolist(),dev_before=risk(primary),
                     dev_after=risk(new),signed_zero=signed,one_query=sep)
            if model.frame=='shared':
                ra,rb,rc=rotated(hist,ref,np.random.default_rng(920741).uniform(-np.pi,np.pi,len(hist)))
                row['rotated_error']=float(abs(evaluate(model,ra,rb)-new*rc).max())
            assert signed==0 and sep<2.e-5 and b[3]<.001 and np.isfinite(new).all()
            rows.append(row)
        results[name]=dict(rows=rows,dev_before=float(np.mean([r['dev_before'] for r in rows])),
            dev_after=float(np.mean([r['dev_after'] for r in rows])))
        print(name,results[name]['dev_before'],results[name]['dev_after'],rows[0]['branch_before'][3],rows[0]['branch_after'][3])
    (Path(__file__).parent/'sensitivity.json').write_text(json.dumps(dict(eps=eps.tolist(),data=results),indent=2))
if __name__=='__main__':run()
