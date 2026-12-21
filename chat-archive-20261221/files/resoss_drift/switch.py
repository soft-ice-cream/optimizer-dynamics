"""Wisconsin. All 16 switches between RR and IID in four ten-epoch blocks.
Pair by checkpoint, path and block. Pure protocols also scored on a fixed validation grid."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'resoss_epoch'))
from common import (torch,ten,step,data,np,csv,time,evalset,unpack,fwd,batches,OUT as OLD)
from torch.nn.functional import logsigmoid
from math import comb
OUT=Path(__file__).resolve().parent/'out'
P=512
M=21
PERIOD=10
def write(name,rows):
    with (OUT/f'{name}.csv').open('w',encoding='utf-8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def risks(w,x,y,paths):
    # Binary cross entropy evaluated from log p(true class), path-mean predictions.
    out=[]
    for u in w.split(1024):
        _,z=fwd(x[None],*unpack(u.double(),x.size(-1)))
        out.append(logsigmoid((2*y-1)*z).squeeze(-1))
    lp=torch.cat(out).reshape(-1,paths,len(x))
    L=-lp.mean((1,2))
    mixture=np.log(paths)-lp.logsumexp(1).mean(1)
    return torch.stack((L,mixture,L-mixture),1).cpu().numpy()
def run(r):
    x,y,xt,yt,xv,yv=data(1,r,('x','y','xt','yt','xv','yv'))
    xt,yt,xv,yv=(i.double() for i in (xt,yt,xv,yv))
    with np.load(OLD/f'branch_1_{r}.npz')as d:
        w=ten(d['w0']).expand(P,-1)
        v=ten(d['v0']).expand(P,-1)
    before=risks(w,xt,yt,P)[0]
    early=[]
    def record(ep):
        ycheck=w.view(-1,P,w.shape[-1])
        final=torch.cat([ycheck[0],ycheck[-1]])
        va=risks(final,xv,yv,P)
        ts=risks(final,xt,yt,P)
        for i,mode in enumerate(('iid','rr')):
            early.append(dict(r=r,mode=mode,epoch=ep,val=va[i,0],risk=ts[i,0],mix=ts[i,1],gap=ts[i,2]))
    record(8)
    for block in range(4):
        # Each new bit is high. Bit zero represents the first block.
        n=2**block
        w=w.repeat(2,1);v=v.repeat(2,1)
        seed=3920000+r*100+block*10
        rr=batches(len(x),PERIOD,P,'rr',seed)
        ii=batches(len(x),PERIOD,P,'iid',seed+1)
        # An independent uniform first batch in both arms, shared across the pair.
        ii[:,0]=rr[:,0]
        ids=ten(np.stack([ii,rr],2).reshape(PERIOD*M,2,P,16),torch.long)
        for t,ind in enumerate(ids):
            j=ind[:,None,:,:].expand(-1,n,-1,-1).reshape(-1,16)
            w,v=step(1,x[j],y[j],w,v,.03)
            ep=8+block*10+(t+1)//M
            if (t+1)%M==0 and (ep in [9,16,32] or ep%10==8):
                record(ep)
    results=risks(w,xt,yt,P)
    assert (results[:,2]>=0).all() and np.isfinite(results).all()
    grid=[dict(r=r,mask=i,order=''.join('R' if i&(1<<b)else 'I'for b in range(4)),
               risk=row[0],mix=row[1],gap=row[2])for i,row in enumerate(results)]
    parts=[]
    for bit in range(4):
        part=sum((results[i|(1<<bit)]-results[i])/(4*comb(3,i.bit_count()))
                     for i in range(16)if not(i&(1<<bit)))
        parts.append(part)
    np.testing.assert_allclose(np.sum(parts,axis=0),results[15]-results[0],atol=2e-14)
    # Each endpoint in the pure rows is checked against the full grid.
    for mode,k in [('iid',0),('rr',15)]:
        ref=next(a for a in early if a['epoch']==48 and a['mode']==mode)
        assert abs(ref['risk']-results[k,0])<1.e-10
    values=[dict(r=r,block=bit+1,first_epoch=9+10*bit,risk=v[0],mix=v[1],gap=v[2])
            for bit,v in enumerate(parts)]
    return grid,values,early
if __name__=='__main__':
    t=time.perf_counter();all_rows=[[],[],[]]
    for r in range(420,428):
        for ls,b in zip(all_rows,run(r)):ls.extend(b)
        print('split',r,'time',round(time.perf_counter()-t,1),flush=True)
    for name,ls in zip(('switch_grid','switch_parts','switch_epochs'),all_rows):write(name,ls)
