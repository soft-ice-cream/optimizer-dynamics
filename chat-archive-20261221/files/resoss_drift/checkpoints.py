"""One-step replacement, momentum-adjusted tangent, and exact one-epoch suffix probes.
Run with PyTorch and NumPy; uses saved resoss_epoch states. No optimizer tuning.
"""
import sys
from pathlib import Path
BASE_DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE_DIR.parent/'resoss_epoch'))
from common import B,BETA,BASE,TASKS,OUT,ten,torch,np,step,data,unpack,fwd,batches,noise_seed
from branches import PATHS,EPOCHS
import csv,time
HERE=BASE_DIR/'out'
HERE.mkdir(exist_ok=True)
CHECK=(9,16,32,48)
D=torch.float64

def write(file,rows):
    with (HERE/f'probe_{file}.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)

def probabilities(task,x,y,w,dw=None):
    # true-class probabilities, or their directional differential
    u,v=unpack(w.double(),x.size(-1))
    h,z=fwd(x,u,v)
    if task==0:
        p=z.softmax(-1)
        target=(p*y).sum(-1)
    else:
        c=2*y-1
        target=(c*z).sigmoid().squeeze(-1)
    if dw is None:return target
    du,dv=unpack(dw.double(),x.size(-1))
    dz=((x@du)*(1-h*h))@v[:,:-1]+h@dv[:,:-1]+dv[:,None,-1,:]
    if task==0:return target*((y-p)*dz).sum(-1)
    return target*(1-target)*(c*dz).squeeze(-1)

def probe(task,r,ep,w,v,x,y,xt,yt,rr,ii,lr,recorded):
    # True RR prefix k followed by IID suffix (the first batch always shared).
    # Batch 0 is fresh and independent of the preceding epoch in both schemes.
    m=len(rr)
    keys=dict(task=TASKS[task],r=r,epoch=ep)
    returns=[];starts=[];checks=[]
    for t,(a,b) in enumerate(zip(rr,ii)):
        starts.append((w,v))
        wn,vn=step(task,x[a],y[a],w,v,lr)
        # Secondary estimate uses the other member of each independent pair.
        c=a.reshape(-1,2,B).flip(1).reshape_as(a)
        swapped=torch.cat([b,c],0)
        wf,vf=step(task,x[swapped],y[swapped],w.repeat(2,1),v.repeat(2,1),lr)
        diff=vn.repeat(2,1)-vf
        p=probabilities(task,xt,yt,torch.cat([wn,wf])).view(3,PATHS,-1).mean(1)
        tangent=probabilities(task,xt,yt,w.repeat(2,1),diff).view(2,PATHS,-1).mean(1)
        if ep==9 and t in (0,m//2) and r==420:
            ds=diff[-PATHS:].double()
            pp=probabilities(task,xt,yt,w.double()+1.e-4*ds)
            pm=probabilities(task,xt,yt,w.double()-1.e-4*ds)
            ref=(pp-pm).mean(0)/2.e-4
            checks.append(float((ref-tangent[-1]).abs().max()))
            assert checks[-1]<1.e-9
        returns.append(torch.stack([p[0]-p[1],tangent[0],p[0]-p[2],tangent[1]]))
        w,v=wn,vn
    # Roll all m suffixes (Wisconsin); for Digits retain cuts {1,m}.
    # Each suffix starts from the actual RR prefix state with its velocity.
    starts.append((w,v))
    actual=probabilities(task,xt,yt,w)
    p_rr=actual.mean(0)
    err=abs(recorded-(-p_rr.log().mean().item()))
    assert err<1.e-6,err
    if task==1:
        u,vv=starts[1]
        for t in range(1,m):
            if t>1:
                u=torch.cat((u,starts[t][0]))
                vv=torch.cat((vv,starts[t][1]))
            ids=ii[t].repeat(t,1)
            u,vv=step(task,x[ids],y[ids],u,vv,lr)
        cf=probabilities(task,xt,yt,u).view(m-1,PATHS,-1)
        cfmean=cf.mean(1)
        pp=torch.cat([cfmean[:1],cfmean,p_rr[None]],0)
        end=pp[1:]-pp[:-1]
        joint=cf[0]
    else:
        u,vv=starts[1]
        for ids in ii[1:]:
            u,vv=step(task,x[ids],y[ids],u,vv,lr)
        joint=probabilities(task,xt,yt,u)
        end=None
    p_i=joint.mean(0)
    assert min(p_i.min().item(),p_rr.min().item())>0
    d=p_rr-p_i
    # Discrete gradient of average negative log probability on endpoint chord.
    sec=torch.where(d.abs()<1.e-9*p_i,-2/(p_rr+p_i),-(p_rr.log()-p_i.log())/d)
    projection=lambda q:(sec*q).mean(-1)
    drop=projection(d)
    mix_i=-p_i.log().mean();mix_r=-p_rr.log().mean()
    cost_i=-joint.log().mean();cost_r=-actual.log().mean()
    assert abs((mix_r-mix_i-drop).item())<1.e-11
    z=torch.stack(returns)
    scores=projection(z)
    if end is not None:
        hold=projection(end)
        assert abs((hold.sum()-drop).item())<1.e-11
        assert (hold[-1]-scores[-1,0]).abs().item()<1.e-7
    finite=(1.-BETA**torch.arange(m,0,-1,device=w.device,dtype=D))/(1.-BETA)
    measures=dict(raw=scores[:,0],tangent=scores[:,1],z=scores[:,1]/(1-BETA),
                  truncated=scores[:,1]*finite,pair_raw=scores[:,2],
                  pair_z=scores[:,3]/(1-BETA),pair_truncated=scores[:,3]*finite)
    result=dict(**keys,rr=mix_r.item(),local_iid=mix_i.item(),delta_mix=drop.item(),
                delta_gap=((cost_r-cost_i)-drop).item(),delta_risk=(cost_r-cost_i).item(),
                **{k:t.sum().item() for k,t in measures.items()},replay_error=err,
                jvp_check=max(checks) if checks else '')
    if task==1:measures['suffix']=hold
    a=torch.stack(list(measures.values()),1).cpu().numpy()
    phases=[dict(**keys,t=t,**dict(zip(measures,vals))) for t,vals in enumerate(a)]
    return w,v,result,phases

def main(task):
    t0=time.time()
    rows=[];local=[]
    with (OUT/f'terminal_{task}.csv').open(encoding='utf8')as f:
        records={(int(a['r']),int(a['epoch'])):float(a['mixture'])
                for a in csv.DictReader(f)if a['sampler']=='rr'}
    for r in range(420,428):
        x,y,xt,yt=data(task,r,('x','y','xt','yt'))
        xt,yt=xt[None].double(),yt[None].double()
        with np.load(OUT/f'branch_{task}_{r}.npz')as a:
            w,v=[ten(a[k]).expand(PATHS,-1)for k in ('w0','v0')]
        rr=ten(batches(len(x),EPOCHS,PATHS,'rr',noise_seed(task,r,1)),torch.long)
        ii=ten(batches(len(x),len(CHECK),PATHS,'iid',noise_seed(task,r,72)),torch.long)
        lr=BASE[task]
        for ep,blocks in enumerate(rr,9):
            if ep in CHECK:
                ghosts=ii[CHECK.index(ep)]
                ghosts[0]=blocks[0]
                w,v,row,bytime=probe(task,r,ep,w,v,x,y,xt,yt,blocks,ghosts,lr,records[r,ep])
                rows.append(row);local.extend(bytime)
            else:
                for ids in blocks:w,v=step(task,x[ids],y[ids],w,v,lr)
        print(task,r,round(time.time()-t0,1),flush=True)
        write(f'epoch_{task}',rows)
        write(f'step_{task}',local)
def full_grad(x,y,w):
    # Data parallel; align one full batch with each parameter state.
    return -step(1,x[None].expand(len(w),-1,-1),y[None].expand(len(w),-1,-1),w,0.,1.)[1]

def force_roll(x,y,w,v,ix):
    lr=BASE[1]
    diff=torch.zeros((4,w.shape[1]),device=x.device,dtype=D)
    states=[];forces=[]
    for t,j in enumerate(ix):
        mean=w.double().mean(0,keepdim=True).float()
        mean_g=full_grad(x,y,mean)[0].double()
        # Finite-ensemble identity, with the same batch evaluated at the common mean.
        state_g=torch.cat([full_grad(x,y,u) for u in w.split(256)]).double().mean(0)
        batch_g=-step(1,x[j],y[j],mean.expand_as(w),0.,1.)[1].double().mean(0)
        wn,vn=step(1,x[j],y[j],w,v,lr)
        observed=(BETA*v.double()-vn.double()).mean(0)/lr
        parts=torch.stack([mean_g,state_g-mean_g,observed-batch_g-state_g+mean_g,batch_g-mean_g])
        states.append(mean[0].double())
        forces.append(parts)
        diff-=lr*(1.-BETA**(len(ix)-t))/(1.-BETA)*parts
        w,v=wn,vn
    return w.double(),diff,torch.stack(states),torch.stack(forces)

def response(x,y,states1,states2,forces,dg):
    # Secant of the mean gradient by Gauss quadrature of exact Hessian-vector products.
    z,t=np.polynomial.legendre.leggauss(4)
    co=ten((z+1.)/2,D)[:,None]
    wg=ten(t/2,D)[:,None]
    x=x.double()[None]; y=y.double()[None]
    dd=x.shape[-1]
    p=dg.clone()
    q=torch.zeros_like(p)
    cost=torch.zeros(4,device=p.device,dtype=D)
    for j in range(len(states1)-1,-1,-1):
        w=states2[j]+co*(states1[j]-states2[j])
        u,v=unpack(w,dd)
        d=p+q
        du,dv=unpack(d[None],dd)
        h,a=fwd(x,u,v)
        prob=a.sigmoid()
        S=1-h*h
        dh=(x@du)*S
        da=dh@v[:,:-1]+h@dv[:,:-1]+dv[:,None,-1,:]
        e=(prob-y)/x.size(1)
        de=da*prob*(1-prob)/x.size(1)
        vu=v[:,:-1].transpose(1,2)
        dvu=dv[:,:-1].transpose(1,2)
        gu=x.transpose(1,2)@((de@vu+e@dvu)*S-2*h*dh*(e@vu))
        gv=torch.cat([dh.transpose(1,2)@e+h.transpose(1,2)@de,de.sum(1,keepdim=True)],1)
        hv=(wg*torch.cat([gu.flatten(1),gv.flatten(1)],1)).sum(0)
        cost-=BASE[1]*(forces[j]@d)
        p,q=p-BASE[1]*hv,BETA*d
    return cost.cpu().numpy()

def force_compare(r,kind,x,y,xt,yt,w,v,rr,ii):
    wr,cr,sr,fr=force_roll(x,y,w,v,rr)
    wi,ci,si,fi=force_roll(x,y,w,v,ii)
    dr=cr-ci
    xt,yt=xt.double(),yt.double()
    def metric(ws):
        prob=probabilities(1,xt[None],yt[None],ws)
        mean=ws.mean(0,keepdim=True)
        xent=-probabilities(1,xt[None],yt[None],mean).log().mean()
        return mean,xent,-prob.mean(0).log().mean(),-prob.log().mean()
    rbar,rc,rm,rrisk=metric(wr);ibar,ic,im,irisk=metric(wi)
    z,t=np.polynomial.legendre.leggauss(10)
    block=ibar+ten((z+1.)/2,D)[:,None]*(rbar-ibar)
    dg=(full_grad(xt,yt,block)*ten(t/2,D)[:,None]).sum(0)
    residual=float((rbar-ibar-dr.sum(0)).abs().max())
    err=float(abs((rbar-ibar)@dg-(rc-ic)))
    parts=(dr@dg).cpu().numpy()
    back=response(x,y,sr,si,fr-fi,dg)
    ratio=float((rbar-ibar).norm())
    return dict(r=r,kind=kind,n=len(w),delta_mix=float(rm-im),delta_risk=float(rrisk-irisk),
                delta_gap=float(rrisk-irisk-rm+im),mean_param=float(rc-ic),readout=float(rm-im-rc+ic),
                mean_force=parts[0],nonlinear=parts[1],batch_state=parts[2],sampling=parts[3],
                roundoff=float(rc-ic)-sum(parts),coord_err=residual,integral_err=err,param_l2=ratio,
                back_nonlin=back[1],back_corr=back[2],back_sampling=back[3],
                back_err=float(rc-ic)-sum(back[1:]))

def forces():
    t0=time.time()
    rows=[]
    for r in range(420,428):
        x,y,xt,yt=data(1,r,('x','y','xt','yt'))
        with np.load(OUT/f'branch_1_{r}.npz')as a:
            w,v=[ten(a[k]).expand(PATHS,-1) for k in ('w0','v0')]
        orig=ten(batches(len(x),EPOCHS,PATHS,'rr',noise_seed(1,r,1)),torch.long)
        base=ten(batches(len(x),EPOCHS,PATHS,'iid',noise_seed(1,r,1)),torch.long)
        rows.append(force_compare(r,'40_epochs',x,y,xt,yt,w,v,orig.flatten(0,1),base.flatten(0,1)))
        for j in orig[:-1].flatten(0,1):
            w,v=step(1,x[j],y[j],w,v,BASE[1])
        paths=2048
        rr=ten(batches(len(x),1,paths,'rr',noise_seed(1,r,76))[0],torch.long)
        ii=ten(batches(len(x),1,paths,'iid',noise_seed(1,r,77))[0],torch.long)
        ii[0]=rr[0]
        rows.append(force_compare(r,'last_epoch',x,y,xt,yt,w.repeat(paths//PATHS,1),v.repeat(paths//PATHS,1),rr,ii))
        print(r,rows[-1]['delta_mix'],round(time.time()-t0,1),flush=True)
        write('forces',rows)

def summarize():
    def read(key):
        with (HERE/f'probe_{key}.csv').open(encoding='utf8') as f:
            return list(csv.DictReader(f))
    def col(rows,k):
        return np.array([float(s[k])for s in rows])
    errs=[]
    for task in (0,1):
        rows=read(f'epoch_{task}')
        assert len(rows)==32 and np.max(col(rows,'replay_error'))<1.e-6
        assert max(float(a['jvp_check'])for a in rows if a['jvp_check'])<1.e-9
        for ep in (*CHECK,0):
            data0=rows if ep==0 else [s for s in rows if int(s['epoch'])==ep]
            true=col(data0,'delta_mix')
            for met in ('raw','tangent','z','truncated','pair_raw','pair_z','pair_truncated'):
                a=col(data0,met)
                errs.append(dict(task=TASKS[task],epoch=ep if ep else 'all',method=met,
                         n=len(a),mean=a.mean(),observed=true.mean(),mae=np.abs(a-true).mean(),
                         same_sign=(a*true>0).sum(),rmse=np.sqrt(np.mean((a-true)**2))))
    write('summary',errs)
    rows=read('forces')
    assert len(rows)==16 and abs(col(rows,'back_err')).max()<1.e-6
    assert abs(col(rows,'integral_err')).max()<1.e-12
    assert np.allclose(col(rows,'delta_mix')+col(rows,'delta_gap'),col(rows,'delta_risk'))
    stats=[]
    for kind in ('40_epochs','last_epoch'):
        group=[a for a in rows if a['kind']==kind]
        for key in ('delta_mix','delta_risk','delta_gap','mean_param','readout',
                    'back_nonlin','back_corr','back_sampling','back_err'):
            a=col(group,key)
            loo=(a.sum()-a)/(len(a)-1)
            stats.append(dict(kind=kind,term=key,mean=a.mean(),median=np.median(a),
                      positive=(a>0).sum(),loo_min=loo.min(),loo_max=loo.max()))
    write('components',stats)
    print('Checked 64 epoch contrasts and 16 Wisconsin decompositions.')

if __name__=='__main__':
    if 'summary' in sys.argv:summarize()
    elif 'forces' in sys.argv:forces()
    else:
        for task in (1,0):main(task)
