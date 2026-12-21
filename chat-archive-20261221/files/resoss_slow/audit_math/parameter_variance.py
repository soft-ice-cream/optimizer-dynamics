"""Training-only conditional variance of gradients of all learnable parameters, CPU.
Uses plain trained checkpoint on training block zero and disjoint starts from block 22.
Full size run never loads a holdout weight selection score other than the specified train snapshot.
"""
from pathlib import Path
import os,sys,json,time,argparse
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'physics'),str(ROOT)]
import numpy as np
import generate as gen
import control as cv
import orbit
import step_control as sc
import learn as nn
import torch
from features import encode,pair,unit
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
H=12
GAPS=np.array((1,2,4,8))
METHODS=('plain','clock','cv','linear','cart','orbit','flow','linstep','step','three','four','fullstep')
def draw(n,r,seed=3917417,block=22,offset=0):
    idx=nn.parts(256,block)[offset:offset+n]
    assert n==len(idx) and not np.intersect1d(nn.parts(256,0),idx).size
    with np.load(gen.WORK/'hidden_train.npz') as archive:
        par={k:archive[k][idx] for k in archive.files if k!='clean'}
        z=archive['clean'][idx,H-1].astype(complex)
    with np.load(gen.WORK/'phys_train.npz') as f:past=f['z'][idx,:H].astype(complex)
    # Neither the actual query phase nor amplitude is supplied to the context encoder.
    f=encode(past,np.ones((n,4),complex),gaps=GAPS,k=2)
    hist=torch.tensor(f['aligned'],dtype=torch.float64)
    timing=torch.tensor(f['time'],dtype=torch.float64)
    a=unit(past[:,-1,0])**2
    b=unit(past[:,-1,1])
    anchors=np.stack((a.conj(),b.conj(),a*b.conj()),axis=1)[:,None,None,:]
    s={k:np.repeat(v,r,axis=0) for k,v in par.items()}
    start=np.repeat(z,r,axis=0)
    s.update(q=start.real*np.sqrt(2.),p=-start.imag*np.sqrt(2.))
    g,noise=cv.normals(s,seed,seed+1,0,9)
    y=cv.labels(gen.simulate(s,seed,frames=9)[:,GAPS]+noise)
    raw=cv.corrections(y,cv.surrogate(s,start,np.random.default_rng(seed),noise))
    data={k:raw[k] for k in ['plain','clock','cv','linear']}
    matches,_=orbit.controls(s,start,g,noise)
    for k,(m,m0) in matches.items():data[k]=y+m-m0
    for k,opt in (('step',dict(stepfn=sc.step)),('linstep',dict(sksteps=0)),
                  ('three',dict(sksteps=3)),('four',dict(sksteps=4)),('fullstep',dict(sksteps=8))):
        data[k]=y+sc.shift(s,start,np.random.default_rng(seed),noise,**opt)
    values=torch.stack([torch.from_numpy(pair(data[k].reshape(n,r,4,3)*anchors)) for k in METHODS],1)
    info=dict(n=n,copies=r,seed=seed,block=block,offset=offset,ids=idx.tolist(),common=par['shared'].tolist(),coupled=par['nonlinear'].tolist())
    return hist,timing,values,info
def derivative(f,params):
    v=f.reshape(-1)
    jac=torch.autograd.grad(v,params,torch.eye(v.numel(),dtype=torch.float64),is_grads_batched=True,retain_graph=True)
    return torch.cat([r.reshape(v.numel(),-1) for r in jac],1).detach()
def all_grads(net,z,t,m,verify=False):
    # m is [method, replicate, gap, A B C, real imag].
    h=net.context(z,t)
    params=list(net.parameters())
    d,g=net.coefs(h)
    r=m.shape[1]
    # In the loss the terms involving m are 2(dbar*g*A-dbar*B-gbar*C), real part only.
    # Build the Jacobian by evaluating the loss contrast for a basis of the 24 moment directions.
    basis=torch.eye(24,dtype=torch.float64).reshape(24,4,3,2)
    coeff=nn.contrast(d,g,basis).mean(-1)
    jc=derivative(coeff,params)
    if net.affine:
        constant=(d.square().sum(-1)+g.square().sum(-1)).mean()
        j_const=derivative(constant,params)
        grad=j_const+m.flatten(2)@jc
    else:
        x,y=m[0,:,:,0],m[0,:,:,1]
        base=(net.nonlinear(h.expand(r,-1,-1),x)-y).square().sum(-1).mean(-1)
        j_base=derivative(base,params)
        grad=j_base+(m-m[0:1]).flatten(2)@jc
    err=0.
    if verify:
        for j,k in enumerate(METHODS):
            ix=(7*j+3)%r
            x,y=m[0,ix:ix+1,:,0],m[0,ix:ix+1,:,1]
            v=net.objective(z,t,x,y,m[j,ix:ix+1],m[0,ix:ix+1],k)
            ref=torch.cat([p.flatten() for p in torch.autograd.grad(v,params)])
            err=max(err,float((ref-grad[j,ix]).abs().max()))
        assert err<1.e-10,err
    return grad.numpy(),err
def analyze(net,source,key,save=True,prefix=''):
    hist,timing,values,info=source
    n=info['n'];r=info['copies']
    d=sum(p.numel() for p in net.parameters())
    nm=len(METHODS)
    agg=np.zeros((nm,d))
    var=np.empty((n,nm));squared=np.empty_like(var);dv=np.empty_like(var)
    directions=np.random.default_rng(1249911).choice([-1.,1.],size=(d,8))/np.sqrt(d)
    proj=np.empty((n,nm,8));pvar=np.empty_like(proj)
    t0=time.perf_counter();err=0.
    for i in range(n):
        g,e=all_grads(net,hist[i:i+1],timing[i:i+1],values[i],verify=i==0)
        err=max(err,e)
        mean=g.mean(1);agg+=mean/n
        squared[i]=np.einsum('ij,ij->i',mean,mean)
        g-=mean[:,None]
        var[i]=np.einsum('ijk,ijk->i',g,g)/(r-1)
        proj[i]=(mean-mean[0])@directions
        g[1:]-=g[:1]
        g[0]=0.
        dv[i]=np.einsum('ijk,ijk->i',g,g)/(r-1)
        pvar[i]=(g@directions).var(1,ddof=1)
        del g
    within=var.mean(0)
    between=(squared.mean(0)-(agg*agg).sum(1))*n/(n-1)-within/r
    rms=np.sqrt(dv.mean(0)/(r*n))
    diff=np.linalg.norm(agg-agg[0],axis=1)
    z=np.abs(proj.mean(0))/np.maximum(np.sqrt(pvar.mean(0)/(r*n)),1.e-20)
    block={};contrasts={}
    for i,name in enumerate(METHODS):
        total=within[i]+between[i]
        block[name]=dict(within=within[i],between=between[i],total=total,
            frac_between=between[i]/total,within_ratio=within[i]/within[0],within_reduction=1-within[i]/within[0],
            total_reduction=1-total/(within[0]+between[0]),gradient_norm=np.linalg.norm(agg[i]),
            paired_mean_delta=diff[i],paired_expected_rms=rms[i],delta_over_rms=diff[i]/max(1.e-16,rms[i]),
            max_abs_z_8_directions=z[i].max())
    for a,b in [('plain','step'),('cv','step'),('cart','orbit'),('linstep','step'),
                ('orbit','step'),('three','step'),('four','step'),('fullstep','step')]:
        ia,ib=METHODS.index(a),METHODS.index(b)
        delta=var[:,ia]-var[:,ib]
        rows={}
        for name,mask in [('all',np.ones(n,bool)),('coupled',np.array(info['coupled'])),('uncoupled',~np.array(info['coupled'])),
                         ('common',np.array(info['common'])),('separate',~np.array(info['common']))]:
            size=int(mask.sum())
            if size<2:continue
            v=delta[mask]
            rows[name]=dict(n=size,mean=v.mean(),se=v.std(ddof=1)/np.sqrt(size),higher=int((v>1.e-12).sum()),
                      lower=int((v<-1.e-12).sum()),relative=1-var[mask,ib].mean()/var[mask,ia].mean())
        contrasts[a+'-'+b]=rows
    output=dict(checkpoint=key,parameters=d,design=info,methods=block,paired=contrasts,
        gradient_maxerr=err,elapsed_seconds=time.perf_counter()-t0)
    print(key,d,'maximum error',err,'elapsed',round(output['elapsed_seconds'],2),flush=True)
    for k,v in block.items():
        print('%s W %.7f B %.7f Wratio %.6f total_gain %.5f Delta/RMS %.2f z %.2f'%
              (k,v['within'],v['between'],v['within_ratio'],v['total_reduction'],v['delta_over_rms'],v['max_abs_z_8_directions']),flush=True)
    if save:
        (HERE/f'gradient_{prefix}{key}.json').write_text(json.dumps(output,indent=2))
        np.savez_compressed(HERE/f'gradient_{prefix}{key}.npz',within=var,mean_square=squared,
                 delta_var=dv,projected=proj,projected_var=pvar,methods=np.asarray(METHODS))
    return output
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoints',nargs='*',default=['affine_00256_00_plain','nonlinear_00256_00_plain'])
    p.add_argument('--n',type=int,default=64)
    p.add_argument('--r',type=int,default=64)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--extend',action='store_true')
    a=p.parse_args()
    if a.extend:
        a.checkpoints=['affine_00256_00_plain','nonlinear_00256_00_plain',
                       'affine_00256_00_step','nonlinear_00256_00_orbit']
        data=draw(192,64,seed=3917533,offset=64)
    else:data=draw(a.n,a.r)
    for name in a.checkpoints:
        model=nn.restore(name,'cpu').double().eval()
        analyze(model,data,name,save=not a.pilot,prefix='extra_' if a.extend else '')
