"""Gauge, scale and sparse-phase diagnostics. No fitting or confirmation data."""
from verify import HERE, PhaseMemory, GRID, scalar, load_development, input_arrays, torch, np, json, macro, ytrue
from features import unit,encode
from coordinates import rotated,canonical,phase_step
from inference import forward,prepare

def masks(h):
    dense=(abs(h)>0).all((1,2))
    anchor=(abs(h[:,1:,0]*h[:,:-1,0])>0).any(1)
    return dict(dense=dense,sparse=~dense&anchor,no_anchor=~anchor)

def maxes(delta,groups):
    return {s:scalar(delta[g]) for s,g in groups.items() if g.any()}

def sign_options(u):
    for r,i in [(0.,0.),(-0.,0.),(0.,-0.),(-0.,-0.)]:
        changed=u.copy()
        changed[u==0]=complex(r,i)
        assert np.array_equal(changed,u)
        yield changed

def sparse_signed(h,x):
    group=~masks(h)['dense']
    h,x=h[group],x[group]
    d=encode(h,x)
    err={}
    for a,b in zip(sign_options(h),sign_options(x)):
        compared=encode(a,b)
        for key,data in compared.items():
            size=scalar(data-d[key])
            if size>0:err[key]=max(err.get(key,0.),size)
    return err

def origin(h,x,f0,f1):
    return h*np.stack([f0,f1],axis=-1)[:,None],x*f0[:,None]

def stable_chart(net,h,x,k):
    # Diagnostic only. Do not modify learned weights, default path or main score.
    # Remove the common angular drift first. Select the last nonzero phasor as origin.
    p,u,r=canonical(h,x,k,GRID,'shared')
    n=np.arange(len(p))
    anchor=(abs(p[:,1:,0]*p[:,:-1,0])>0).any(1)
    ok=anchor & (abs(p[:,:,1])>0).any(1)
    last=np.array([unit(z[n,z.shape[1]-1-(abs(z[:,::-1])>0).argmax(1)]) for z in p.transpose(2,0,1)])
    p,u=origin(p,u,last[0].conj(),last[1].conj())
    p[p==0]=0.+0.j;u[u==0]=0.+0.j
    pred=forward(net,prepare(p,u,GRID,k,frame='original'))*last[1][:,None]*r
    return np.where(ok[:,None],pred,0.)

def trans(fn,h,x,groups,speed,a,b,base=None,k=2):
    y=fn(h,x,GRID,k) if base is None else base
    hh,xx,r=rotated(h,x,speed,k)
    p,v=origin(h,x,a,b)
    return dict(speed=maxes(fn(hh,xx,GRID,k)*r.conj()-y,groups),
                origin=maxes(fn(p,v,GRID,k)*b.conj()[:,None]-y,groups),
                global_scale=maxes(fn(7*h,7*x,GRID,k)-y,groups))
def signatures(fn,h,x,y):
    s=~masks(h)['dense']
    return max(scalar(fn(a,b)-y[s]) for a,b in zip(sign_options(h[s]),sign_options(x[s])))
def active_only(pred,x,ds):
    loss=abs(pred-ytrue(ds))**2
    ids=ds['ids']
    scores=[loss[(ids==i)[:,None] & (x!=0)].mean() for i in sorted(set(ids)) if (x[ids==i]!=0).any()]
    return float(np.mean(scores))
@torch.inference_mode()
def main():
    ds=load_development()
    h,x=input_arrays(ds)
    h,x=h.astype(complex),x.astype(complex)
    g=np.random.default_rng(3741)
    speed=g.uniform(-np.pi,np.pi,len(x))
    a,b=np.exp(1j*g.uniform(-np.pi,np.pi,(2,len(x))))
    groups=masks(h)
    sparse=~groups['dense']
    clean=groups['dense']
    hz=phase_step(h[:,:,0]);h2,x2,r=rotated(h,x,speed)
    p,q,t=canonical(h,x);p2,q2,t2=canonical(h2,x2)
    stat=dict(speed=maxes(np.exp(1j*(phase_step(h2[:,:,0])-hz-speed))-1,groups),
               past=maxes(p-p2,groups),query=maxes(q-q2,groups),undo=maxes(t2-t*r,groups))
    result=dict(counts={k:int(v.sum()) for k,v in groups.items()},coordinate=stat,
        signed_feature_deltas=sparse_signed(h,x),silent_ref=int((x==0).sum()),silent_y=int((ytrue(ds)==0).sum()),
        silent_disagree=int(((x==0)!=(ytrue(ds)==0)).sum()))
    rows={}
    for kind in ['shared_proj','shared_aligned','shared_raw','separate_proj','separate_aligned','separate_raw',
                 'proj','projphase','projwrong','projgru','blend','selection','raw','aligned','jointgru','linoss']:
        fn=PhaseMemory(kind)
        y=fn(h,x)
        entry=trans(fn,h,x,groups,speed,a,b,y)
        entry.update(mse=macro(y,ds),active_only=active_only(y,x,ds),signed_zero=signatures(fn,h,x,y))
        if kind=='projphase':
            hx=h*np.exp(g.uniform(-2,2,h.shape))
            xx=x*np.exp(g.uniform(-2,2,x.shape))
            entry['amplitude_jitter']=maxes(fn(hx,xx)-y,groups)
            assert entry['amplitude_jitter']['dense']<1e-5
        if kind.startswith(('shared_','separate_')):
            assert entry['speed']['dense']<1e-5
        if kind=='shared_proj':
            robust=lambda h,x,gaps,k:stable_chart(fn.net,h,x,k)
            yr=robust(h,x,GRID,2)
            entry['diagnostic_chart']=trans(robust,h,x,groups,speed,a,b,yr)
            entry['diagnostic_chart']['delta_to_original']=maxes(yr-y,groups)
        rows[kind]=entry
        print(kind,'speed',*[f'{e:.3g}' for e in entry['speed'].values()],
              'offset',*[f'{e:.3g}' for e in entry['origin'].values()], 'signed',f"{entry['signed_zero']:.3g}")
    result['rows']=rows
    # Synthetic data with unambiguous phase anchors, not taken from any external collection.
    h=g.normal(size=(64,12,2))+1j*g.normal(size=(64,12,2))
    x=g.normal(size=(64,4))+1j*g.normal(size=(64,4))
    extra={}
    for order in [2,3,4]:
        w=g.uniform(-8,8,size=len(x))
        a,b=np.exp(1j*g.uniform(-3,3,(2,len(x))))
        for kind in ('shared_proj','separate_proj'):
            fn=PhaseMemory(kind)
            checks=trans(fn,h,x,masks(h),w,a,b,k=order)
            assert all(row['dense']<2e-5 for row in checks.values()),checks
            extra[f'{kind}_{order}']=checks
    result['synthetic']=extra
    h=np.ones((1,12,2),complex)
    h[:,-1,1]=-1.
    x=np.ones((1,4),complex)
    gamma=np.asarray([2.4556210297049352])
    p,v,r=rotated(h,x,gamma)
    mac=PhaseMemory('shared_proj')
    pa,xa,ra=canonical(p,v)
    ph,xh,rh=canonical(h,x)
    def snapped(ph,xh,rh):
        s=np.round(ph.real,12)+1j*np.round(ph.imag,12)
        u=np.round(xh.real,12)+1j*np.round(xh.imag,12)
        s.real[s.real==0]=0.;s.imag[s.imag==0]=0.
        u.real[u.real==0]=0.;u.imag[u.imag==0]=0.
        return forward(mac.net,prepare(s,u))*rh
    result['antipodal']=dict(speed=gamma.item(),input_max_error=scalar(pa-ph),
        raw_abs_error=abs(mac(p,v)*r.conj()-mac(h,x))[0].tolist(),
        snapping_check=scalar(snapped(pa,xa,ra)*r.conj()-snapped(ph,xh,rh)))
    print('antipodal',result['antipodal'])
    print('diagnostic_chart',rows['shared_proj']['diagnostic_chart'])
    print('signed features',result['signed_feature_deltas'])
    (HERE/'symmetry.json').write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__':main()
