"""Deploy a response table before the observation is available.
A single batch contains 512 visible pairs (complex states, candidate gains).
"""
from wave_report import *
from dataclasses import dataclass

@dataclass
class ResponseTable:
    design:Spec
    policy:str
    assignment:np.ndarray
    solves:int
    mixture:np.ndarray
    blocks:list

def prepare_table(z,t,d,policy='slow',models=None):
    if d.nu<=0 or z.shape!=(BATCH,2)or t.shape!=(BATCH,2):
        raise ValueError('Use a positive clock and exactly 512 two-mode conditions')
    if not np.isfinite(z).all() or not np.isfinite(t).all():
        raise ValueError('Nonfinite conditions')
    if policy not in FIX+POL+['exact']:raise ValueError(policy)
    p=categories(d)[0]
    x=slow_features(z,t,d)[2]
    pi0=physics_prior(x)
    if policy=='exact':
        f=encode_many(z,t,d,p)
        return ResponseTable(d,policy,np.full(BATCH,321),321*BATCH,pi0,[(np.arange(BATCH),f)])
    if models is None:models=assets()
    q=p[80:241]
    probe=policy in ('spectrum','peak','rough')
    used=0;c=None
    if probe:
        f0=encode_many(z,t,d,q[::16])
        used+=BATCH*11
        c=difficult(f0,q[::16],d)
    j=schedule(x,c,policy,models)
    levels=LEVELS[j]
    out=[]
    for n in LEVELS:
        ids=np.flatnonzero(levels==n)
        if not len(ids):continue
        u=q[::160//(n-1)]
        if probe:
            f=np.empty((len(ids),n,38))
            seen=(np.arange(n)%((n-1)//10))==0
            f[:,seen]=f0[ids]
            if not seen.all():
                f[:,~seen]=encode_many(z[ids],t[ids],d,u[~seen])
                used+=len(ids)*(n-11)
        else:
            f=encode_many(z[ids],t[ids],d,u)
            used+=len(ids)*n
        out.append((ids,f))
    expect=BATCH*(int(policy[1:])if policy in FIX else 21)
    if used!=expect or used!=levels.sum():raise ArithmeticError('Budget mismatch')
    return ResponseTable(d,policy,levels,used,pi0,out)

def log_density(prepared,Y,kind='kernel',par=None):
    if Y.shape!=(BATCH,4)or not np.isfinite(Y).all():raise ValueError('Expected 512 real endpoints in R4')
    if kind not in SPLITS:raise KeyError(kind)
    d=prepared.design
    if par is None:par=parameters()
    v=np.empty((BATCH,8))
    for ids,f in prepared.blocks:
        if prepared.policy=='exact':
            v[ids]=integrate(f,categories(d)[0],d,Y[ids],'exact')
        else:
            v[ids]=decide_field(f,d,Y[ids],kind,par)
    ll=guarded(physics_log(v,prepared.mixture)[:,None],Y)[:,0]
    if not np.isfinite(ll).all():raise ArithmeticError('Nonfinite protected log density')
    return ll

def replay(mode='quick'):
    models=assets();par=parameters()
    rows=[]
    if mode=='quick':
        tasks=[('A1',0,0,'slow'),('A5',0,1,'peak'),('A3',0,1,'first'),('A2',0,0,'n11')]
    elif mode=='full':
        tasks=[(k,0,i,s)for k in A_KEYS for i in [0,1]for s in POL+['n11','n21']]
    else:raise KeyError(mode)
    for k,r,i,s in tasks:
        a=load(wave_path(k,r));d=FINAL_DESIGN[k]
        z=unstack(a['X'][:,i,12:16]);t=a['X'][:,i,16:18]
        plan=prepare_table(z,t,d,s,models)
        h=schedule(a['X'][:,i],a['C'][:,i],s,models)
        assert np.array_equal(plan.assignment,LEVELS[h])
        for j,kind in enumerate(SPLITS):
            v=log_density(plan,a['Y'],kind,par)
            expected=a['ref'][:,i]+a['err'][np.arange(BATCH),i,j,h]
            err=abs(v-expected).max()
            assert err<1.e-7,(k,i,s,kind,err)
            rows.append(dict(group=k,r=r,i=i,name=s,kind=kind,error=err,solves=plan.solves))
        print(k,i,s,plan.solves,flush=True)
    save('wave_replay_'+mode,rows)
    print(len(rows),max(row['error']for row in rows))
if __name__=='__main__':replay(sys.argv[1]if len(sys.argv)>1 else 'quick')
