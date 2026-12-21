"""Offline cross-checks of estimation, scores, calibration and causality."""
from trials import *
from calibrate import draw, generate, METHODS, TOL
from protected import OPTIONS, reconstruct as guarded
from scipy.stats import binom

def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))

def check(x,y,atol=1e-9):
    np.testing.assert_allclose(x,y,atol=atol,rtol=1.e-8)

def cases():
    for name in PANELS:
        with np.load(OUT/(name+'.npz')) as f:
            a=f['mse'].astype(float)
            failures=f['fail'].astype(bool)
            if name=='exact':
                reject=f['reject']
                for ix in (5,6,7,8,10):
                    assert not (failures[...,ix]&~reject).any()
                assert not failures[...,9].any()
            if name=='mirror':
                with np.load(OUT/'continuous.npz') as other:
                    check(a[:,0],other['mse'][:,0])
            for row in read('summary'):
                if row['panel']!=name:continue
                j=KEYS.index(row['method'])
                check(float(row['mse']),a[...,j].mean())
                check(float(row['fail']),failures[...,j].mean())
        q,cuts,seed=scenarios(name)[0]
        for j in (0,2,4,5):
            pos=POS[j]
            with np.load(OUT/f'case_{name}_{j}.npz') as f:
                obs,pre=f['aux'],f['pre']
                z,diag,ll=estimate(obs,pre,pos,with_gru=True)
                mu=reference(obs,pre,pos,-pos if name=='mirror' else pos,q,cuts)
                check(mu,f['z'][:,-1])
                check(z[:,:12],f['z'][:,:12])
                check(z[:,12:],f['z'][:,12:14],3e-6)
                check(diag[:,0],f['live'])
                check(((f['z']-f['y'][:,None])**2).mean(2),a[0,j,:,0],2.e-6)
                if name=='exact':
                    check(reconstruct(obs[:,:N+16],pre,pos),z[:,6,:16])
    print('PASS 12 saved cases, full risk tables, zero-offset symmetry and true model coverage')

def causal():
    d=draw(993821,96)
    p,b=generate({k:d[k] for k in ['a','pre','pos']})
    for i in range(16):
        pos=d['pos'][i]
        a=np.repeat(d['a'][i:i+1],4,axis=0)
        pre=np.repeat(d['pre'][i:i+1],4,axis=0)
        mu=reference(a,pre,pos,-pos if d['mirror'][i] else pos,tuple(d['par'][i]),(int(d['cut'][i]),)*4)
        check(mu[0],d['mu'][i])
    for pos in [0.,.1,1.]:
        ix=d['pos']==pos
        assert ix.any()
        a,pre=d['a'][ix],d['pre'][ix]
        for method in OPTIONS:
            z=guarded(a,pre,pos,method)
            if method in METHODS:check(z,p[ix,METHODS.index(method)],3e-6)
            for t in (1,23,81):
                check(guarded(a[:,:N+t],pre,pos,method,.7),b[ix,:t]+.7*(z[:,:t]-b[ix,:t]),3.e-6)
    print('PASS independent conditional means, truncated prefixes, 288-model and GRU outputs')

def scores():
    with np.load(OUT/'calibration_fit.npz') as fit,np.load(OUT/'calibration_test.npz') as f:
        for row in read('calibration'):
            j=METHODS.index(row['method'])
            pol=row['policy']
            if pol!='full':check(float(row['scale']),np.sort(fit[pol+'_caps'][:,j])[59])
            mse=f[pol+'_mse'][:,j]
            check(float(row['mse']),mse.mean())
            check(float(row['either']),((mse-f['baseline']>TOL+1.e-10)|(f[pol+'_excess'][:,j]>1.e-8)).mean())
    assert binom.cdf(47,1200,.05)<=.05<binom.cdf(48,1200,.05)
    with np.load(OUT/'replication.npz') as f:
        for row in read('replication'):
            n,k,r=row['method'],row['policy'],row['rank']
            check(float(row['scale']),np.sort(f[n+k+'_caps'])[int(r)-1])
            s=f['_'.join([n,k,r])]
            check(float(row['either']),s[:,1:].max(1).mean())
            check(float(row['gain']),100*(1-s[:,0].mean()/f['base'].mean()))
            check(s[:,1],s[:,0]-f['base']>TOL+1.e-10)
    print('PASS calibration, replication, binomial rank and paired evaluation scores')

def stability():
    with np.load(OUT/'stability.npz') as f:
        b=f['base'];delta=f['d'];mu=f['offset'];y=f['error'];g=f['scales']
    check(b,(y*y).mean(1))
    rows=read('stability')
    assert len(rows)==len(OPTIONS)*61
    for row in rows:
        j=OPTIONS.index(row['method'])
        r=int(row['rep'])
        pol=row['policy']
        s=1. if pol=='full' else g[r,int(pol=='both'),j]
        check(s,float(row['scale']))
        if r not in [0,9,19,29]:continue
        u=s*delta[:,j]
        mse=((y-u)**2).mean(1)
        harm=mse-b>TOL+1.e-10
        fail=np.cumsum(u*(u-2*mu),1).max(1)>1e-8
        check((fail|harm).mean(),float(row['either']))
        check(mse.mean(),float(row['mse']))
    for row in read('stability_avg'):
        sub=[v for v in rows if v['method']==row['method'] and v['policy']==row['policy']]
        for k in ['scale','gain','mse','real_harm','conditional_fail','either']:
            check(np.mean([float(v[k]) for v in sub]),float(row[k]))
    print('PASS 30 calibration draws, aggregate tables and direct loss checks')

def anchor_test():
    from anchor import NAMES, reconstruct as estimate_history, infer
    with np.load(OUT/'anchor.npz') as f:
        scales=np.sort(f['caps'],axis=0)[47]
        for row in read('anchor'):
            method=row['method']
            g=row['group']
            if g=='all':ix=np.ones(len(f['pos']),bool)
            elif g in ('same','mirror'):ix=f['mirror']==(g=='mirror')
            else:ix=f['pos']==float(g)
            assert ix.sum()==int(row['n'])
            check(float(row['scale']),scales[NAMES.index(method)])
            data=f[method][ix]
            for k,field in enumerate(['mse','harm_fixed','fail_fixed','either_fixed','harm_history','fail_history','either_history']):
                check(float(row[field]),data[:,k].mean())
            for i,name in [(1,'fixed'),(4,'history')]:
                check(data[:,i],data[:,0]-f[name][ix]>TOL+1e-10)
                check(data[:,i+2],data[:,i:i+2].max(1))
                check(float(row['gain_'+name]),100*(1-data[:,0].mean()/f[name][ix].mean()))
    d=draw(87691,32)
    ix=d['pos']==.5
    assert ix.any()
    a,h=d['a'][ix],d['pre'][ix]
    b0,b1,p=infer(a,h,.5)
    mutated=a.copy()
    mutated[:,N:]+=3.
    check(infer(mutated,h,.5)[1],b1)
    for j,name in enumerate(NAMES):
        b=b1 if j else b0
        z=estimate_history(a[:,:N+31],h,.5,name,scales[j])
        check(z,b[:,:31]+scales[j]*(p[:,j,:31]-b[:,:31]),3.e-6)
    print('PASS stronger baseline independence, five causal methods and all anchor subgroups')

if __name__=='__main__':
    cases()
    causal()
    scores()
    stability()
    anchor_test()
