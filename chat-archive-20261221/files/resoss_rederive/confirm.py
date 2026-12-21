"""Fixed, fresh, independent simulation. Run on CPU. Resample futures for variance estimation only."""
from readout import *
from validate import OUT,save
from scipy.stats import t as Student
import csv,hashlib,time,json
N,R,BLOCKS=256,48,12
TESTS=(8267100,8267300)
def gram_slices(d,g,tape):
    steps,layers,b=tape
    def part(q):
        return gram(d[q],g[q],([tuple(x[q] for x in a) for a in steps],
                [(x[q],w,y[q]) for x,w,y in layers],b))
    return np.concatenate([part(slice(i,i+16)) for i in range(0,len(d),16)])
def simulate(p0,seed):
    p=rows(p0,np.repeat(np.arange(N),R))
    rng=np.random.default_rng(seed+4)
    std=p['sigma'][:,None,:]
    ts=time.perf_counter()
    z=true_path(p,seed+3,.06)
    ti=time.perf_counter()
    noise=std*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape))
    raw=labels(z+noise)
    rb=F(z,std)
    s,b,a,q,pair,fake=old_shift(p,seed+3,practical=True,extras=True)
    step=rb+s
    out={'raw':raw,'rb':rb,'original':raw+s+F(fake,std)-labels(fake+noise),'step':step,
        'anti':step-a,'paired':step-pair,'bridge':step-b,'wrong':step+a}
    assert np.max(abs(a[~p['nonlinear']]))<1.e-12
    for base in ('linear','3','8'):
        out[base]=rb+old_shift(p,seed+3,base=base)[0]
    return out,ti-ts
def block(i,stress,tests):
    seed=(8255300 if stress else 8251300)+100*i
    p0,d,g,x,anchor,tape=design(N,seed,stress)
    G=gram_slices(d,g,tape)
    L=fit_map(x)
    ms,sim=simulate(p0,seed)
    ln=[];data=dict(nonlinear=p0['nonlinear'],shared=p0['shared'])
    for method,M in ms.items():
        m=M.reshape(N,R,4,3)*anchor[:,None]
        v=flat(m);v-=v.mean(1,keepdims=True)
        mv=(v*v).sum((1,2))/(12*(R-1))
        gv=((v@G)*v).sum((1,2))/(R-1)
        w=fit(m,d,g,L)
        data.update({method+'_m':mv,method+'_g':gv,method+'_w':w})
        for j in range(int(stress),2):
            risk,var,base=score(w,tests[j])
            data[method+'_risk'+str(j)]=risk
            ln.append(dict(train=int(stress),test=j,block=i,seed=seed,method=method,
                 m=mv.mean(),grad=gv.mean(),noise=var,risk=risk.mean(),base=base,sim_s=sim))
    assert all(np.isfinite(list(r.values())[5:]).all() for r in ln)
    np.savez_compressed(OUT/('block_%d_%02d.npz'%(stress,i)),**data)
    return ln
def ci(x):
    d=Student.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
    return x.mean(),x.mean()-d,x.mean()+d
def summary(ln):
    result=[]
    for tr,te in [(0,0),(1,1),(0,1)]:
        r=[a for a in ln if int(a['train'])==tr and int(a['test'])==te]
        def series(k,m):return np.array([float(a[k]) for a in r if a['method']==m])
        for m in dict.fromkeys(a['method'] for a in r):
            out=dict(train=tr,test=te,method=m,base=series('base',m).mean())
            for k in ['m','grad','noise','risk']:
                q=series(k,m);ref=series(k,'step')
                assert len(q)==len(ref)==BLOCKS
                out[k]=q.mean()
                out[k+'_gain']=1-q.mean()/ref.mean()
                a,b,c=ci(ref-q)
                out.update({k+'_drop':a,k+'_lo':b,k+'_hi':c,k+'_wins':(ref>q).sum()})
            result.append(out)
    save('summary',result)
    return result
def main():
    start=time.perf_counter()
    names=['plan.md','confirmation.md','bridge.py','readout.py','confirm.py']
    hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in names}
    (OUT/'fixed.json').write_text(json.dumps(hashes,indent=2))
    tests=[design(8192,s,bool(i),True) for i,s in enumerate(TESTS)]
    ln=[]
    for stress in (0,1):
        for i in range(BLOCKS):
            ln.extend(block(i,stress,tests))
            save('blocks',ln)
            print(stress,i,time.perf_counter()-start,flush=True)
    for row in summary(ln):
        if row['method']=='anti':print(row)
if __name__=='__main__':main()
