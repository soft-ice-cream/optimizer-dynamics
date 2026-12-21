"""Disentangle nonzero Fourier signal from the noisy paired score."""
from orbit_harmonic import *
METHODS=['plain','along_microphase','clock_micro','clock_microphase']
def analyse(k,j=0,n=4096,order=3):
    d=DESIGNS[k];s=3931000000+100000*'ABCDEFGH'.index(k)+j*20000
    z,t=conditions(n,s)
    group=[]
    for i in range(0,n,256):
        v=z[i:i+256];u=t[i:i+256]
        g,a=input_data(v,u,d)
        pair=[sample_h(g,a,v,u,s+i+2+l,d,order,METHODS)for l in (0,1)]
        group.append({m:np.stack([r[m]for r in pair],1)for m in METHODS})
    data=join(group);p=standard_moments(d,order)[:,0]
    rows=[]
    for m in METHODS:
        q=data[m].copy()
        q[:,:,1:]-=p[None,None,1:,None]*q[:,:,:1]
        for h in range(1+order):
            y=q[:,:,0]if h==0 else q[:,:,2*h-1:2*h+1].reshape(n,2,-1)
            a,b=y[:,0],y[:,1]
            signal=inner(a,b)
            noise=.5*inner(a-b,a-b)
            base=data['plain']
            diff=.5*(data[m]-base).sum(1)
            zmax=abs(diff.mean(0))/(diff.std(0,ddof=1)/np.sqrt(n)+1.e-10)
            rows.append(dict(group=k,r=j,n=n,method=m,order=h,signal=signal.mean(),noise=noise.mean(),
               se=signal.std(ddof=1)/np.sqrt(n),noisese=noise.std(ddof=1)/np.sqrt(n),
               median=np.median(signal),p999=np.quantile(signal,.999),maxz=zmax.max()))
    return rows
def run(worker,total,reps=2):
    tic=time.perf_counter();rows=[]
    for j in range(reps):
        for l,k in enumerate(DESIGNS):
            if l%total!=worker:continue
            q=analyse(k,j)
            rows.extend(q)
            save(f'orbit_probe_{worker}',rows)
            print(k,j,round(time.perf_counter()-tic,2),*['%.4g/%.4g'%(v['signal'],v['noise'])for v in q if v['method']=='clock_microphase'],flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
