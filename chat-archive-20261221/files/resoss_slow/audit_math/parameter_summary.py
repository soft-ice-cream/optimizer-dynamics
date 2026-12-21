"""Rebuild gradient variance tables and descriptive paired bootstrap over starts."""
from pathlib import Path
import os,json,csv
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    rows=[];pairs=[]
    for p in sorted(HERE.glob('gradient_*.json')):
        q=json.loads(p.read_text())
        name=q['checkpoint']
        ids=q['design']
        n,r=ids['n'],ids['copies']
        with np.load(p.with_suffix('.npz')) as z:
            w=z['within'];sq=z['mean_square']
            codes=list(z['methods'])
        rb=np.random.default_rng(6433771+n)
        boot=rb.multinomial(n,np.repeat(1./n,n),size=20000)@w/n
        ix=lambda k:codes.index(k)
        bw=q['methods']['step']['between']
        first=w[:,0].mean()
        for j,key in enumerate(codes):
            m=q['methods'][key]
            beta=(sq[:,j].mean()-m['gradient_norm']**2)*n/(n-1)-w[:,j].mean()/r
            assert abs(beta-m['between'])<1.e-9
            assert abs(m['within']-w[:,j].mean())<1.e-9
            lo,hi=np.quantile(1-boot[:,j]/boot[:,0],[.025,.975])
            common=(first-m['within'])/(first+bw)
            rows.append(dict(model=name,n=n,r=r,kind=key,**m,lo_within=lo,hi_within=hi,common_between_reduction=common))
        print(name,n,'B',round(bw,5),'initial',round(first,5),
             'maxz',round(max(m['max_abs_z_8_directions'] for m in q['methods'].values()),2))
        for aa,bb in [('plain','step'),('cart','orbit'),('linstep','step'),('orbit','step'),('three','step'),('four','step'),('fullstep','step')]:
            i=ix(aa);j=ix(bb)
            d=w[:,i]-w[:,j]
            lo,hi=np.quantile(1-boot[:,j]/boot[:,i],[.025,.975])
            lr,hr=np.quantile(boot[:,i]-boot[:,j],[.025,.975])
            z=dict(model=name,n=n,r=r,control=aa,alternative=bb,delta=d.mean(),delta_lo=lr,delta_hi=hr,
                   relative=d.mean()/w[:,i].mean(),lo=lo,hi=hi,gain_count=int((d>1.e-12).sum()),
                   loss_count=int((d<-1.e-12).sum()),reduction_total_common=d.mean()/(w[:,i].mean()+bw))
            pairs.append(z)
            if (aa,bb) in [('plain','step'),('three','step'),('linstep','step')]:
                print('%s-%s W %.6f reduction %.3f [%.3f %.3f] total %.5f'%(aa,bb,w[:,j].mean(),z['relative'],lo,hi,z['reduction_total_common']))
    for f,r in [('variance.csv',rows),('paired.csv',pairs)]:
        with (HERE/f).open('w',encoding='utf8',newline='') as g:
            c=csv.DictWriter(g,fieldnames=list(r[0]));c.writeheader();c.writerows(r)
if __name__=='__main__':main()
