"""Calibration of the numerical proposal, with unlabelled inputs only."""
from rotorx_path_adapt import *
from rotorx_prior_data import active_rows
def trial(kind):
    m=4;d,fold=active_rows('rotor',m)
    q=.00032 if kind=='brown'else .002
    past=load(CACHE/f'laplace_precision_{kind}.npz')
    idx=past['rows']
    h=d['hist'][idx];r=d['ref'][idx,-1]
    mean=.5*(past['1024_0']+past['1024_1'])
    def calc(inflate,half=0,seed=2300840000):
        return adapted(h,r,m,8,q,fold=fold[idx],kind=kind,half=half,seed=seed,N=4096,tolerance=1.e-6,inflate=inflate)
    a=calc(1.12,1024,2300846100)
    b=calc(1.12,1024,2300846101)
    mid=.5*(a['mean']+b['mean'])
    print('repeat .12',np.sqrt(np.mean(abs(a['mean']-b['mean'])**2)),'vs 1.',np.sqrt(np.mean(abs(mid-mean)**2)),flush=True)
    out=[]
    for f in (.90,1.,1.05,1.1,1.15,1.2,1.3):
        z=calc(f);v=z['mean']
        row=dict(inflate=f,old=np.sqrt(np.mean(abs(v-mean)**2)),new=np.sqrt(np.mean(abs(v-mid)**2)),
            worst=abs(v-mid).max(),diversity=z['diversity'].mean())
        out.append(row)
        print(f,*[round(float(q),5)for q in row.values()],flush=True)
    write(f'path_inflate_{kind}',out)
if __name__=='__main__':trial(sys.argv[1])
