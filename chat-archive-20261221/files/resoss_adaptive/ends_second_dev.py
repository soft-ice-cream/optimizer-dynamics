"""Common-random-source data sets for the neural development runs (never used as trials)."""
from ends_feedback import *
from ends_data import DEVELOPMENT,trial,load,dump,stack
from ends_audit_local import predict as expert
from ends_features import extract
def packed(x,m,tau,cheap=False):
    cfg=dict(thermal=1,clock=2,sensor=5)if cheap else {}
    b=np.sqrt(x.shape[1])*tau
    return expert(x,m,tau,**cfg)/(AMP*b)
def devfile(i,j):return ROOT/'ends_cache'/f'neural_{i}_{j}.npz'
def full(x,m,tau):
    d=extract(x,m,tau)
    d['expert']=packed(x,m,tau)
    d['cheap']=packed(x,m,tau,True)
    return d
def run():
    for i,(K,m,la)in enumerate(DEVELOPMENT):
        for j in (4,0,1,2,3):
            if devfile(i,j).exists():continue
            t0=time.perf_counter()
            tau=la/K
            seq=[]
            orig=load(trial(i,j))
            N=4096 if j==4 else 2048
            for l in range(N//512):
                key=2101000000+i*100000+j*2000+4*l
                d=draws(512,K,m,key)
                dat={}
                for k,a in (('p',AMP),('a',-AMP)):
                    y=simulate(d,m,a,tau)[0]
                    f=full(y,m,tau)
                    assert abs(f['mixed']-orig[k]['mixed'][l*512:l*512+512]).max()<1.e-7
                    dat[k]=dict(expert=f['expert'],cheap=f['cheap'])
                if j!=4:
                    t=np.random.default_rng(key+1).uniform(-AMP,AMP,512)
                    x=simulate(d,m,t,tau)[0]
                    dat.update(x=dict(expert=packed(x,m,tau),cheap=packed(x,m,tau,True)))
                    b=bundle(d,m,tau,np.random.default_rng(key+777),cap=1.,kind='average')
                    dat.update(xp=full(b['p'],m,tau),xa=full(b['a'],m,tau))
                    dat.update({k:b[k]for k in ('Tp','Ta','w','s')})
                    dat.update(mass=b['M'])
                seq.append(dat)
            dump(devfile(i,j),stack(seq))
            print(i,j,round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':run()
