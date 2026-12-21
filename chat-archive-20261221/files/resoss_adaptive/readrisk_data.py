"""Raw moments and training labels for readout risk. Independent folds only."""
from readrisk_core import *
DESIGN=[(K,m,la)for K,la in ((12,.0003),(48,.0003),(192,.0003),(512,.0003),(48,.1),(48,1.))for m in(1,3)]
REPS=32
LEVELS=(64,256,1024)
N=max(LEVELS)
TEST=512
P=(1,5)
def seed(i,u):return 3061000000+500000*i+12000*u
def path(i,u):return ROOT/'readrisk_cache'/f'fit_{i}_{u}.npz'
def generate(i,u):
    K,m,la=DESIGN[i]
    pieces=[]
    block=min(256,16384//K)
    block=2**int(np.log2(block))
    n=N+TEST
    assert n%block==0
    for j in range(0,n,block):
        a=pool(block,K,m,la,seed(i,u)+j//block)
        pieces.append(a)
    z={k:np.concatenate([r[k]for r in pieces])for k in a}
    dump(path(i,u),dict(**z,i=i,u=u,seed=seed(i,u),m=m,K=K,la=la,block=block))
def run(worker=0,total=1):
    for u in range(REPS):
        for i in range(len(DESIGN)):
            if (u*len(DESIGN)+i)%total!=worker or path(i,u).exists():continue
            t=time.perf_counter()
            generate(i,u)
            print(u,i,round(time.perf_counter()-t,3),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
