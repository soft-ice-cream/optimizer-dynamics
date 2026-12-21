from resonance import *
from angle_net import transform
def dev():
    table1=[];t0=time.perf_counter()
    for j,tag in enumerate(('std','stress')):
        base=30200000+j*20000
        tests=[]
        for b in range(16):
            seed=base+100*b
            x,m=levels.sample(512,seed,bool(j),'raw')
            p=params(512,seed,bool(j))
            tests.append((x,transform(x,m),2*p['nonlinear'].astype(int)+p['shared'].astype(int)))
        for name,spec in LABELS.items():
            L=[];S=[]
            t=time.perf_counter()
            for x,y,s in tests:
                g,m,w=posterior(x,spec)
                L.append(loss(g,y));S.append(s)
            e=np.concatenate(L);f=np.concatenate(S)
            row=dict(case=tag,name=name,mse=e.mean(),time=time.perf_counter()-t,
              **{'sector'+str(i+1):e[f==i].mean() for i in range(4)},**{'lag'+str(h):e[:,i].mean() for i,h in enumerate(GRID)})
            table1.append(row)
            print(tag,name,round(e.mean(),6),round(time.perf_counter()-t0,1),flush=True)
            save('resonance_dev',table1)
if __name__=='__main__':dev()
