"""Independent paid pilot data. Measured costs from the warm batch calibration in explore.py."""
from systems import *
from allocation import estimate
from explore import price

GRID_N=(512,2048,8192,32768,131072,524288)
R=24
M=128
MAX_P=48
MIN_P=8
P=.25
def budget(n):return n*price()
def cost_pilot(sector):
    return M*(price('avg',True,sector,M)+(price('avg',False,0,M) if sector else 0.))
def npilot(n,sector):
    m=min(MAX_P,int(.10*budget(n)/cost_pilot(sector)))
    return m if m>=MIN_P else 0
def data(tag,sector,base,verbose=True):
    log=[]
    needed=sorted(set(npilot(n,sector) for n in GRID_N)-{0})
    start=time.perf_counter()
    for i in range(R):
        a=[];b=[];c=[]
        t0=time.perf_counter()
        for j in range(max(needed)):
            seed=base+10000*i+100*j
            u,v=get_mean(M,seed,tag,sector=sector or None,paired=True)
            a.append(u);b.append(v)
            if sector:c.append(get_mean(M,seed+10,tag))
            if j+1 not in needed:continue
            x=estimate(np.array(a),np.array(b),M)
            ell=M*np.var(c,axis=0,ddof=1).sum() if sector else x.l
            log.append(dict(case=tag,sector=sector,rep=i,start=base+10000*i,batches=j+1,model_cost=cost_pilot(sector)*(j+1),
                seconds=time.perf_counter()-t0,h=x.h,l=x.l,k=x.k,B=x.B,v=x.h+x.l-2*x.k,ell=ell))
        if verbose and (i+1)%6==0:print(tag,sector,i+1,'s',round(time.perf_counter()-start,2),flush=True)
    return log

def run():
    net.select('old')
    print([(n,round(budget(n),3),npilot(n,0),npilot(n,3)) for n in GRID_N],flush=True)
    log=[]
    for j,tag in enumerate(CASES):
        for sector in [0,3]:
            log.extend(data(tag,sector,17000000+1000000*j+300000*int(sector==3)))
            save('pilots',log)
if __name__=='__main__':run()
