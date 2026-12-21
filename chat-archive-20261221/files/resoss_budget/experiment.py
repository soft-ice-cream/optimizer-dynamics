"""Per-start variance diagnostics, independent allocation and held-out variance checks."""
from network import *
import csv,json,math
from scipy.stats import t as student
HIGH=('step','raw','rb','orbit','anti','h3','h8')
LOW=('avg','none','d3','d8','true','avg_f','mc8','mc8_match')
SIZE=512
def save(name,table):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0].keys()))
        w.writeheader();w.writerows(table)
def load(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def center(x):
    x-=x.mean(0);return x
def dot(x,y):
    return float(np.einsum('ij,ij->',x,y)/(len(x)-1))
def row(high,low=None):
    h=dot(high,high)
    if low is None:return dict(h=h,l=0.,k=0.,delta=0.)
    l=dot(low,low);k=dot(high,low)
    return dict(h=h,l=l,k=k,delta=h+l-2*k)
def variables(seed,stress,modes=LOW,eps=EPS,n=SIZE,full=True):
    p=setup(n,seed,stress)
    e=noise(p,seed+2,12)
    z,rec=high(p,seed+1,eps,H,True)
    y=future(p,z[:,-1],seed,eps,'step')
    d,g,r,tape=model(z+e)
    def get(m):return center(gradients(d,g,tape,m*r))
    j=get(y)
    out={'step':row(j)}
    if full:
        for name in HIGH[1:]:
            out[name]=row(get(future(p,z[:,-1],seed,eps,name)))
    for name in modes:
        s,b=low(p,seed,eps,name,rec,z)
        l=get(b) if name=='true' else center(gradient((s+e,b),True))
        out[name]=row(j,l)
        if name=='avg':
            out['shuffle']=row(j,np.roll(l,17,axis=0))
    return out
def measure():
    select('old')
    times=[]
    methods=[(m,None) for m in HIGH]+[(None,m) for m in LOW]+[('step',m) for m in LOW]
    gen0=np.random.default_rng(9400882)
    for i in range(8):
        for index in gen0.permutation(len(methods)):
            h,l=methods[index]
            s=time.perf_counter()
            v=batch(SIZE,9401000+100*i,bool(i%2),h,l,.95)
            dt=time.perf_counter()-s
            assert np.isfinite(v).all()
            if i:times.append(dict(h=h or '',l=l or '',rep=i,n=SIZE,seconds=dt,cost=dt/SIZE))
        print('timing',i,flush=True)
    save('times',times)
def prices():
    tb=load('times')
    return {(a['h'],a['l']):float(np.median([float(v['cost']) for v in tb if v['h']==a['h'] and v['l']==a['l']])) for a in tb}
def make(name,seed0,count,which='old'):
    select(which)
    vals=[]
    for stress in (0,1):
        for i in range(count):
            seed=seed0+10000*stress+100*i
            out=variables(seed,bool(stress))
            vals.extend([dict(net=which,stress=stress,block=i,seed=seed,method=m,**v) for m,v in out.items()])
            print(name,stress,i,flush=True)
    save(name,vals)
def retrieve(tb,stress,mode):
    sub=[r for r in tb if int(r['stress'])==stress and r['method']==mode]
    return np.array([[float(r[k]) for k in ('h','l','k')] for r in sub]).T
def counts(budget,cost):
    return int(math.floor(budget/cost+1.e-8))
def allocate():
    cal=load('pilot')
    price=prices()
    C=price['step','']*1024
    plan=[]
    for tr in (0,1):
        for m in HIGH+LOW:
            h,l,k=retrieve(cal,tr,m).mean(1)
            if m in HIGH:
                co=price[m,''];p=counts(C,co)
                plan.append(dict(stress=tr,method=m,weight='single',h=h,l=l,k=k,rho=0.,cl=0.,cp=co,
                      nlow=0,npair=p,alpha=0.,cost=p*co,budget=C,variance=h/p))
                continue
            cl=price['',m];cp=price['step',m]
            for kind in ['fit','unit']:
                best=None
                for p in range(1,counts(C,cp)+1):
                    n=counts(C-p*cp,cl)
                    if n<1:continue
                    a=(k/l)*n/(p+n) if kind=='fit' else 1.
                    v=a*a*l/n+(h+a*a*l-2*a*k)/p
                    if best is None or v<best['variance']:
                        best=dict(stress=tr,method=m,weight=kind,h=h,l=l,k=k,rho=k/np.sqrt(h*l),
                            cl=cl,cp=cp,nlow=n,npair=p,alpha=a,cost=p*cp+n*cl,budget=C,variance=v)
                plan.append(best)
    save('plan',plan)
def ci(v):
    mean=float(v.mean())
    gap=student.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))
    return mean,mean-gap,mean+gap
def summary():
    plan=load('plan');out=[]
    for net in ('old','init','mid','late'):
        data=load('eval_'+net)
        for r in plan:
            tr=int(r['stress']);m=r['method']
            h,l,k=retrieve(data,tr,m)
            n=int(r['nlow']);p=int(r['npair']);a=float(r['alpha'])
            test=h/p if not n else a*a*l/n+(h+a*a*l-2*a*k)/p
            ref=retrieve(data,tr,'step')[0]/1024
            mean,lo,hi=ci(ref-test)
            out.append(dict(net=net,stress=tr,method=m,weight=r['weight'],h=h.mean(),l=l.mean(),k=k.mean(),
                   delta=(h+l-2*k).mean() if n else 0.,rho=k.mean()/np.sqrt(h.mean()*l.mean()) if n else 0.,
                   variance=test.mean(),ratio=test.mean()/ref.mean(),drop=mean,drop_lo=lo,drop_hi=hi,
                   wins=(test<ref).sum(),blocks=len(ref)))
    save('evaluation',out)
def run():
    start=time.perf_counter()
    measure();make('pilot',9410000,4)
    allocate()
    make('eval_old',9510000,12)
    for net in ('init','mid','late'):make('eval_'+net,9510000,4,net)
    summary()
    print('elapsed',time.perf_counter()-start,flush=True)
if __name__=='__main__':run()
