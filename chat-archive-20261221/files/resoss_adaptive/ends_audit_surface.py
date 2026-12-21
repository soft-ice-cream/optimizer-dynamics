"""Boundary coefficient checks. Descriptive diagnostics, not primary trials."""
from common import np,sys,ci,save,table,time
from period_core import draws
from origin_project import labels
import ends_audit_boundary as theory
FACES=('inner1','outer1','inner2','outer2')
LIMIT=[(m,c)for m in (1,2,3)for c in (0.,.1)]+[(3,.0003),(3,1.)]
FINITE=[(3,K,c)for c in (.0003,.1,1.) for K in (12,48,192,768)]
FINITE.extend([(m,192,.1)for m in (1,2)])
def limits():
    save('ends_audit_closed',[theory.closed(m)for m in (1,2,3)])
    out=[];checks=[]
    for i,(m,c) in enumerate(LIMIT):
        t=time.perf_counter()
        group=[]
        for u in range(24):
            seed=2520000000+i*100000+u*100
            n=256
            v=theory.limit(n,m,c,seed)
            row=dict(i=i,m=m,c=c,u=u,n=n,seed=seed,B=v.sum(1).mean())
            row.update(dict(zip(FACES,v.mean(0))))
            group.append(row)
            if u==0:
                for spec,kw in [('modes',dict(J=128)),('normal',dict(order=128)),
                               ('nodes',dict(thermal=5,clock=8))]:
                    w=theory.limit(n,m,c,seed,**kw)
                    checks.append(dict(i=i,m=m,c=c,u=u,n=n,seed=seed,axis=spec,
                        delta=(w-v).sum(1).mean(),percent=100.*abs(w-v).mean()/v.mean()))
        out.extend(group)
        save('ends_audit_limit',out);save('ends_audit_limit_check',checks)
        print(m,c,round(time.perf_counter()-t,2),ci([q['B']for q in group]),flush=True)

def block(i,u,n=256):
    m,K,c=FINITE[i]
    seed=2521000000+i*100000+u*100
    tau=c/K
    raw=draws(n,K,m,seed)
    d,w=theory.force_near_face(raw,c,K,seed+1,m)
    y,L=labels(d,m,0.,tau)
    q=L['origin']/(tau*np.sqrt(K))
    row=dict(i=i,m=m,K=K,c=c,u=u,n=n,seed=seed,weight=w.mean(),squares=(w*w).mean())
    for prefix,var in (('',None),('known_',d[6]**2)):
        g,h=theory.finite(y,m,tau,s2=var)
        z=h-g
        row[prefix+'B']=np.sqrt(K)*np.mean(w*z*z)
        row[prefix+'gain']=np.sqrt(K)*np.mean(w*z*(2.*(q-g)-z))
        row[prefix+'check']=np.sqrt(K)*np.mean(w*z*(q-h))
    if not np.isfinite(list(row.values())).all():raise ArithmeticError('Nonfinite diagnostics.')
    return row

def run(worker=0,total=1):
    out=[]
    for i in range(len(FINITE)):
        if i%total!=worker:continue
        t=time.perf_counter()
        group=[block(i,u)for u in range(24)]
        out.extend(group)
        save(f'ends_audit_finite_{worker}',out)
        v=lambda k:np.mean([r[k]for r in group])
        print(i,*FINITE[i],round(time.perf_counter()-t,1),*[round(v(k),4)
              for k in ('weight','B','gain','known_B','known_gain')],flush=True)

def report(total=1):
    rows=[]
    for kind in ('limit','finite'):
        data=table('ends_audit_limit') if kind=='limit'else sum([table(f'ends_audit_finite_{k}')for k in range(total)],[])
        design=LIMIT if kind=='limit' else FINITE
        for i in range(len(design)):
            z=[r for r in data if int(r['i'])==i]
            assert len(z)==24 and len({q['seed']for q in z})==24
            for k in list(z[0])[6 if kind=='limit'else 7:]:
                a=np.array([float(q[k])for q in z])
                avg,lo,hi=ci(a)
                rows.append(dict(kind=kind,i=i,m=z[0]['m'],K=z[0].get('K',''),c=z[0]['c'],key=k,
                                 mean=avg,lo=lo,hi=hi))
    save('ends_audit_surface',rows)
if __name__=='__main__':{'limits':limits,'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
