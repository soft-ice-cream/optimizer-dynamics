"""Flow-and-gate ablations with fresh auxiliary checks; development records only."""
from twogain_data import *
def corrected(d,m,t,tau=.72,variants=False):
    import duoinit_core as ic
    import duoinit_light as lf
    import duoinit_stable as it
    import duoinit_fastlaw as fn
    import twogain_mills as fm
    from duo_moments import correct
    y,L=ic.labels(d,m,t,tau,details=True)
    a,F=lf.labels(d,m,t,tau,details=True)
    assert abs(y-a).max()<1.e-8
    law=fn.static_law(d,m,y,tau)
    est=fm.estimates(d,m,y,tau,moving=True)
    tilted=fm.tilt(law,est)
    M,B=it.gate(law,law['H'])
    A,Q=it.gate(tilted,tilted['H'])
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    vr,vt,D=fm.field(x,t,est)
    result=dict(plain=B,updated=Q)
    for name,e in [('all',L),('light',F)]:
        q=e['initial_qp']
        s=e['minimum']
        radial=ic.contract(q,vr,D)
        angular=ic.contract(q,vt,np.zeros_like(D))
        R=s+radial+angular
        result[name+'_old']=correct(t,e['reduced'],M,4)
        result[name+'_flow']=correct(t,R,M,4)
        result[name+'_both']=correct(t,R,A,4)
        result[name+'_start']=correct(t,s,A,4)
        result[name+'_band']=correct(t,e['reduced'],A,4)
        result[name+'_rad']=correct(t,s+radial,A,4)
        result[name+'_ang']=correct(t,s+angular,A,4)
        if variants:
            for scale in (.5,1.,2.):
                for move in (False,True):
                    c=fm.corrections(d,m,t,y,q,tau,scale,move)
                    result[f'{name}_s{int(scale*10)}_{int(move)}']=correct(t,s+c,A,4)
            w=fm.corrections(d,m,t,y,q,tau,1.,True,flat=True)
            result[name+'_flat']=correct(t,s+w,A,4)
            if name=='light':
                for k in ('fc','joint','heat'):
                    e0=e[k]
                    j=e['initial_no_clock']if k=='heat'else e['initial_qp']
                    result[name+'_'+k]=correct(t,e0+ic.contract(j,vr+vt,D),A,4)
        for coeff in (.5,.75):
            result[name+'_mixed'+str(int(coeff*100))]=correct(t,s+coeff*(radial+angular),A,4)
    return result
def target(m,u):return ROOT/'twogain_cache'/f'flow_{m}_{u}.npz'
def dev():
    from period_core import draws
    from duo_moments import poly
    rows=[]
    for m,u in DEVS:
        out=[]
        z=read(m,u)
        t=z['theta'][:N]
        start=time.perf_counter()
        for j in range(N//256):
            s=seed(m,u)+j
            d=draws(256,K,m,s)
            v=corrected(d,m,t[256*j:256*(j+1)],variants=True)
            out.append(v)
        p=arrays(out)
        assert abs(p['all_old']-z['label_reducedH']).max()<1.e-6
        dump(target(m,u),p)
        for k,v in {**p,'part75':z['label_part75'],'known':z['label_local4'],'hard':z['label_hard'][:N]}.items():
            results=[float((x*x).sum(1).mean())for x in (v,v-p['plain'],v-p['updated'])]
            rows.append(dict(m=m,u=u,key=k,second=results[0],old=results[1],new=results[2]))
        print(m,u,round(time.perf_counter()-start,2),flush=True)
        save('twogain_mills_dev',rows)
if __name__=='__main__':dev()
