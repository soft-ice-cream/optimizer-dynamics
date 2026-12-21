"""Refine conditional matrix quadrature for sharp laws and validate the numerical likelihood."""
from common import *
import duo_moments as dm
from posterior_gate import AMP
def order(s,h):
    r=np.maximum(abs(s).max(axis=1)*AMP,np.linalg.eigvalsh(h).max(1)*AMP**2)
    # 16 by default, increase only in narrow posteriors.
    return np.maximum(16,4*np.ceil((6.+3.7*np.sqrt(r))/4.)).astype(int)
def grades(o):
    for k in np.unique(o):
        ii=np.flatnonzero(o==k)
        limit=max(1,int(115000//(k*k)))
        for j in range(0,len(ii),limit):yield int(k),ii[j:j+limit]
def gate(law,M,degree=4,jitter=1.e-6,scale=1.):
    n=len(M)
    B=np.empty((n,5,len(dm.powers(degree))))
    T=np.empty((n,5))
    h=order(law['s'],law['H'])
    for k,i in grades(np.ceil(h*scale).astype(int)):
        b,c=dm.control(dict(s=law['s'][i],H=law['H'][i]),M[i],degree=degree,nodes=k,jitter=jitter)
        B[i]=b;T[i]=c
    return B,T
def check():
    import duo_data as dd
    import duo_plan as plan
    import duo_obs as obs
    import duo_physics as ph
    rows=[]
    for m,u in plan.DEV:
        s=plan.seed(m,u,True)
        tr=plan.read_data(m,u,True,True)
        for j in range(0,plan.N,256):
            a=ph.draws(256,plan.K,m,s+j//256)
            t=tr['theta'][j:j+256]
            y,f=ph.labels(a,m,t,blind=True)
            law=obs.teacher(a,m,y)
            B,T=gate(law,law['M'])
            out=dm.correct(t,f['fc'],B,4)
            D,R=gate(law,law['M'],scale=1.5)
            high=dm.correct(t,f['fc'],D,4)
            ref=tr['label_local4'][j:j+256]
            pred=tr['label_teacher'][j:j+256]
            ords=order(law['s'],law['H'])
            e=abs(out-high)
            rows.append(dict(m=m,u=u,j=j,degree=4,max_order=ords.max(),mean_order=ords.mean(),
                         above=int((ords>16).sum()),old=abs(ref-high).max(),old_teacher=abs(pred-R).max(),
                         diff=e.max(),teacher=abs(T-R).max(),avg=e.mean(),max_B=abs(B).max()))
        print(m,u,max(r['diff']for r in rows),max(r['old']for r in rows),flush=True)
    save('duo_precision',rows)
if __name__=='__main__':check()
