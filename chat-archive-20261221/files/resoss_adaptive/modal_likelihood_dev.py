from modal_likelihood import *
from modal_test import CONFIG
def run():
    rows=[]
    for i,(name,case,eps,lam,n) in enumerate(CONFIG):
        m=2 if case=='pendulum' else 3
        ell=1 if name=='pend' else 2
        x=measured(32768,511000000+i*100000,case,eps,lam,name=='flip')
        methods=hand(x,m)
        for mode in ('mid','mean','smooth','left'):
            for sig in ('adapt','fixed'):
                terms=geometry(x,m,eps,method=mode,sigma=sig)
                methods[mode+'_'+sig]=projection(terms,m,eps,lam,ell)
                if mode=='mid' and sig=='adapt':
                    for t in (.5,2.,4.,10.):methods['temp'+str(t)]=projection(terms,m,eps,lam,ell,temp=t)
                    for k in (1,2,4,6,24):methods['k'+str(k)]=projection(terms,m,eps,lam,ell,points=k)
                    methods['nosec']=projection(terms,m,eps,lam,ell,secular=False)
        for key,v in methods.items():
            shift=np.sqrt(2.*n)*v.real.mean()/np.sqrt(np.mean(abs(v)**2))
            rows.append(dict(case=name,method=key,shift=shift,mean=v.real.mean(),sq=np.mean(abs(v)**2),
                        diff=abs(v-methods['mid_adapt']).mean()))
        print(name,{r['method']:round(float(r['shift']),3) for r in rows[-len(methods):]},flush=True)
    save('likelihood_dev',rows)
if __name__=='__main__':run()
