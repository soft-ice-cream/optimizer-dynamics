from clock_likelihood import *
from orbit_test import SETTINGS
def run():
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        x=hs.measured(65536,601000000+100000*i,eps,False,True,lam)
        tests={}
        for a in np.array_split(x,16):
            comp=components(a,eps)
            out={}
            for mode in ('mean','split','individual','common'):
                q=reduce_cells(comp,mode)
                out[mode]=project_cells(q,eps,lam)
                out[mode+'_local']=weak(q,eps,lam)
                if mode=='split':
                    for temp in (.5,1.5,2.,4.):out[f'split{temp}']=project_cells(q,eps,lam,temp=temp)
                    out['large']=project_cells(q,eps,lam,points=12,directions=96)
                    out['mid']=project_cells(q,eps,lam,points=1)
                    for e in (0.,.5,1.5):
                        out[f'phase{e}']=project_cells(reduce_cells(comp,mode,phase=e),eps,lam)
            for key,v in out.items():tests.setdefault(key,[]).append(v)
        tests={k:np.concatenate(v) for k,v in tests.items()}
        for key,v in tests.items():
            shift=np.sqrt(2.*n)*v.real.mean()/np.sqrt(np.mean(abs(v)**2))
            rows.append(dict(case=name,key=key,shift=shift,mean=v.real.mean(),sq=np.mean(abs(v)**2),
                             diff=np.mean(abs(v-tests['large'])),max=abs(v-tests['large']).max()))
        print(name,{u['key']:round(float(u['shift']),3) for u in rows[-len(tests):]},flush=True)
    save('clock_likelihood_dev',rows)
if __name__=='__main__':run()
