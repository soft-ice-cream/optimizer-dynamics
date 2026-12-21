from sensor_score import *
import sensor_physics as sp
from orbit_test import SETTINGS
def run():
    device='cuda' if sp.torch.cuda.is_available() else 'cpu'
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        s=782000000+i*300000
        models=fit_models(s,eps,lam)
        D=[]
        for j in (0,1):
            y=sp.draw(16384,s+100000+j*50000,eps,lam,device,on=bool(j))
            D.append(evaluate(y['raw'],eps,lam,models))
        for k in D[0]:
            a,b=D[0][k],D[1][k]
            shift=np.sqrt(n)*(b.mean()-a.mean())/a.std()
            rows.append(dict(case=name,key=k,shift=shift,mean0=a.mean(),sd0=a.std(),mean1=b.mean(),sd1=b.std()))
        print(name,{r['key']:round(float(r['shift']),3) for r in rows[-len(D[0]):]},flush=True)
    save('scalar_dev',rows)
if __name__=='__main__':run()
