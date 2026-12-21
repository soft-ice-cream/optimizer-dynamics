"""Timing, scalar network sanity checks, and a single development 1:2 setting."""
from sensor_network import *
import sensor_physics as sp
def run():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    eps=.06;lam=.5;n=128
    bank=[sp.draw(8192,786000000+j*100000,eps,lam,device,on=bool(j))['raw'] for j in range(2)]
    test=inputs(np.concatenate(bank),eps,lam)
    rows=[]
    def validation(key,y,dt,params=0):
        a,b=np.split(y,2)
        d=np.sqrt(n)*(b.mean()-a.mean())/a.std()
        print(key,round(d,4),round(dt,2),params,flush=True)
        rows.append(dict(key=key,shift=d,time=dt,params=params))
    validation('fixed',fixed(test['ratio']),0.)
    for law in ('independent','triple'):
        x=ss.generate(787000000,eps,lam,law)
        z=inputs(x.reshape(-1,12,16),eps,lam)
        for k in ('ratio','wave','dft'):
            t=time.perf_counter()
            model=train(z[k],k,law,787010000,device)
            y=predict(test[k],model)
            validation(k+'_'+law,y,time.perf_counter()-t,sum(v.numel() for v in model[0].parameters()))
    save('scalar_network_dev',rows)
if __name__=='__main__':run()
