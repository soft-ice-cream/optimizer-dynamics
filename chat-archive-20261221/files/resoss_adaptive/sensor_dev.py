"""Development: measure the cost of moving from two complex channels to one displacement."""
from common import *
import sensor_physics as sp
import integral_test as it
def run():
    dev='cuda' if sp.torch.cuda.is_available() else 'cpu'
    sp.verify(dev)
    rows=[]
    for i,(name,eps,lam,n) in enumerate(it.SETTINGS):
        tr=it.restore(ROOT/'integral'/f'model_{name}.npz')
        for sign in (0,1):
            g=766000000+200000*i+50000*sign
            bank=[]
            for j in range(2):
                bank.append(sp.draw(16384,g+5000*j,eps,lam,dev,on=bool(sign)))
            for chan in ('ideal','dual','single'):
                X=np.concatenate([b[chan] for b in bank])
                o=it.batched(X,i,tr,True)
                for k,v in o.items():
                    rows.append(dict(case=name,active=sign,channel=chan,key=k,mean=v.real.mean(),sd=v.real.std(),
                        shift=v.real.mean()/v.real.std()*np.sqrt(n),scale=np.sqrt(np.mean(abs(v)**2)/2.)))
                print(name,sign,chan,{r['key']:round(float(r['shift']),3) for r in rows[-len(o):]},flush=True)
    save('sensor_dev',rows)
if __name__=='__main__':run()
