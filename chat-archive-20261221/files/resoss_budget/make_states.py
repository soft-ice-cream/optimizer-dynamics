"""Training-stage probes from a separate deterministic training run with plain affine supervision."""
from network import *
import json
def run():
    rng=np.random.default_rng(9313711)
    for name,val in W.items():
        bound=(val.shape[1] if name.startswith('head') and 'weight' in name else
               35 if name.startswith('head.body.0') else 32)**-.5
        val[:]=rng.uniform(-bound,bound,val.shape)
    first={k:np.zeros_like(x) for k,x in W.items()}
    second={k:np.zeros_like(x) for k,x in W.items()}
    x,y=sample(256,9313700,False,'raw')
    val=sample(1024,9313750,False,'raw')
    hist=[]
    def loss():
        d,g,anchor,_=model(val[0])
        a,b,c=(val[1]*anchor).transpose(2,0,1)
        return float((abs(d+g*a-b)**2).mean())
    for t in range(129):
        if t in [0,64,128]:
            np.savez_compressed(OUT/('net_'+{0:'init',64:'mid',128:'late'}[t]+'.npz'),**W)
            hist.append(dict(step=t,dev=loss()))
        if t==128:break
        if t%2==0:perm=rng.permutation(256)
        ids=perm[128*(t%2):128*(1+t%2)]
        j=gradient((x[ids],y[ids]))
        lr=.004*(.04+.48*(1+np.cos(np.pi*(t//2)/64)))
        g=pack(j/max(1.,np.linalg.norm(j)))
        for k,v in W.items():
            first[k]=.9*first[k]+.1*g[k]
            second[k]=.999*second[k]+.001*g[k]**2
            v*=1-.01*lr
            v-=lr*first[k]/(1-.9**(t+1))/(np.sqrt(second[k]/(1-.999**(t+1)))+1.e-8)
    print(hist)
    (OUT/'checkpoints.json').write_text(json.dumps(hist,indent=2))
if __name__=='__main__':run()
