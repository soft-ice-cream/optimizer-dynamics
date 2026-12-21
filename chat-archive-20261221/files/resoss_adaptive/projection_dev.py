from projection import *
from exchange_dev import effect
import exchange as ex
from transfer_physics import draw
def run():
    rows=[]
    for eps in (.06,.015):
        net=sc.read_model(f'dev_score_{int(eps*1000)}')
        for m in (2,3):
            tests={}
            domain='quartic' if m==3 else 'pendulum'
            start=67500000+60000*(6 if m==3 else 5)
            tests[domain]=np.concatenate([draw(1024,start+100*i,domain,eps) for i in range(16)])
            if m==2:
                for j,t in enumerate(('std','stress')):
                    tests[t]=ex.measured(16384,67500000+60000*(j+3),bool(j),True,eps)
            def collect(method,fn,spec=None):
                h={}
                for tag,v in tests.items():
                    r,c,s=effect(fn(v))
                    h[tag]=round(float(r),4)
                    rows.append(dict(eps=eps,m=m,env=tag,method=method,rho=r,scale=c,spread=s,
                        sv1=spec[0] if spec is not None else '',sv2=spec[1] if spec is not None else ''))
                print(eps,m,method,h,flush=True)
            collect('score',lambda x:sc.features(x,net,m)['whole'])
            collect('slope',lambda x:ex.basic(x)['slope'])
            for kind in ('lean','medium','full'):
                pair=[accumulate(eps,65536,69600000+20000*i,p,net,kind) for i,p in enumerate([m,1])]
                for r in ([.01,.1] if kind!='lean' else [.01]):
                    model=learn(pair,matrices(eps,m),r)
                    collect(f'{kind}_{r}',lambda x:apply(x,pair,model,net),model['spectrum'])
                model=learn(pair,matrices(eps,m,'locked',0.),.01)
                collect(f'{kind}_locked',lambda x:apply(x,pair,model,net),model['spectrum'])
            save('projection_dev',rows)
if __name__=='__main__':run()
