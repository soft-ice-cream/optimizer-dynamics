from common import *
import exchange as ex,action_score as sc,gls
from score_dev import desc
from exchange_dev import effect
from transfer_physics import draw,confound

def shape(d,X,eps,m):
    d.update({f'gls{k}':v for k,v in gls.apply(X,eps,m,1,correct=False).items()})
    d.update({f'g{k}':v for k,v in gls.apply(X,eps,m,1,correct=True).items()})
    model=sc.read_model(f'dev_score_{int(eps*1000)}')
    d.update(sc.features(X,model,m,1))
    # Use a single original transfer unconditionally for comparison.
    d['universal']=sc.features(X,sc.read_model('dev_score_60'),2,1)['whole']
    d['ten']=sc.features(X,sc.read_model('dev_score_15'),m,1)['whole']
    return d
def run():
    out=[]
    for j,(env,eps) in enumerate([('std',.006),('std',.015),('std',.03),('std',.06),
            ('stress',.06),('pendulum',.06),('quartic',.06)]):
        n=16384
        seed=67500000+j*60000
        m=3 if env=='quartic' else 2
        if env in ('std','stress'):X=ex.measured(n,seed,env=='stress',True,eps)
        else:X=np.concatenate([draw(1024,seed+100*i,env,eps) for i in range(16)])
        d=shape(desc(X),X,eps,m)
        for k,w in d.items():
            r,c,s=effect(w)
            out.append(dict(env=env,eps=eps,key=k,rho=r,spread=s,scale=c))
        print(env,eps,{q['key']:round(float(q['rho']),3) for q in out[-len(d):] if q['key'] in ['slope','whole','cross','odd','glswhole','gwhole','universal','ten']},flush=True)
        save('response_dev',out)
if __name__=='__main__':run()
