"""Dimensionless variational training and verification on arbitrary numbers of low periods."""
from learn_response import *
import response_solver as rs
import sensor_physics as sp
def unit_system(x,eps):
    # Multiplying the entire variational objective by a positive scalar leaves its minimizer unchanged.
    # The preconditioner diagonal is now expressed in units of thermal slow time.
    y=dict(x)
    rate=.06/eps
    y['C']=rate*x['C'];y['M']=rate*x['M'];y['H']=np.sqrt(rate)*x['H'];y['B']=rate*x['B']
    y['X']=x['X'].copy()
    # The five static covariates precede the four position indicators.
    y['X'][:,:,:,-7]=np.log1p(y['B'])[:,:,None]
    return y
def update(x,w):
    return dict(x,W=w)
def train_path(x,s,stages=2,mode='step',width=32,steps=600):
    w=x['W'];bank=[]
    for j in range(stages):
        z=update(x,w)
        model=fit_layer(z,.06,mode,s+100*j,width=width,steps=steps)
        w=forward(z,model)
        bank.append(model)
    return bank
def apply_path(x,bank):
    w=x['W']
    for model in bank:
        w=forward(update(x,w),model)
        yield w
def save_bank(file,bank):
    vals={str(k)+'__'+key:v for k,model in enumerate(bank) for key,v in model.items()}
    np.savez_compressed(file,stages=len(bank),**vals)
def load_bank(file):
    with np.load(file,allow_pickle=False) as q:
        return [{k.split('__',1)[1]:q[k] for k in q.files if k.startswith(str(i)+'__')}for i in range(int(q['stages']))]
def assess(x,w,g,lam):
    # x and g must be in the original units. Compare each clock separately before mixing.
    a,m=product(x,w);b=g[:,:,2]
    v=quadratic(w,x)
    loss=(v-2*m+b)/b
    frac=m*m/(b*np.maximum(v,1.e-20))
    assert loss.min()>-2.e-8 and frac.max()<1.00000002
    f=score(assemble(a,m,x['log']),lam)
    exact=score(g,lam)
    return dict(excess=loss.mean(),fraction=frac.mean(),ms=((f-exact)**2).mean()/np.mean(exact**2),
        q90=np.quantile(loss,.9),q99=np.quantile(loss,.99),corr=np.corrcoef(f,exact)[0,1])
def physical_series(seed,n,t,eps,lam,stress=False):
    return sp.draw(n,seed,eps,lam,'cpu',stress=stress,periods=t)['raw']
def variants(x,q,bank):
    yield 'trial',x['W']
    for j,w in enumerate(apply_path(q,bank),1):
        yield f'net{j}',w
        yield f'net{j}_proj',rs.project(x,x['W'],w)
    for k in ('diag','block'):
        for name,method in (('pcg',rs.pcg),('gal',rs.galerkin)):
            for n,v in method(x,steps=(0,1,2,3,4,8),pre=k,start='trial').items():
                yield name+'_'+k+str(n),v
def run():
    torch.set_num_threads(1)
    y=sa.draw(4096,1010100000,.06,0.,'off',view='raw')[:,0]
    x=make_data(y,.06)
    bank=train_path(x,1010100100,stages=3)
    save_bank(ROOT/'response_transfer_dev.npz',bank)
    bank=load_bank(ROOT/'response_transfer_dev.npz')
    rows=[]
    for j,(t,eps,stress) in enumerate([(12,.06,False),(6,.06,False),(24,.06,False),(48,.06,False),
                                      (12,.015,False),(12,.06,True),(24,.015,True)]):
        s=1010200000+10000*j
        z=physical_series(s,512,t,eps,.5,stress)
        f=fast_x(z,eps);q=unit_system(f,eps)
        g=grid(z,fetch(z,eps),eps,p=5,physical=True)
        for key,w in variants(f,q,bank):
            rows.append(dict(periods=t,eps=eps,stress=int(stress),key=key,**assess(f,w,g,.5)))
        save('response_transfer_dev',rows)
        print(t,eps,stress,[(r['key'],round(float(r['excess']),4))for r in rows if
            (r['periods'],r['eps'],r['stress'])==(t,eps,stress) and r['key'] in
            ('net1','net2','net3','net2_proj','pcg_diag2','pcg_block1','gal_block2')],flush=True)
if __name__=='__main__':run()
