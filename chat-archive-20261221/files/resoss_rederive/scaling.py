"""Quadrature via sign and block-order symmetry. Permute whole 32-kick cells only."""
from validate import *
class Replay(np.random.Generator):
    def __init__(self,table,sign,rev):
        super().__init__(np.random.PCG64(42))
        order=np.array([0,1,3,2,7,6,5,4] if rev else list(range(8)))
        self.table=table;self.sign=sign;self.index=0;self.order=order
    def standard_normal(self,size):
        k,l=divmod(self.index,32)
        self.index+=1
        y=self.table[self.order[k],l]
        assert y.shape==size
        return self.sign*y
def test():
    n=3072
    p=gen.setup(n,921781);p['kappa'][:]=.65;p['nonlinear'][:]=True
    table=np.random.default_rng(932114).standard_normal((8,32,n,4))
    log=[]
    def inner(x,y):
        return ((x.conj()*y).real).sum((1,2))
    for eps in (.06,.02,.005,.001,.0002,.00004,.000008):
        rr={};y={};b={};vv={};paired={}
        for sign,rev in [(1,False),(-1,False),(1,True),(-1,True)]:
            k=sign*(-1 if rev else 1)
            args=lambda:Replay(table,sign,rev)
            F0=F(true_path(p,args(),eps),p['sigma'][:,None])
            for mode in ('step','linear'):
                a,bt,_,_,pt,_=old_shift(p,args(),eps,base=mode,practical=mode=='step',extras=True)
                if mode not in b:
                    b[mode]=bt
                    if mode=='step':paired[mode]=pt
                assert np.max(abs(bt-k*b[mode]))<1.e-11
                rr[mode]=rr.get(mode,0.)+(F0+a)*(.25*k)
        for mode,r in rr.items():
            bb=inner(b[mode],b[mode])
            x=inner(r,b[mode])
            ratio=x.mean()/bb.mean()
            se=(x-ratio*bb).std(ddof=1)/np.sqrt(n)/bb.mean()
            row=dict(eps=eps,mode=mode,bridge_energy_per_eps3=bb.mean()/eps**3,
                     slope=ratio,mc_se=se,corr_gain_over_bridge=2*ratio-1,
                     wrong_gain_over_bridge=-2*ratio-1,paired_rel_rms='')
            if mode=='step':
                d=b[mode]-paired[mode]
                row['paired_rel_rms']=np.sqrt(inner(d,d).mean()/bb.mean())
            print(*row.values(),flush=True)
            log.append(row)
        save('scaling',log)
if __name__=='__main__':test()
