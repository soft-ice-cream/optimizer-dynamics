"""Post-hoc, fresh starts. Fix the step proxy path. Only vary the continuation in the odd part."""
from confirm import *
from cost import fast
def run():
    cases=('step','average','undamped','3','8')
    out=[];n=256;r=24
    tests=[design(8192,s,bool(i),True) for i,s in enumerate(TESTS)]
    for stress in (0,1):
        for block in range(6):
            seed=8429100+stress*4000+block*100
            p0,d,g,x,rot,tape=design(n,seed,stress)
            ix=np.repeat(np.arange(n),r)
            p=rows(p0,ix)
            L=fit_map(x)
            G=gram_slices(d,g,tape)
            t=time.perf_counter()
            y=F(true_path(p,seed+3,.06),p['sigma'][:,None])
            forward=time.perf_counter()-t
            compar={}
            for key in cases[::1-2*(block%2)]:
                t=time.perf_counter()
                a=fast(p,seed+3,anti=key!='step',method=key)
                dt=time.perf_counter()-t
                compar[key]=a
                M=(y+a).reshape(n,r,4,3)*rot[:,None]
                z=flat(M)
                z-=z.mean(1,keepdims=True)
                gv=((z@G)*z).sum((1,2))/(r-1)
                w=fit(M,d,g,L)
                _,v,_=score(w,tests[stress])
                out.append(dict(stress=stress,block=block,seed=seed,method=key,
                   forward=forward,seconds=dt,noise=v,grad=gv.mean(),
                   shared=gv[p0['shared']].mean(),separate=gv[~p0['shared']].mean()))
            assert np.max(abs((compar['average']-compar['undamped'])[p['shared']]))<1.e-11
            print(stress,block,flush=True)
            save('ablation',out)
if __name__=='__main__':run()
