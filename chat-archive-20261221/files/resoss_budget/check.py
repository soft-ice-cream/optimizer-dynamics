"""Replays, marginal laws, gradients, small-epsilon behavior and no-resonance subgroup."""
from experiment import *
from bridge import true_path,cell
from cost import fast
def test():
    seed=94015;n=128;eps=EPS
    v={};p=setup(n,seed)
    x,rec=high(p,seed+1,eps,H,True)
    assert np.array_equal(x,gen.simulate(p,seed+1,frames=H+1))
    w,r=couple(p,rec,eps);wf,rf=couple(p,rec,eps,'fourier')
    oldrng=np.random.default_rng(seed+1)
    ans=[]
    for i in range(H):
        a,b,c=cell(p,oldrng,eps)
        s,be=iso(p,eps)
        ans.append([abs(w[i]-a).max(),abs(r[i]*np.exp(1j*p['delta'][:,None]*[0.,eps])-b).max(),
             abs(wf[i]-s*(c[:,:2]+1j*c[:,2:4])).max()])
    v['projection_replay']=float(np.max(ans))
    for k in ('step','anti'):
        y=future(p,x[:,-1],seed,eps,k)
        arg=expose(p,x[:,-1])
        ref=F(true_path(arg,seed+3,eps),p['sigma'][:,None])+fast(arg,seed+3,k=='anti')
        v['high_'+k]=float(abs(y-ref).max())
    z=x+noise(p,seed+2,12)
    d,g,rot,tape=model(z);d1,g1,_,rot1,_=readout.context(z,cache=True)
    v['net']=float(max(abs(rot1-rot).max(),abs(g-g1).max(),abs(d-d1).max()))
    for m in LOW:
        (a,b),(s,t)=sample(n,seed,False,'step',m)
        if s is None:s=a
        v['mean_'+m]=float(abs(batch(n,seed,False,'step',m,.82)
                     -(gradient((a,b),True)-.82*gradient((s,t),True)).mean(0)).max())
    sel=~p['nonlinear']
    v['zero_coupling']=float(np.max(abs((low_path(p,w,r,eps,'none')-low_path(p,w,r,eps,'avg'))[sel])))
    # Directional finite differences of the true scalar objective, including the parameter dictionary order.
    def loss():
        d,g,u,_=model(z)
        A,B,C=(y*u).transpose(2,0,1)
        return (1.+abs(d)**2+abs(g)**2+2*(d.conj()*(g*A-B)-g.conj()*C).real).mean()
    j=gradient((z,y))
    rng=np.random.default_rng(7812)
    vs=[]
    for k in range(6):
        u=rng.normal(size=j.shape);delta=pack(u);h=1.e-6
        def f(h):
            for key in W:W[key][:]=DEFAULT[key]+h*delta[key]
            return loss()
        vs.append(abs((f(h)-f(-h))/(2*h)-j@u));select('old')
    v['fd']=float(max(vs))
    assert v['fd']<1.e-6 and max(a for k,a in v.items() if k!='fd')<1.e-11
    v['fourier_8_marginal']=float(max(np.max(abs(q@q.T-np.eye(8))) for q in MATCH))
    rng=np.random.default_rng(85719)
    # The exact conditional Gaussian law is shown analytically. Check iid innovations within and across cells.
    p=setup(3072,97103)
    z,rec=high(p,97104,eps,4,True)
    vscale,beta=iso(p,eps)
    for style in ['white','fourier']:
        ww,rr=couple(p,rec,eps,style)
        bar=np.stack(rec).reshape(4,S,len(vscale),4)[:,:,:,2:].sum(1)/np.sqrt(S)
        assert np.max(abs(np.exp(1j*beta*bar)-rr))<1.e-12
        for common in (0,1):
            ev=np.concatenate([ww.real/vscale,ww.imag/vscale,bar[:,:,:2-common]],2)
            flat=ev[:,p['shared']==common].transpose(1,0,2).reshape((p['shared']==common).sum(),-1)
            cov=np.cov(flat,rowvar=False)
            v[style+'_max_cov_err_'+str(common)]=float(abs(cov-np.eye(len(cov))).max())
            assert np.max(abs(cov-np.eye(len(cov))))<.19
    print(v)
    (OUT/'checks.json').write_text(json.dumps(v,indent=2))
def scaling():
    out=[]
    for i in range(4):
        n=384;seed=9810010+i*100
        p=setup(n,seed)
        for eps in [.06,.015,.00375,.0009375,.000234375]:
            z,rec=high(p,seed+1,eps,H,True)
            e=noise(p,seed+2,12)
            y=future(p,z[:,-1],seed,eps,'step')
            j=gradient((z+e,y),True)
            for kind in ('avg','none','avg_f','d3','d8','mc8','mc8_match','true'):
                s,t=low(p,seed,eps,kind,rec,z)
                q=gradient((s+e,t),True)
                for enabled in (0,1):
                    mask=p['nonlinear']==enabled
                    d=center((j-q)[mask])
                    out.append(dict(i=i,eps=eps,mode=kind,coupled=enabled,n=len(d),
                          history=(abs(s-z)**2)[mask,-1].sum(1).mean(),gap=dot(d,d),
                          mse=((j-q)[mask]**2).sum(1).mean()))
    save('scaling',out)
if __name__=='__main__':test();scaling()
