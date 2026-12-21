"""Independent derivative, replay, algebra and antithetic-asymptotic checks."""
from bridge import *
from audit_control.piecewise import shift
from step_control import step
import csv,json,time
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def save(name,records):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader();w.writerows(records)
def check():
    p=gen.setup(128,891113);z=init(p)
    rng=np.random.default_rng(3744)
    noise=.1*(rng.normal(size=(128,4,2))+1j*rng.normal(size=(128,4,2)))
    fields={}
    for mode,kw in [('linear',{'sksteps':0}),('step',{'stepfn':step}),('3',{'sksteps':3}),('8',{'sksteps':8})]:
        old=shift(p,z,np.random.default_rng(5377),noise,**kw)
        new=old_shift(p,5377,base=mode,measurement=noise,practical=True,extras=True)
        fields['replay_'+mode]=float(np.max(abs(old-new[0])))
        assert fields['replay_'+mode]<2e-11
        if mode=='step':
            mask=p['kappa']==0
            assert np.max(abs(new[1][mask]))==0.
            assert max(np.max(abs(new[k][mask])) for k in (2,4))<1e-11
            assert np.max(abs(new[1][:,:2]))==0. and np.max(abs(new[4][:,:2]))==0.
            assert np.max(abs(new[2][:,:1]))==0.
            rb=old_shift(p,5377,base=mode,extras=True)[0]
            fields['rb_reconstruction']=float(np.max(abs(rb+F(new[-1],p['sigma'][:,None,:])-labels(new[-1]+noise)-old)))
            assert fields['rb_reconstruction']<1e-11
    q=rng.normal(size=(128,6));v,B=noise_field(p,z,q)
    zz=z.copy();zz[:6]*=np.array([0,1e-6,1e-3,.01,.02,.04])[:,None]
    def nf(z):return jets(z,p,0*z,N(z,p),0*z)[2]
    h=1.e-6
    vsmall,_=noise_field(p,zz,q)
    expected=(nf(zz+h*vsmall)-nf(zz-h*vsmall))/(2*h)
    j1=coefficient(p,zz,q)
    fields['jet_error']=float(np.max(abs(j1-expected)))
    assert fields['jet_error']<1.e-5
    def fd(z):
        h=1.e-4;d=N(z,p)
        return (F(z+d*h,p['sigma'])-F(z-d*h,p['sigma']))/(2*h)
    h=1.e-4
    fields['two_differences_error']=float(np.max(abs((fd(z+h*v)-fd(z-h*v))/(2*h)-coefficient(p,z,q))))
    assert fields['two_differences_error']<1.e-5
    p['shared'][:]=True
    q[:,:4]=0.
    fields['shared_commutator']=float(np.max(abs(coefficient(p,z,q,'linear'))))
    fields['shared_C_response']=float(np.max(abs(coefficient(p,z,q)[:,2])))
    assert max(fields[k] for k in ('shared_commutator','shared_C_response'))<1.e-10
    # Local seed checks for signs in the six Gaussian directions.
    S=32;u=np.arange(S)
    b=(-1j*np.sqrt(2./S))*np.exp(-2j*np.pi*u[:,None]*K/S)
    fields['fourier_variance']=float(np.max(abs(np.r_[(b.real*b.real).sum(0)-1,(b.imag*b.imag).sum(0)-1,(b.real*b.imag).sum(0)])))
    assert fields['fourier_variance']<1.e-12
    for start,end in ((0,1),(1,2),(2,4),(4,8)):
        w=(start+1+end)*.5-np.arange(start+1,end+1)
        m=end-start
        assert sum(w)==0 and w@w==m*(m*m-1)/12
    print(fields,flush=True)
    (OUT/'identities.json').write_text(json.dumps(fields,indent=2))
def pilot():
    p0=gen.setup(64,782111);p0['kappa'][:]=.65;p0['nonlinear'][:]=True
    p=rows(p0,np.repeat(np.arange(64),64))
    def center(x):
        a=x.reshape(64,64,-1)
        return a-a.mean(1,keepdims=True)
    def var(x):return np.mean(abs(center(x))**2)*64/63
    def ratio(a,b):return np.real(np.mean(center(a)*center(b).conj()))*64/63/var(b)
    res=[]
    for e in [.06,.02,.005,.001,.0002]:
        for method in ['linear','step','3']:
            d=evaluate(p,941113,e,base=method,practical=True)
            r=d['old'];b=d['bridge'];a=d['anti']
            res.append(dict(eps=e,base=method,var=var(r),bridge_var=var(b),bridge_slope=ratio(r,b),
                            anti_slope=ratio(r,a),bridge_gain=1-var(r-b)/var(r),anti_gain=1-var(r-a)/var(r)))
    save('pilot',res)
if __name__=='__main__':check();pilot()
