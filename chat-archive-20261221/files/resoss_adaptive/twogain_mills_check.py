"""Test the prior band, polar divergence, weak score and derivative at theta=0."""
from twogain_mills import *
import duoinit_core as core
from period_core import draws
from duo_physics import labels
from scipy.integrate import quad
from scipy.special import log_ndtr
def quadrature():
    rows=[]
    for s in (.005,.03,.12,.33):
        for a in (-60.,-12.,-3.,0.,.2,1.,10.,45.):
            mu=LO+s*a if a<=0. else HI+s*a
            for r in (LO+.001,.5*(LO+HI),HI-.004):
                z=(r-mu)/s
                lo=(LO-mu)/s;hi=(HI-mu)/s
                f=lambda u:mu+s*u
                m=min(hi,max(0.,lo))
                core=lambda u:f(u)*np.exp(.5*(m*m-u*u))
                rule=lambda g,a,b:quad(g,a,b,epsabs=1.e-13,epsrel=1.e-12,limit=200)[0]
                center=rule(lambda q:q*core(q),lo,hi)/rule(core,lo,hi)
                g=lambda q:f(q)*np.exp(.5*(z*z-q*q))*(center-q)/r
                expect=rule(g,lo,z)if z<=0. else -rule(g,z,hi)
                k,D,C=flux(*[np.asarray([v])for v in (r,mu,s)])
                vals=dict(s=s,a=a,r=r,center=abs(center-C[0]),kernel=abs(expect-k[0]))
                rows.append(vals)
    print('tails',max(z['center']for z in rows),max(z['kernel']for z in rows))
    assert max(z['kernel']for z in rows)<5.e-8
    save('twogain_mills_quad',rows)
def trace(x,h,t,e):
    v1,v2,D=field(x,t,e)
    div=np.zeros_like(D)
    for j in range(2):
        for i in (1.,1j):
            d=np.zeros_like(x)
            d[:,j]=h*i
            def f(x):
                a,b,c=field(x,t,e)
                return (np.conj(i)*(a+b)[:,j]).real
            div+=(f(x+d)-f(x-d))/(2.*h)
    return abs(div-D).max(),abs(D).max()
def check():
    rows=[]
    for m in (1,2,3):
        for tau in (.0025,.03,.12,.72):
            key=2608555000+m*50000+int(tau*10000)
            d=draws(512,12,m,key)
            t=np.random.default_rng(key+100).uniform(-AMP,AMP,(len(d[0]),2))
            y=labels(d,m,t,tau,fast=True)[0]
            x=(d[0]-1j*d[1])/np.sqrt(2.)
            e=estimates(d,m,y,tau,moving=True)
            independence=estimates((d[1],d[0])+d[2:],m,y,tau,moving=True)
            assert all(np.array_equal(v,independence[k])for k,v in e.items())
            ed=1.e-6
            good=np.min(np.minimum(abs(x)-LO,HI-abs(x)),1)>2.*ed
            er,s=trace(x[good],ed,t[good],{k:v[good]for k,v in e.items()})
            bd=0.
            for r in (LO,HI):
                a,b,c=field(r*x/abs(x),t,e)
                bd=max(bd,abs((x.conj()[:,:,None]*(a+b)).real).max())
            law=core.static_law(d,m,y,tau)
            z=tilt(law,e)
            # Direct differentiation in high-coverage records.
            mu=e['intercept'];sg=e['sigma'];vel=e['velocity']
            def shift(h):
                w=mu-h*vel
                l=(LO-w)/sg;u=(HI-w)/sg
                r=np.where(l>0.,log_ndtr(-l),log_ndtr(u))
                a=np.where(l>0.,log_ndtr(-u),log_ndtr(l))
                A,B=boundary(l,u)
                return np.log(w+sg*(A-B))+r+np.log(-np.expm1(a-r))
            h=1.e-4
            plus=shift(h);neg=shift(-h)
            g=(plus-neg)/(2.*h)
            H=(2.*shift(0.)-plus-neg)/(h*h)
            gerr=abs(z['s']-law['s']-g).max()
            herr=abs(np.diagonal(z['H']-law['H'],axis1=1,axis2=2)-H).max()
            print(m,tau,er,s,bd,gerr,herr,flush=True)
            assert er<1.e-5 and bd<1.e-8 and gerr<1.e-5 and herr<1.e-4
            rows.append(dict(m=m,tau=tau,n=good.sum(),div=er,maxdiv=s,boundary=bd,d1=gerr,d2=herr))
    save('twogain_mills_check',rows)
if __name__=='__main__':quadrature();check()
