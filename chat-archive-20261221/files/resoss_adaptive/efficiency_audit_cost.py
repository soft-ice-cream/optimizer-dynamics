"""Post-hoc physical-stage cost sensitivity to storing unused trajectory arrays.

The ordinary and path-integrated baselines only require the signal and, in
the latter case, two joint-path sufficient statistics. Fuse those calculations.
Preserve the same innovation draws, physical arithmetic, output features and
network targets. Cost of the optimizer is read separately from historical data.
"""
from common import ROOT,np,save,table,time
from math import cos,sin,sqrt,exp,pi
from numba import njit
from period_core import S,TAU,draws,quadrature
from period_bounded import derivatives
from posterior_gate import AMP,coupling
from period_readout import features
from rbteacher import posterior_mean
from efficiency_data import build

@njit
def lean(q0,p0,F,gam,det,nu,sig,xi,c,err,theta,m,coef,need):
    n,K=xi.shape[:2]
    h=TAU/(K*S)
    y=np.zeros((n,K,2),np.complex128)
    curve=np.zeros((n,3))
    q=np.empty(2);p=np.empty(2);a=np.empty(2);b=np.empty(2)
    for i in range(n):
        H=0.;D=0.
        for l in range(2):
            q[l]=q0[i,l];p[l]=p0[i,l]
            a[l]=exp(-2*gam[i,l]*h)
            b[l]=sqrt(F[i,l]*(1.-a[l]*a[l]))
        for k in range(K):
            for l in range(2):
                y[i,k,l]=sig[i,l]*complex(err[i,k,l,0],err[i,k,l,1])
            for j in range(S):
                f=derivatives(q[0],q[1],m)
                h0=.5*h if k==0 and j==0 else h
                r=0.;s=0.
                for l in range(2):
                    y[i,k,l]+=complex(coef[l,0,j],coef[l,1,j])*q[l]
                    d=-h0*a[l]/b[l]*f[l]
                    e=xi[i,k,l,j]
                    if need:
                        r+=d*e
                        s+=d*d
                    u=e+theta[i]*d
                    angle=2*pi*(1 if l==0 else m)/S+h*det[i,l]+sqrt(h)*nu[i,l]*c[i,k,l,j]
                    x=cos(angle);v=sin(angle)
                    p1=a[l]*p[l]+b[l]*u
                    q[l],p[l]=x*q[l]+v*p1,x*p1-v*q[l]
                H+=r;D+=s
        curve[i,0]=H+theta[i]*D
        curve[i,1]=-D
    return y,curve

def small(n,m,seed,need):
    obs=[];target=[]
    for i in range(n//256):
        d=draws(256,12,m,seed+i)
        z=np.random.default_rng(seed+1000+i).standard_normal(256)
        t,r=coupling(z)
        y,p=lean(*d,t,m,quadrature(m),need)
        obs.append(y)
        x=t/AMP
        target.append(posterior_mean(p,2)if need else np.column_stack([x,1.5*x*x-.5]))
    y=np.concatenate(obs)
    control=np.vstack(target)
    if not (np.isfinite(y).all() and np.isfinite(control).all()):
        raise ArithmeticError('Nonfinite lightweight baseline')
    return {'y':features(y,m),'target':control}

ORDER=['local','hard4','hard4_light','rb4','rb4_light']
def option(k,m,s,n=4096):
    if k.endswith('_light'):
        return small(n,m,s,k.startswith('rb'))
    x={'local':('fc','local'),'hard4':('plain','hard'),'rb4':('raw','rb')}
    mode,name=x[k]
    a=build(n//2 if k=='local'else n,m,s,mode)
    return {'y':a['y'],'target':a['label_'+name][:,:2]}

def run():
    costs={(int(d['m']),int(d['u']),d['key']):float(d['wall'])for d in table('efficiency_time_fit')}
    rows=[]
    # Ten repetitions, balanced twice over five possible launch positions.
    for k in ORDER:
        option(k,2,1961000000,512)
    for u in range(10):
        for m in np.random.default_rng(1961000001+u).permutation([1,2,3]).tolist():
            seq=np.random.default_rng(1961000015+10*m+u//5).permutation(ORDER)
            s=1770000000+2500000*m+70000*u
            results={}
            for j,k in enumerate(np.roll(seq,u%5).tolist()):
                start=time.perf_counter_ns()
                cpu=time.process_time_ns()
                d=option(k,m,s)
                elapsed=(time.perf_counter_ns()-start)*1.e-9
                process=(time.process_time_ns()-cpu)*1.e-9
                base=k.split('_')[0]
                cost=costs[m,u,base]
                results[k]=d
                rows.append(dict(m=m,u=u,position=j,key=k,wall=elapsed,cpu=process,historical_fit=cost,
                                 combined_estimate=elapsed+cost,max_y_error=0.,max_label_error=0.,float32_changed=0))
            for r in rows[-5:]:
                k=r['key']
                if not k.endswith('_light'):continue
                d=results[k];ref=results[k.split('_')[0]]
                r['max_y_error']=max(abs(d['y'][a]-v).max()for a,v in ref['y'].items())
                r['max_label_error']=abs(d['target']-ref['target']).max()
                r['float32_changed']=int(np.sum(d['target'].astype('f4')!=ref['target'].astype('f4')))
                assert r['max_y_error']<1.e-9 and r['max_label_error']<1.e-11
            print(u,m,round(sum(r['wall']for r in rows[-5:]),2),flush=True)
    save('efficiency_audit_cost',rows)
    summary=[]
    for m in (1,2,3):
        for k in ORDER:
            a=[r for r in rows if r['m']==m and r['key']==k]
            ref=[r for r in rows if r['m']==m and r['key']=='local']
            assert [r['u']for r in a]==[r['u']for r in ref]==list(range(10))
            g=dict(m=m,key=k,float32_changed=sum(r['float32_changed']for r in a))
            for kind in ('wall','cpu','combined_estimate'):
                left=np.array([r[kind]for r in a])
                right=np.array([r[kind]for r in ref])
                g[kind]=np.median(left)
                g[kind+'_relative']=np.median(left/right)
            summary.append(g)
            print(m,k,round(g['combined_estimate_relative'],4),g['float32_changed'],flush=True)
    save('efficiency_audit_cost_summary',summary)

if __name__=='__main__':
    run()
