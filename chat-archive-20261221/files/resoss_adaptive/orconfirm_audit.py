"""Independent audit of earlier origin_* runs. No calls to origin_evaluate or origin_report."""
from orconfirm_report import *
from common import save,table
from scipy.special import log_ndtr,dawsn
ORDER=('joint','hard','origin','mse_joint','mse_hard','mse_origin','coverage90','KS','posterior_abs','mae')
OLDREF=('joint','oldall','incumbent','reduced','teacher','rb8','hard8','analytic')
OLDKEYS=('origin',*OLDREF,'minimum')

def prior_seed(c):
    m,i,u=c
    return 1910000000+10000000*i+2500000*m+50000*u
def oldfile(c):
    return ROOT/'origin_cache'/('sample_'+key(c))
def oldwt(c):
    return ROOT/'origin_models'/key(c)
def stats():
    # Directly use complete seed-indexed records. Check the 96 old primary
    # comparisons, five sensitivity families and 288 post-hoc tests.
    raw=table('origin_runs')
    rec={(int(z['i']),int(z['m']),int(z['u']),z['key']):z for z in raw}
    assert len(rec)==len(raw)==len(DESIGN)*27
    rows=[]
    for source in ('origin_comparison','origin_budget_pairs'):
        summary=table(source)
        for metric in ORDER[:6]:
            scope=[z for z in summary if z['metric']==metric and
                    (source=='origin_budget_pairs' or z['other']in OLDREF)]
            if not scope:continue
            target_holm='holm' if source=='origin_comparison'or metric=='joint' else 'holm_sensitivity'
            tab=[]
            for z in scope:
                i,m=int(z['i']),int(z['m'])
                def readone(k,u):return float(rec[(i,m,u,k)][metric])
                d=np.array([readone(z['key'],u)-readone(z['other'],u)for u in range(R)])
                tab.append(dict(i=i,m=m,key=z['key'],other=z['other'],**tests(d)))
            assert len(tab)==(96 if source=='origin_comparison' else 288)
            holm(tab)
            holm(tab,'sign','holm_sign')
            holm(tab,'flip','holm_flip')
            for x,y in zip(tab,scope):
                err=max(abs(x[k]-float(y[k]))for k in ('delta','lo','hi','p'))
                e=abs(x['holm']-float(y[target_holm]))
                es=abs(x['holm_sign']-float(y['holm_sign']))if y.get('holm_sign','')else 0.
                assert x['plus']==int(y.get('wins',y.get('plus')))
                assert max(err,e,es)<1.e-10
                rows.append(dict(source=source,metric=metric,**x,error=err,holm_error=e,sign_error=es))
    save('orconfirm_audit_pairs',rows)
    for sc,k in [('origin_comparison','origin'),('origin_budget_pairs','reduced')]:
        pick=[r for r in rows if r['source']==sc and r['metric']=='joint' and r['key']==k and
              (k=='origin'or r['other']=='minimum')]
        for fld in ('holm','holm_sign','holm_flip'):
            print(sc,k,fld,*[sum(r[fld]<.05 and s*r['delta']>0 for r in pick)for s in (1,-1)])
    print('Largest pairwise discrepancy',max(max(v['error'],v['holm_error'],v['sign_error'])for v in rows))

def reports():
    blocks={}
    for c in DESIGN:
        m,i,u=c
        d=load(ROOT/'origin_scores'/key(c))
        assert tuple(d['metrics'])==ORDER and int(d['seed'])==prior_seed(c)
        names=list(d['names'])
        assert names[0]=='origin' and names[-1]=='analytic'
        tags=list(d['tags'])
        b=blocks.setdefault((i,m),{})
        for field in ('stat','probe','cov','cost','second'):
            b.setdefault(field,[]).append(d[field])
    for b in blocks.values():
        for k,v in b.items():b[k]=np.stack(v)
    record=[]
    for name in ('comparison','means','weak','alternate','moment','second'):
        raw=table('origin_'+name)
        family=[]
        for r in raw:
            i,m=int(r['i']),int(r['m'])
            b=blocks[i,m]
            x=b['stat']
            err=0.
            if name=='comparison':
                j=names.index(r['other']);k=ORDER.index(r['metric'])
                v=x[:,0,k]-x[:,j,k]
                if k<6:
                    C=b['cov'][:,k]
                    sd=np.sqrt(np.maximum(0.,(C[:,0,0]+C[:,j,j]-2.*C[:,j,0]).mean())/NTEST)
                    err=max(err,abs(sd-float(r['se_single'])))
            elif name=='means':v=x[:,names.index(r['key']),ORDER.index(r['metric'])]
            elif name=='weak':v=b['probe'][:,int(r['probe'])]
            elif name=='alternate':
                j=names.index(r['other'])
                q=x[:,0]-x[:,j]
                v=q[:,ORDER.index(r['a'])]-q[:,ORDER.index(r['b'])]
            elif name=='moment':
                v=b['second'][:,tags.index(r['key'])]
                rt=v/b['second'][:,tags.index('minimum')]
                err=max(abs(a-float(r[k]))for k,a in zip(('relative','rel_lo','rel_hi'),interval(rt)))
            else:
                k=int(r['column'])+2
                v=b['cost'][:,names.index(r['key']),k]/b['cost'][:,names.index('oldall'),k]
            if 'p'in r:
                s=tests(v)
                err=max(err,*[abs(s[k]-float(r[k]))for k in ('delta','lo','hi','p','sign','plus','nz')])
                if name!='comparison' and r.get('primary')=='1':family.append(dict(p=s['p'],ref=float(r['holm'])))
            else:err=max(err,*[abs(a-float(r[k]))for k,a in zip(('mean','lo','hi'),interval(v))])
            assert err<1.e-10,(name,r,err)
            record.append(dict(source='origin_'+name,row=len(record),error=err))
        if family:
            holm(family)
            assert max(abs(x['holm']-x['ref'])for x in family)<1.e-10
        print(name,len(raw),'entries checked')
    print('Report worst error',max(x['error']for x in record))
    save('orconfirm_audit_reports',record)

def analytic_integral(a,h,upper=None):
    """log(.5 integral exp(a t - h t² / 2)) and optionally its mean on [-1,1]."""
    a=a.ravel();h=h.ravel()
    mean=upper is None
    u=np.ones_like(a) if mean else np.broadcast_to(upper.reshape(-1,1),(a.size//2,2)).ravel()
    assert (u>-1.).all() and (u<=1.).all()
    out=np.empty_like(a);mu=np.zeros_like(a)
    small=(abs(h)<.2)|(a*a>200.*abs(h))|(u<-.99999)
    positive=(h>0.)&~small
    negative=(h<0.)&~small
    if positive.any():
        b=a[positive];p=h[positive];t=u[positive]
        std=np.sqrt(p)
        l=(-p-b)/std
        r=(p*t-b)/std
        flip=l>0.
        lower=np.where(flip,-r,l);upper1=np.where(flip,-l,r)
        top=log_ndtr(upper1)
        span=top+np.log(-np.expm1(log_ndtr(lower)-top))
        out[positive]=.5*np.log(.5*np.pi/p)+.5*b*b/p+span
    if negative.any():
        b=a[negative];p=-h[negative];t=u[negative]
        std=np.sqrt(2.*p)
        left=-b+.5*p
        right=t*(b+.5*p*t)
        mx=np.maximum(left,right)
        z=np.exp(right-mx)*dawsn((b+p*t)/std)-np.exp(left-mx)*dawsn((b-p)/std)
        assert (z>0.).all()
        out[negative]=mx+np.log(z/std)
    if mean:
        keep=~small
        b=a[keep];p=h[keep]
        e=.5*(np.exp(b-.5*p-out[keep])-np.exp(-b-.5*p-out[keep]))
        mu[keep]=(b-e)/p
    if small.any():
        idx=np.flatnonzero(small)
        stiff=np.maximum(abs(a[idx]),abs(h[idx]))
        grade=20*2**np.ceil(np.log2(np.maximum(1.,np.sqrt(stiff/12.)))).astype(int)
        for k in np.unique(grade):
            ti,wt,_=rule(int(k))
            r=idx[grade==k]
            step=max(32,160000//int(k))
            for j in range(0,len(r),step):
                sub=r[j:j+step];c=.5*(1.+u[sub,None])
                pts=c*(1.+ti)-1.
                val=pts*(a[sub,None]-.5*pts*h[sub,None])+wt
                mx=val.max(1);w=np.exp(val-mx[:,None]);z=w.sum(1)
                out[sub]=mx+np.log(z*c[:,0])
                if mean:mu[sub]=(w*pts).sum(1)/z
    assert np.isfinite(out).all() and np.isfinite(mu).all()
    return out.reshape(-1,2),mu.reshape(-1,2)
def exact(x,b,theta):
    a=AMP*x['odd'][:,5:7]+b[:,0,None]
    h=AMP**2*x['even'][:,5:7]-3.*b[:,1,None]
    p=np.clip(x['even'][:,8],1.e-12,1.-1.e-12)
    t=theta/AMP
    terms,means=analytic_integral(a,h)
    logw=np.log(np.column_stack([1.-p,p]))
    den=np.logaddexp(*(terms+logw).T)
    numer=analytic_integral(a,h,t)[0]
    F=np.exp(np.logaddexp(*(numer+logw).T)-den)
    avg=AMP*(means*np.exp(terms+logw-den[:,None])).sum(1)
    values=t[:,None]*(a-.5*h*t[:,None])
    hard=np.logaddexp(*(values+logw).T)-den
    assert np.isfinite(F).all()and F.min()>-1.e-10 and F.max()<1.+1.e-10
    return hard,F,avg
def test_integral():
    # Artificial coefficients cover all signs of the effective precision,
    # weak-coupling limits and interior / boundary Gaussian modes.
    h=np.array([-.201,-.5,-2.,-6.,-.1,0.,.001,.1,.2,1.,10.,50.,100.,200.])
    a=np.array([-60.,-12.,-4.,0.,.1,2.,12.,80.])
    aa,hh,qq=np.meshgrid(a,h,np.array([-1.+1.e-6,-.8,.1,.99,1.]),indexing='ij')
    a=aa.ravel();h=hh.ravel();q=qq.ravel()
    a=np.repeat(a[:,None],2,axis=1);h=np.repeat(h[:,None],2,axis=1)
    d=analytic_integral(a,h,q)[0][:,0]
    z,mu=analytic_integral(a,h)
    t,w,_=rule(256)
    def ref(u):
        l=.5*(1.+u)[:,None]
        b=l*(t+1.)-1.
        v=np.exp(b*(a[:,:1]-.5*h[:,:1]*b)+w)*l
        return np.log(v.sum(1)),(v*b).sum(1)/v.sum(1)
    r=ref(q)[0]
    p,m=ref(np.ones_like(q))
    e=max(abs(d-r).max(),abs(z[:,0]-p).max(),abs(mu[:,0]-m).max())
    print('quadratic check',e,flush=True)
    assert e<5.e-10
def check_weights(c,baseline):
    from scipy.special import erf
    m,i,u=c
    d=load(oldfile(c))
    seed=prior_seed(c)
    assert int(d['te_seed'])==seed+12000 and int(d['tr_seed'])==seed
    cfg=load(oldwt(c))
    assert int(cfg['seed'])==seed+5000
    x=d['te_y'];theta=d['te_theta']
    expected=np.concatenate([AMP*erf(np.random.default_rng(seed+13000+j).standard_normal(BATCH)/np.sqrt(2.))for j in range(NTEST//BATCH)])
    assert abs(theta-expected).max()<1.e-13
    j=d['te_label_joint']-pol(theta)
    r=d['te_label_origin']-pol(theta)
    out=[]
    mu0=exact(x,head(x,None),theta)[-1]
    prev=load(ROOT/'origin_scores'/key(c))
    names=list(cfg['keys'])
    assert list(prev['names'])==names and len(names)==27 and tuple(prev['metrics'])==ORDER
    assert int(prev['seed'])==seed
    all_scores=[]
    for k in names:
        conf=cfg.get(k)
        if conf is not None:
            n=int(conf['n'])
            norm=standard({a:b[:n]for a,b in d['tr_y'].items()})
            assert max(abs(v-conf[key]).max()for key,v in norm.items())<1.e-10
            teacher=d['tr_label_'+str(conf['key'])][:n]
            assert abs((teacher*teacher).mean(0)[:2]-prev['cost'][len(out),3:5]).max()<1.e-10
        b=head(x,conf)
        hard,F,mu=exact(x,b,theta)
        se=(mu-theta)**2
        scale=2.*AMP*(mu-mu0)
        z=np.sort(F)
        ks=max((np.arange(1,len(z)+1)/len(z)-z).max(),(z-np.arange(len(z))/len(z)).max())
        a=[np.mean(hard+(b*j).sum(1)),hard.mean(),np.mean(hard+(b*r).sum(1)),
           np.mean(se-scale*j[:,0]),se.mean(),np.mean(se-scale*r[:,0]),
           np.mean((F>=.05)&(F<=.95)),ks,np.mean(abs(mu)),np.mean(abs(mu-theta))]
        ref=baseline[(i,m,u,k)]
        err=abs(np.array(a)-np.array([float(ref[q])for q in ORDER]))
        assert err.max()<1.e-8,(c,k,err)
        all_scores.append(np.column_stack([hard+(b*j).sum(1),hard,hard+(b*r).sum(1),se-scale*j[:,0],se,se-scale*r[:,0]]))
        out.append(dict(m=m,i=i,u=u,key=k,n=len(theta),**dict(zip(ORDER,err))))
    arr=np.stack(all_scores)
    centered=arr-arr.mean(1,keepdims=True)
    cc=(centered.transpose(2,0,1)@centered.transpose(2,1,0))/(len(theta)-1)
    diff=abs(cc-prev['cov']).max()
    v=d['te_check_aux']
    probes=[np.ones_like(theta),theta,theta**2,np.tanh(v[:,0]),v[:,2]-.5,v[:,3]-.09,v[:,4]-.09,np.tanh(v[:,1]),
            v[:,5]-1.,v[:,6],np.tanh(x['odd'][:,0]),np.tanh(x['even'][:,7]),np.tanh(x['analytic'][:,0]),
            np.sin(v[:,6]+v[:,0]),np.cos(v[:,0])]
    score_diff=d['te_score_origin']-d['te_score_joint']
    q=np.stack([a*score_diff for a in probes]+[a*(r-j)[:,h]for h in range(2)for a in [probes[0],*probes[3:]]])
    pe=max(abs(q.mean(1)-prev['probe']).max(),abs((q*q).mean(1)-prev['probe2']).max())
    assert max(diff,pe)<1.e-8,(c,diff,pe)
    for row in out:row.update(cov=diff,probe=pe)
    return out
def run(worker=0,total=1):
    rec={(int(z['i']),int(z['m']),int(z['u']),z['key']):z for z in table('origin_runs')}
    test_integral()
    out=[]
    for j,c in assigned(worker,total):
        out.extend(check_weights(c,rec))
        if j%(12*total)<total:
            print(j,c,len(out),flush=True)
            save(f'orconfirm_audit_weights_{worker}',out)
    save(f'orconfirm_audit_weights_{worker}',out)
    print('Worst discrepancies',{k:max(r[k]for r in out)for k in (*ORDER,'cov','probe')})
if __name__=='__main__':{'pairs':stats,'test':test_integral,'weights':run,'reports':reports}[sys.argv[1]](*map(int,sys.argv[2:]))
