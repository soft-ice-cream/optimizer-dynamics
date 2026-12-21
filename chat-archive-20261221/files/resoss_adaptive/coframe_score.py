"""Evaluate conditional projections with separate independent replicates."""
from coframe_data import *
def scale(v,a):
    mean,r=invert(v)
    L=a['L']
    u=(L@mean[:,:,None])[:,:,0]
    return u,L@r@L.transpose(0,2,1)
def predict_units(v,base,floor=.02):
    u,r=invert(v)
    var=base+r-outer(u,u)
    s,p=np.linalg.eigh(.5*(var+var.transpose(0,2,1)))
    ok=s.min(axis=1)>=floor
    if not np.all(ok):
        c=p[~ok]
        var[~ok]=(c*np.maximum(s[~ok],floor)[:,None,:])@c.transpose(0,2,1)
    precision=np.linalg.inv(var)
    grad=(precision@u[:,:,None])[:,:,0]
    y=.5*(np.linalg.slogdet(base)[1]-np.linalg.slogdet(var)[1]-inner(u,grad))
    return y,grad,np.linalg.inv(base)-precision,ok
def realized(model,target,base):
    y,grad,A,ok=model
    u,r=invert(target)
    return y+inner(grad,u)+.5*((r+base)*A).sum((1,2))
def risk(v,b,key='harm',compute_raw=True):
    u=v-b[key]
    g=b['gap_'+key]
    mm=inner(u[:,:4],u[:,:4])-inner(g[:,:4],g[:,:4])
    ss=inner(u[:,4:],u[:,4:])-inner(g[:,4:],g[:,4:])
    y,M=scale(u,b);x,P=scale(g,b)
    model=predict_units(v,b['base'])
    out=dict(loss=mm+ss,m1=mm,m2=ss,physical=inner(y,y)-inner(x,x),
          physical2=((M-P)*(M+P)).sum((1,2)),gain=realized(model,b[key],b['base']),
          clip=1.-model[-1],sq=inner(v,v),improve=inner(v,2.*b[key]-v))
    if compute_raw:
        out.update(hard_gain=realized(model,b['raw'],b['base']),res_gain=realized(model,b['res'],b['base']),
                   hard_improve=inner(v,2.*b['raw']-v))
    return out
def norm(x):return np.sqrt(inner(x,x).mean())
def dev(m,i):
    q=load(file(m,i));a=q['train'];b=q['test']
    dev=design(m,i)
    truth=b['harm']
    r=[]
    for k,v in [('base',np.zeros_like(truth)),('micro',b['analytic']),('side',b['side'])]:
        row={name:x.mean()for name,x in risk(v,b).items()}
        r.append(dict(m=m,i=i,K=dev.K,key=k,**row))
    signal=r[0]['loss']
    # E ||T||^2 - E ||target||^2, descriptive training/test average.
    for key in ('raw','anti','lab','micro','zero','nojac','start','static','res','harm','anti_res','anti_harm'):
        r[0][key]=norm(a[key])**2-signal
        for row in r[1:]:row[key]=''
    r[0].update(sat=b['sat'].mean(),peak=b['peak'].max(),sd=norm(b['gap_harm']),rate=norm(b['gap_res']))
    return r
def tab():
    rows=[]
    for m in (1,2,3):
        for i in range(10):
            if not file(m,i).exists():continue
            x=dev(m,i)
            y=x[0];a=y['loss'];b=x[1]['loss'];c=x[2]['loss']
            print(m,i,'noise %.3g %.3g %.3g micro %.3g'%tuple(y[k]for k in ('raw','res','harm','micro')),
                'loss %.4g %.3g %.3g gain %.4g sat %.4g'%(a,b,c,x[2]['gain'],y['sat']),flush=True)
            rows.extend(x)
    if rows:save('coframe_dev_stat',rows)
def check():
    d=Spec()
    z,t=conditions(12,3602800000)
    g,a=setup(z,t,d)
    e,c=draws(12,d,3602800001)
    y=stack(physical(z,t,e,c,d)['end'])
    rows=[]
    for mag in (.1,.3,1.):
        v=mag*np.random.default_rng(3602800002).normal(size=(12,14))
        model=predict_units(v,a['base'])
        value=realized(model,project(y,a),a['base'])
        def ll(v):
            m,C,_=absolute(v,a,.02)
            inv=np.linalg.inv(C)
            return -.5*(np.linalg.slogdet(C)[1]+inner(y-m,(inv@(y-m)[:,:,None])[:,:,0]))
        err=abs(ll(v)-ll(v*0.)-value).max()
        assert err<1.e-9
        row=dict(magnitude=mag,error=err,clip=(~model[-1]).sum())
        print(row);rows.append(row)
    save('coframe_score_check',rows)
if __name__=='__main__':
    if sys.argv[1:]:check()
    else:tab()
