"""Post-hoc single-thread timing and sensitivity to the full-source method."""
from origin_fit import *
from paired_stats import adjust
from scipy.stats import binomtest,ttest_1samp
TIMED=['origin','reduced','oldall','incumbent','teacher','rb8','hard8']
def prepare(case,key):
    from efficiency_data import draws,shape_stats,bounded,proxies
    import origin_supervise as sp
    from rbteacher import teacher_law,conditional_gate,posterior_mean
    import period_tangent_bound as pt
    from origin_minimum import labels
    from efficiency_data import fast,mask
    m,i,u=case
    s=seed(*case)
    tau=TGRID[i]
    bags=[]
    count=SPECS[key]['n']
    for j in range(0,count,256):
        d=draws(256,K,m,s+j//256)
        t=coupling(np.random.default_rng(s+1000+j//256).normal(size=256))[0]
        if key in ('rb8','hard8','teacher'):
            y,q,_=bounded.simulate(d,m,t,tau)
            if key=='hard8':w=polynomials(t/AMP,6)[0][:,:2]
            if key=='rb8':
                p=shape_stats(d[7],q,d[3],d[2],m,t,tau)
                w=posterior_mean(p)[:,:2]
            if key=='teacher':w=posterior_mean(sp.static_law(d,m,y,tau))[:,:2]
        else:
            if key=='origin':
                y,z=sp.op.labels(d,m,t,tau)
                L=z['origin']
            elif key=='oldall':y,L=pt.generate(d,m,t,tau,mode='all')
            elif key=='reduced':y,L=labels(d,m,t,tau)
            elif key=='incumbent':
                y,a,F,c,peak=fast.parts(d,m,t,tau)
                v=pt.resonant_speed(d,m,y,tau)
                last=d[8][:,-1,:,-2:].sum(2)
                last[mask(d),1]=0.
                L=F+np.einsum('nkl,nkl->n',c,v)-np.einsum('ni,ni->n',last,v[:,-1])
            else:raise KeyError(key)
            law=(sp.static_law if key in ('origin','reduced')else teacher_law)(d,m,y,tau)
            V=-law[:,1]
            if key=='incumbent':V=np.maximum(V,proxies(d,m,tau)['energy'])
            B=conditional_gate(law,V)[:,:2]
            P,Q=polynomials(t/AMP,6)
            w=P[:,:2]+(B@(AMP*L[:,None]*Q-P)[...,None])[...,0]
        bags.append((y,w))
    return pr.features(np.concatenate([b[0]for b in bags]),m,tau),np.concatenate([b[1]for b in bags])
def schedule():
    for u in range(len(TIMED)):
        combos=[(m,i,u)for m in (1,2,3)for i in (1,3)]
        for j in np.random.default_rng(1952210000+u).permutation(len(combos)):
            c=combos[j]
            order=np.random.default_rng(1952220000+j.item()).permutation(TIMED)
            for key in np.roll(order,u).tolist():yield c,key
def run(phase):
    if phase=='fit':
        import torch
        torch.set_num_threads(1)
        tr=read_data((1,1,0),True)
        for k in TIMED:net.fit(tr,seed=1952300002,**SPECS[k])
    elif phase=='prep':
        for k in TIMED:prepare((1,1,0),k)
    else:raise KeyError(phase)
    rows=[];last=None
    for c,key in schedule():
        if c!=last:
            tr=read_data(c,True)
            ref=load(models(*c))
            last=c
        start=time.perf_counter();cpu=time.process_time()
        if phase=='prep':x,t=prepare(c,key)
        else:cfg=net.fit(tr,seed=seed(*c)+5000,**SPECS[key])
        w=time.perf_counter()-start;dt=time.process_time()-cpu
        if phase=='prep':
            n=len(t)
            err=max([abs(x[k]-tr['y'][k][:n]).max()for k in x]+[abs(tr['label_'+SPECS[key]['key']][:n]-t).max()])
        else:
            err=max(abs(ref[key][k]-cfg[k]).max()for k in ['w0','b0','w1','b1','w2','b2'])
        assert err<1.e-7,(key,err)
        rows.append(dict(m=c[0],i=c[1],u=c[2],key=key,wall=w,cpu=dt,err=err))
        if len(rows)%len(TIMED)==0:
            print(c,len(rows),flush=True)
            save('origin_budget_'+phase,rows)
def report():
    rows=[]
    a=table('origin_budget_prep');b=table('origin_budget_fit')
    assert len(a)==len(b)==len(TIMED)**2*6
    for x,y in zip(a,b):
        assert all(x[k]==y[k]for k in ('m','i','u','key'))
        rows.append(dict(m=int(x['m']),i=int(x['i']),u=int(x['u']),key=x['key'],prepare=float(x['wall']),fit=float(y['wall']),
                         total=float(x['wall'])+float(y['wall']),cpu=float(x['cpu'])+float(y['cpu'])))
    out=[]
    for m in (1,2,3):
        for i in (1,3):
            for k in TIMED:
                get=lambda key,v:np.asarray([z[v]for z in rows if z['key']==key and z['i']==i and z['m']==m])
                a={'m':m,'i':i,'tau':TGRID[i],'key':k}
                for v in ('prepare','fit','total','cpu','relative'):
                    x=get(k,v)if v!='relative'else get(k,'total')/get('origin','total')
                    a[v+'_q1'],a[v],a[v+'_q3']=np.quantile(x,[.25,.5,.75])
                out.append(a)
            print(m,i,*[round(z['total'],4)for z in out[-len(TIMED):]])
    save('origin_budget_summary',out)
def extra():
    r=table('origin_runs')
    pairs=[]
    ref=['minimum','oldall','all_own','incumbent','joint','teacher','hard8','hard8Long','hard8Short','rb8','rb8Short','analytic']
    for m in (1,2,3):
        for i,tau in enumerate(TGRID):
            group=[g for g in r if int(g['m'])==m and int(g['i'])==i]
            for metric in ('joint','hard','origin','mse_joint','mse_hard'):
                for name in ('origin','reduced'):
                    for k in ref:
                        get=lambda q:np.array([float(z[metric])for z in group if z['key']==q])
                        x=get(name)-get(k)
                        assert len(x)==24
                        a,b,c=ci(x)
                        pairs.append(dict(m=m,i=i,tau=tau,key=name,metric=metric,other=k,delta=a,lo=b,hi=c,wins=int((x>0.).sum()),
                          primary=int(metric=='joint'),p=ttest_1samp(x,0.).pvalue,holm='',holm_sensitivity=''))
    assert adjust(pairs)==288
    for q in ('hard','origin','mse_joint','mse_hard'):
        z=[dict(row,primary=1)for row in pairs if row['metric']==q]
        assert adjust(z)==288
        for u,v in zip(z,[r for r in pairs if r['metric']==q]):v['holm_sensitivity']=u['holm']
    save('origin_budget_pairs',pairs)
    for name in ('origin','reduced'):
        for k in ref:
            a=[z for z in pairs if z['key']==name and z['primary'] and z['other']==k and z['holm']<.05]
            print(name,k,*[sum(z['delta']*s>0. for z in a)for s in (1,-1)])
if __name__=='__main__':
    if sys.argv[1]=='extra':extra()
    elif sys.argv[1]=='report':report()
    else:run(sys.argv[1])
