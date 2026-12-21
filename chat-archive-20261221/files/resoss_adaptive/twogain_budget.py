"""Single-thread warmed computation, no disk or compilation. Paired seeds and rotates order."""
from twogain_fit import *
from duo_shared import prepare
from duo_challenger_base import pick
TIMED=['full','light','light4','hard','hard4','hard8','rb','rb4','rb8']
def schedule():
    for u in range(len(TIMED)):
        for m in np.random.default_rng(2640000000+u).permutation([1,2,3]):
            seq=np.random.default_rng(2640000100+int(m)).permutation(TIMED)
            for key in np.roll(seq,u).tolist():yield int(m),u,key
def compare(cfg,t):
    err=max(abs(t['%s%d'%(k,n)]-cfg['%s%d'%(k,n)]).max() for k in ('w','b')for n in range(3))
    return err
def once(m,u,k,phase,tr,ref):
    s=seed(m,u)
    mode=SPECS[k]['k']
    n=SPECS[k]['n']
    # Slice separately for each case, to avoid overhead from invisible larger training pools.
    if tr is not None:
        a=dict(tr,raw=pick(tr['raw'],slice(n)),y=pick(tr['y'],slice(n)))
    start=time.perf_counter();cpu=time.process_time()
    if phase=='prep':
        g=build(n,m,s,mode)
    elif phase=='fit':
        model=train_model(a,k,s+5000)
    else:raise ValueError(phase)
    wall=time.perf_counter()-start
    cp=time.process_time()-cpu
    if tr is None:return
    if phase=='prep':
        err=max(abs(g['label_'+mode]-tr['label_'+mode][:n]).max(),
            max(abs(g['y'][v]-a['y'][v]).max()for v in a['y']))
    else:err=compare(model,ref[k])
    if err>1.e-8:raise ArithmeticError((m,u,k,phase,err))
    return dict(m=m,u=u,key=k,n=n,wall=wall,cpu=cp,err=err)
def run(phase):
    if phase=='fit':
        import torch
        torch.set_num_threads(1)
    for k in TIMED:
        if phase=='prep':once(2,0,k,phase,None,None)
        else:once(2,0,k,phase,data(2,0),load(model_path(2,0)))
    rows=[];prev=None
    for m,u,k in schedule():
        if (m,u)!=prev:
            tr=data(m,u)
            ref=load(model_path(m,u))
            prev=m,u
        rows.append(once(m,u,k,phase,tr,ref))
        if len(rows)%len(TIMED)==0:
            save('twogain_budget_'+phase,rows)
            print(m,u,len(rows),round(sum(v['wall'] for v in rows[-len(TIMED):]),2),flush=True)
def report():
    rows=[]
    a=table('twogain_budget_prep');b=table('twogain_budget_fit')
    assert len(a)==len(b)==len(TIMED)**2*3
    for x,y in zip(a,b):
        assert all(x[k]==y[k]for k in ('m','u','key','n'))
        rows.append(dict(m=int(x['m']),u=int(x['u']),key=x['key'],n=int(x['n']),
             prepare=float(x['wall']),fit=float(y['wall']),total=float(x['wall'])+float(y['wall']),
             cpu=float(x['cpu'])+float(y['cpu'])))
    out=[]
    for m in (1,2,3):
        for k in TIMED:
            get=lambda key,v:np.asarray([z[v]for z in rows if z['key']==key and z['m']==m])
            a={'m':m,'key':k,'n':SPECS[k]['n']}
            for v in ('prepare','fit','total','cpu','relative'):
                x=get(k,v)if v!='relative'else get(k,'total')/get('full','total')
                a[v+'_q1'],a[v],a[v+'_q3']=np.quantile(x,[.25,.5,.75])
            out.append(a)
        print(m,*[round(z['total'],4)for z in out[-len(TIMED):]])
    save('twogain_budget_summary',out)
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:run(sys.argv[1])
