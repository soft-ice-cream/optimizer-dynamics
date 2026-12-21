from train import *
def budget():
    a=load("timing")
    med={k:np.median([float(z["seconds"]) for z in a if z['task']=='0' and z['method']==k])for k in METHODS}
    steps={k:max(L,int(np.floor(1e-8+stepcount(0)*med['finite']/med[k]/L))*L)for k in METHODS}
    return med,steps
def tune(job):
    med,steps=budget()
    tic=time.perf_counter()
    print(steps)
    rows=[]
    for r in range(20+job,40,4):
        train,val,_=split(0,r)
        for name in METHODS:
            for eta in ADAM if name=='adam' else GRIDS[0]:
                for decay in (False,True):
                    a,b=[run(0,train,val,r,q,name,eta,limit=steps[name],decay=decay)[0]['loss']for q in (0,1)]
                    rows.append(dict(r=r,method=name,eta=eta,decay=int(decay),steps=steps[name],val0=a,val1=b,val=(a+b)*.5))
        save(f'budget_val_{job}',rows)
        print(r,round(time.perf_counter()-tic,2),flush=True)
def test():
    med,steps=budget()
    rows=[a for j in range(4) for a in load(f'budget_val_{j}')]
    assert len(rows)==1600
    result=[]
    for r in range(20,40):
        tr,_,ts=split(0,r)
        for k in METHODS[r%8:]+METHODS[:r%8]:
            sub=[z for z in rows if int(z['r'])==r and z['method']==k]
            assert len(sub)==10
            a=min(sub,key=lambda x:float(x['val']))
            assert int(a['steps'])==steps[k]
            b,_=run(0,tr,ts,r,2,k,float(a['eta']),limit=steps[k],decay=bool(int(a['decay'])))
            result.append(dict(**a,**b))
    save('budget_result',result)
    summary=[]
    for k in METHODS:
        d=[a for a in result if a['method']==k]
        mean=lambda q:np.mean([float(z[q]) for z in d])
        summary.append(dict(method=k,steps=steps[k],target_ms=med['finite']*1e3,
             ms=np.median([a['runtime'] for a in d])*1e3,cosine=round(mean('decay')*20),loss=mean('loss'),stat=mean('stat')))
        print(k,steps[k],*[round(float(x),6) for x in list(summary[-1].values())[2:]])
    save('budget_summary',summary)
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:tune(int(sys.argv[1]))
