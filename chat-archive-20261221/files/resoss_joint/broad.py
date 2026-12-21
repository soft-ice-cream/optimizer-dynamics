"""Both populations known. No label for the actual population is needed online."""
from trigger import step,records,raw,draw,limited,measurements,write,OUT,np,json
from math import log
def directions(b,x,h):
    return limited(b,np.where(np.maximum.accumulate(np.abs(x),axis=1)>h,x,0.))

def apply_broad(a,pre,pos):
    a,pre,pos=measurements(a,pre,pos)
    state=json.loads((OUT/'broad.json').read_text())
    z=[]
    for i in range(0,len(a),128):
        k=slice(i,i+128)
        b,x=raw(a[k],pre[k],pos[k],['wide273'])
        z.append(b+state['gamma']*directions(b,x[:,0],state['level']))
    return np.vstack(z)
def select():
    rows=[]
    for shift in [0,1]:
        d,_=draw(882101+shift,4800,bool(shift))
        parts=[]
        for i in range(0,len(d['pos']),128):
            k=slice(i,i+128)
            parts.append(raw(d['a'][k],d['pre'][k],d['pos'][k],['wide273']))
        b,x=map(np.vstack,zip(*parts))
        for j in range(6,31):
            h=j/20
            u=directions(b,x[:,0],h)
            sel=np.any(u!=0.,axis=1)
            loss=np.mean(.15*u*(.15*u-2*(d['y']-b)),1)
            rows.append(dict(shift=shift,threshold=h,activations=sel.sum(),
                             rate=(loss[sel]>0).mean() if sel.any() else 1.))
    write('broad_development',rows)
    items=[(max(r['rate'],s['rate']),r['threshold']) for r,s in zip(rows[:25],rows[25:])
           if min(r['activations'],s['activations'])>=150]
    optimum=min([h for v,h in items if v<=.03],default=min(items)[1])
    print('threshold',optimum,'lowest worst rate',min(items),flush=True)
    return optimum

def collect(shift,h,cal):
    parts=[]
    n=32 if cal else 1
    for j in range(n):
        seed=np.random.SeedSequence([175081+shift,j]) if cal else 175083+shift
        d,_=draw(seed,2048 if cal else 12000,bool(shift))
        for i in range(0,len(d['pos']),128):
            k=slice(i,i+128)
            a,pre,pos,y=[d[key][k] for key in ('a','pre','pos','y')]
            b,x=raw(a,pre,pos,['wide273'] if cal else ['wide273','joint273'])
            u=directions(b,x[:,0],h)
            def summary(v):
                return np.column_stack([np.mean(v*v,1),np.mean(v*(y-b),1),np.mean((y-b)**2,1),
                             np.mean(v!=0.,1),pos])
            if cal:parts.append(summary(u))
            else:
                old=directions(b,x[:,1],.55)
                parts.append(np.column_stack([summary(u),summary(old)]))
                if i==0:
                    ix=np.r_[np.flatnonzero(np.any(u!=0.,axis=1))[:6],np.flatnonzero(np.all(u==0.,axis=1))[:4]]
                    np.savez_compressed(OUT/f'wide_example{shift}.npz',a=a[ix],pre=pre[ix],pos=pos[ix],
                                   y=y[ix],b=b[ix],u=u[ix],ix=ix)
        if (j+1)%8==0:print('wide',shift,j+1,flush=True)
    v=np.vstack(parts)
    np.savez_compressed(OUT/('wide_'+('cal' if cal else 'test')+str(shift)+'.npz'),v=v)
    return v

def calibrate(c,h):
    rows=[];gamma=0.
    for j in range(1,1001):
        g=j/1000
        ok=True
        for shift,v in enumerate(c):
            s=step(g,v[:,0],v[:,1],True)
            s['accepted']=bool(s['p']<=.0125 and s['log_e']>=log(80.))
            ok=ok and s['accepted']
            rows.append(dict(population=shift,**s))
        if not ok:break
        gamma=g
    write('wide_steps',rows)
    (OUT/'broad.json').write_text(json.dumps(dict(gamma=gamma,level=h),indent=2),encoding='utf8')
    print('selected gamma',gamma,flush=True)
    return gamma

def report(gamma,t):
    old=json.loads((OUT/'trigger.json').read_text())['conditional']['gamma']
    rows=[];detail=[];intervals=[]
    for shift,v in enumerate(t):
        for name,z,g in [('earlier',v[:,5:],old),('wide',v[:,:5],gamma),('unscaled',v[:,:5],1.)]:
            row=dict(population=shift,method=name,gamma=g,**records(z,g))
            rows.append(row)
            print(shift,name,*[round(float(row[k]),6) for k in ['active','gain','wrong_active','cvar_active','cvar']])
            if name!='wide':continue
            for p in np.unique(z[:,4]):
                detail.append(dict(population=shift,pos=p,**records(z[z[:,4]==p],g)))
            if g<=0:continue
            from analysis_joint import quant
            rng=np.random.default_rng(835034)
            x=g*(g*z[:,0]-2*z[:,1])
            active=z[:,0]>0
            base=z[:,2]
            oldx=old*(old*v[:,5]-2*v[:,6])
            gains=[];tails=[];extra=[]
            for j in range(60):
                ii=rng.integers(0,len(x),(50,len(x)))
                gains.extend(-100*x[ii].mean(1)/base[ii].mean(1))
                extra.extend(100*(oldx-x)[ii].mean(1)/(base+oldx)[ii].mean(1))
                tails.extend(quant(y,.01) for y in rng.choice(x[active],(50,active.sum())))
            for k,b in [('gain',gains),('tail_active',tails),('gain_vs_old',extra)]:
                lo,hi=np.percentile(b,[2.5,97.5])
                intervals.append(dict(population=shift,metric=k,low=lo,high=hi))
    write('wide_summary',rows)
    write('wide_groups',detail)
    if intervals:write('wide_ci',intervals)
if __name__=='__main__':
    h=select()
    c=[collect(i,h,True) for i in [0,1]]
    g=calibrate(c,h)
    t=[collect(i,h,False) for i in [0,1]]
    report(g,t)
