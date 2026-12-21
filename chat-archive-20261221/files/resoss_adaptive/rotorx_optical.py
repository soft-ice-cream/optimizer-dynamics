"""Post-hoc mechanism diagnostics. Requires a physical trigger, inaccessible at inference."""
from rotorx_time_data import *
def dispersion(x,axis=0):return -2.*np.log(np.clip(abs(x.mean(axis)),1.e-12,1.))
def velocities(x):
    return np.angle(np.sum(x[:,1:]*x[:,:-1].conj(),axis=1))
def mechanism(tag,m):
    d=records(tag,m,True)
    aux=load(capture(tag));source=load(file(tag))
    if not np.array_equal(aux['index'],source['index'][::4]):raise ValueError
    p=aux['light'].repeat(4,axis=0).astype(np.complex128)
    if np.min(abs(p))<=0.:raise ArithmeticError('Zero trigger')
    q=widths(tag)
    hist=unit(d['hist'])
    ref=unit(d['ref'][:,:q]);target=d['target']
    a,b=hist.transpose(2,0,1)
    ph=unit(p[:,:H]);now=unit(p[:,T[:q]])
    pred=dict(
      transport=(b*a.conj()**m).mean(1)[:,None]*ref**m,
      optical=(b*ph.conj()**m).mean(1)[:,None]*now**m,
      optical_complex=unit((d['hist'][:,:,1]*ph.conj()**m).mean(1))[:,None]*now**m,
      blind_complex=unit((d['hist'][:,:,1]*a.conj()**m).mean(1))[:,None]*ref**m)
    speed=velocities(a)
    origin=char(speed[:,None]*(T[:q]-H+1))
    common=now*ph[:,[-1]].conj()*origin.conj()
    x=ref*a[:,[-1]].conj()*origin.conj()
    y=target*b[:,[-1]].conj()*origin.conj()**m
    noise=x*common.conj();slow=y*common.conj()**m
    r=y*x.conj()**m
    for j in (0,m//2,m):
        pred['single'+str(j)]=b[:,[-1]]*origin**m*x**j
    rows=[]
    for g in np.unique(d['ids']):
        for c in range(4):
            idx=(d['ids']==g)&(d['sensor']==c)
            assert idx.sum()==50
            va,vb,vc,ve,vr,vq=(dispersion(v[idx])for v in (x,y,common,noise,slow,r))
            for j,lag in enumerate(HORIZONS[:q]):
                rows.append(dict(split=tag,m=m,group=g,sensor=c,h=lag,lamp_min=abs(p[idx]).min(),
                   x=va[j],y=vb[j],clock=vc[j],ref_error=ve[j],relative=vr[j],contrast=vq[j],
                   add_x=va[j]-vc[j]-ve[j],add_y=vb[j]-m*m*vc[j]-vr[j],add_rel=vq[j]-m*m*ve[j]-vr[j],
                   alpha=m*vc[j]/(vc[j]+ve[j]+1.e-16),
                   **{k:np.mean(abs(value[idx,j]-target[idx,j])**2)for k,value in pred.items()}))
    return rows
def run():
    final=[]
    for tag in ('tail','short'):
        for m in (2,3,4):
            out=mechanism(tag,m)
            write('lamp_'+tag+str(m),out)
            col=lambda a:np.array([r[a]for r in out])
            x=col('alpha')/m
            row=dict(split=tag,m=m,cells=len(out),
                **{k:col(k).mean()for k in ('transport','optical','optical_complex','blind_complex')},
                end0=col('single0').mean(),middle=col('single'+str(m//2)).mean(),end1=col('single'+str(m)).mean(),
                speed_ratio=np.median(x),pct_center=np.mean((x>.25)&(x<.75)),lamp_min=col('lamp_min').min(),
                **{k:np.median(abs(col(k)))for k in ('x','y','clock','ref_error','relative','contrast','add_x','add_y','add_rel')})
            print(tag,m,*(round(row[k],5)for k in ('transport','optical','speed_ratio','pct_center','end0','middle','end1')),flush=True)
            final.append(row)
    write('lamp_summary',final)
if __name__=='__main__':run()
