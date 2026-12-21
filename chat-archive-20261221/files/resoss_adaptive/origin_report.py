"""Per-fit contrasts and independent numerical checks of the weak-moment scores."""
from origin_evaluate import *
from paired_stats import adjust
from scipy.stats import ttest_1samp,binomtest
def test(v):
    d,l,h=ci(v)
    pos=int((v>0).sum());nz=int((v!=0).sum())
    p=ttest_1samp(v,0.).pvalue if v.std()>1.e-18 else float(abs(d)<1.e-18)
    return dict(delta=d,lo=l,hi=h,plus=pos,nz=nz,p=p,sign=binomtest(pos,nz).pvalue if nz else 1.)
def report():
    rows=[];mom=[];pair=[];means=[];chk=[];weak=[];verify=[];rat=[]
    for i,tau in enumerate(TGRID):
        for m in (1,2,3):
            block=[load(scores(m,i,u))for u in range(R)]
            for u,v in enumerate(block):
                assert list(v['names'])==NAMES and tuple(v['metrics'])==COL and int(v['seed'])==seed(m,i,u)
                assert np.all(np.isfinite(v['stat']))and np.isfinite(v['numerics']).all()
                assert v['cov'].shape==(6,len(NAMES),len(NAMES))
                for j,k in enumerate(NAMES):
                    rows.append(dict(m=m,i=i,tau=tau,u=u,key=k,**dict(zip(COL,v['stat'][j]))))
                    chk.append(dict(m=m,i=i,tau=tau,u=u,key=k,**dict(zip(('export','seconds','distinct','moment1','moment2'),
                        v['cost'][j])),**dict(zip(('log','cdf','mean','maxF','minF'),v['numerics'][j]))))
            base=dict(i=i,tau=tau,m=m)
            stat=np.stack([z['stat']for z in block])
            x=stat[:,0:1,:]-stat
            cov=np.stack([z['cov']for z in block])
            error=cov[:,:,0:1,0]+np.diagonal(cov,axis1=2,axis2=3)-2.*cov[:,:,0,:]
            assert error.min()>-1.e-10
            err=np.sqrt(np.maximum(0.,error.mean(0))/8192)
            tags=list(block[0]['tags'])
            raw=np.stack([q['second']for q in block])
            for j,k in enumerate(tags):
                a,b,c=ci(raw[:,j]);r,l,h=ci(raw[:,j]/raw[:,tags.index('minimum')])
                mom.append(dict(**base,key=k,mean=a,lo=b,hi=c,relative=r,rel_lo=l,rel_hi=h))
            delta=np.stack([z['probe'] for z in block])
            for k in range(delta.shape[-1]):
                weak.append(dict(**base,probe=k,**test(delta[:,k]),holm='',primary=1))
            for j,k in enumerate(NAMES):
                for l,key in enumerate(COL):
                    mid,lo,hi=ci(stat[:,j,l])
                    means.append(dict(**base,key=k,metric=key,mean=mid,lo=lo,hi=hi))
                    if j==0:continue
                    out=dict(**base,key=MAIN,other=k,metric=key,**test(x[:,j,l]),primary=int(k in REF and key=='joint'),
                             sensitivity=int(k in REF and key in TEST and key!='joint'),
                             se_single=err[l,j]if l<6 else '',holm='',holm_sign='')
                    pair.append(out)
                if j==0:continue
                for f,g in [(0,1),(0,2),(3,4),(3,5)]:
                    verify.append(dict(**base,other=k,a=COL[f],b=COL[g],**test(x[:,j,f]-x[:,j,g]),
                                       primary=int(k in REF),holm=''))
            for j,k in enumerate(NAMES[:-1]):
                for col in (3,4):
                    a,l,h=ci(np.array([z['cost'][j,col]/z['cost'][NAMES.index('oldall'),col]for z in block]))
                    rat.append(dict(**base,key=k,column=col-2,mean=a,lo=l,hi=h))
    assert adjust(pair)==96
    second=[dict(v,p=v['sign'])for v in pair]
    assert adjust(second)==96
    for a,b in zip(pair,second):a['holm_sign']=b['holm']
    for key in ('hard','origin','mse_joint','mse_hard','mse_origin'):
        assert adjust([r for r in pair if r['metric']==key],field='sensitivity')==96
    assert adjust(verify)==384
    adjust(weak)
    for nm,r in [('runs',rows),('means',means),('comparison',pair),('moment',mom),('numerics',chk),
              ('alternate',verify),('weak',weak),('second',rat)]:save('origin_'+nm,r)
    print('W/L by endpoint, Holm within each set of 96.')
    for key in TEST:
        for fld in ('holm','holm_sign') if key=='joint' else ('holm',):
            for i in (-1,0,1,2,3):
                sg=-1 if key.startswith('mse')else 1
                v=[z for z in pair if z['other']in REF and z['metric']==key and(i<0 or i==z['i'])]
                print(key,fld,i,*[sum(z[fld]<.05 and s*sg*z['delta']>0. for z in v)for s in (1,-1)])
    for data in (verify,weak):print('Consistency rejections',sum(z['primary'] and z['holm']<.05 for z in data))
    print('max errors',[(k,max(float(z[k])for z in chk))for k in('export','log','cdf','mean','maxF')])
if __name__=='__main__':report()
