"""Post-protocol conditional calibration in prechosen groups of observed features.
Independent mixture calculation uses a 64-node integral on each CDF segment.
"""
from crossdyn_predict import coefficients
from crossdyn_plan import *
import crossdyn_quadrature as cq
from paired_stats import adjust
from scipy.stats import ttest_1samp

def run():
    rows=[];summary=[]
    for law,u in cases(False):
        test=load(path(CACHE,law,u))['test']
        observed=test['obs'];theta=test['theta']
        c=coefficients(observed,law,u)
        val=np.concatenate([cq.score(theta[i:i+256],c[i:i+256],order=64) for i in range(0,len(c),256)])
        ref=load(path(OUTPUTS,law,u))
        idx=list(ref['names']).index('mix:joint/int')
        gain,pit,mean=val.T
        cover=(abs(pit-.5)<=.45).astype(float)
        err=abs(gain.mean()-ref['stats'][idx,0])
        assert err<1.e-8 and abs(cover.mean()-ref['stats'][idx,3])<1.e-12
        for label,signal in (
            ('radius',abs(observed).mean(1)),
            ('information',test['features'][:,1]),
            ('posterior_mean',mean)):
            for j,ix in enumerate(np.array_split(np.argsort(signal),4)):
                rows.append(dict(law=law,u=u,label=label,group=j+1,n=len(ix),
                                 coverage=cover[ix].mean(),pit=pit[ix].mean(),
                                 mse=np.mean((theta[ix]-mean[ix])**2),gain=gain[ix].mean(),err=err))
        print(law,u,flush=True)
    for law in LAW:
        for label in ('radius','information','posterior_mean'):
            for j in range(1,5):
                group=[r for r in rows if r['law']==law and r['label']==label and r['group']==j]
                a=np.array([r['coverage'] for r in group])
                m,l,h=ci(a)
                p=ttest_1samp(a,.9).pvalue
                summary.append(dict(law=law,label=label,group=j,coverage=m,low=l,high=h,
                                    pit=np.mean([v['pit'] for v in group]),p=p,primary=1,holm=''))
    assert adjust(summary)==36
    save('crossdyn_calibration',rows)
    save('crossdyn_calibration_summary',summary)
    print('range',min(r['coverage']for r in summary),max(r['coverage']for r in summary))
    for r in summary:
        if r['holm']<.05:print(r['law'],r['label'],r['group'],r['coverage'],r['holm'])
if __name__=='__main__':run()
