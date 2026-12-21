"""Each independent unit combines one retraining and a fresh paired test."""
from slowpair_study import *
from duo_report import contrast
from paired_stats import adjust

def aggregate():
    rows=[];delta=[];means=[];counts=[]
    for i,(K,m,la)in enumerate(DESIGNS):
        r=table(f'slowpair_fits_{i:02d}')
        rows.extend(r)
        assert len(r)==(len(MAIN)+len(MECH)+1)*REPEAT
        trial={}
        hdr=dict(i=i,m=m,K=K,la=la)
        for key in ['fit',*MAIN,*MECH]:
            d=[p for p in r if p['key']==key]
            assert [int(p['u'])for p in d]==list(range(REPEAT))
            meta={k:np.array([float(p[k])for p in d])for k in
                ('gain','mse','mae','normal','before','after','alpha','neural_before','neural_after','bias','projected')}
            trial[key]=meta
            mid={k:x.mean()for k,x in meta.items()}
            mid['ratio']=mid['neural_after']/mid['neural_before']if mid['neural_before']>0. else ''
            mid['covratio']=mid['after']/mid['before']if mid['before']>0. else ''
            mid['gain_lo'],mid['gain_hi']=ci(meta['gain'])[1:]
            means.append(dict(**hdr,key=key,**mid))
        fo=trial['fit']
        for key in MAIN+MECH:
            other=trial[key]
            d=fo['gain']-other['gain']
            assert max(abs(d+fo['mse']-other['mse']))<1.e-14
            delta.append(dict(**hdr,key='fit',other=key,**contrast(d),primary=int(key in MAIN),
                  family='main'if key in MAIN else 'ablate',med=np.median(d),
                  mse_relative=d.mean()/other['mse'].mean(),gain_relative=d.mean()/other['gain'].mean(),
                  mae=(other['mae']-fo['mae']).mean()))
    for family,keys in [('main',MAIN),('ablate',MECH)]:
        pack=[x for x in delta if x['family']==family]
        for s,q in [('p','holm'),('sign','holm_sign')]:
            z=[dict(w,p=w[s],primary=1)for w in pack]
            assert adjust(z)==len(DESIGNS)*len(keys)
            for w,c in zip(pack,z):w[q]=c['holm']
            for k in ['all',*keys]:
                d=pack if k=='all'else [w for w in pack if w['other']==k]
                sign=lambda x:x['delta']if s=='p'else 2*x['plus']-x['nz']
                plus,minus=[sum(w[q]<.05 and a*sign(w)>0. for w in d)for a in (1,-1)]
                counts.append(dict(family=family,test=q,other=k,n=len(d),plus=plus,minus=minus,
                                   unclear=len(d)-plus-minus))
                if s=='p' or k=='all':print(family,q,k,plus,minus,len(d)-plus-minus)
    for name,v in [('runs',rows),('means',means),('pairs',delta),('totals',counts)]:save('slowpair_'+name,v)
if __name__=='__main__':aggregate()
