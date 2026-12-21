"""Locked analysis of paired held-out binary scores, including repeated observations."""
from ends_score import *
from paired_stats import adjust
from duo_report import contrast
def report():
    runs=[];cost=[];diag=[];means=[];pairs=[];stats=[];audit=[]
    for j in range(24):
        for i,(K,m,la)in enumerate(SETTINGS):
            z=read_trial(i,j,False,'scores')
            c=read_trial(i,j,False,'models')
            assert int(z['n'])==UNIT and list(z['methods'])==NAMES and z['B']==POOL[i//3]
            if z['parity'].max()>1.e-8:raise ArithmeticError
            V=z['stat']
            assert np.max(abs(V[:,1]**2-np.diag(z['cov'])))<1.e-9
            assert abs(V[:,0]-V[:,6]*(AMP*la)**2/K).max()<1.e-10
            tag=dict(i=i,m=m,K=K,la=la,B=int(z['B']),j=j)
            audit.append(dict(**tag,parity=z['parity'].max(),export=z['cost'][:,-1].max(),
                  whole=z['wall'],test=z['data']))
            for h in ('main',*DROP.keys()):
                diag.append(dict(**tag,key=h,**c['diag_'+h]))
            for k,r,w in zip(NAMES,V,z['cost']):
                runs.append(dict(**tag,key=k,**dict(zip(z['metrics'],r))))
                cost.append(dict(**tag,key=k,**dict(zip(COST_FIELDS,w))))
    metrics=list(z['metrics'])
    assert metrics[6]=='gain'
    reportmetrics=('nats','gain','check','accuracy','auc','brier_prob','pool_acc','pool_gain')
    for i,(K,m,la)in enumerate(SETTINGS):
        tag=dict(i=i,m=m,K=K,la=la,B=POOL[i//3])
        chunk=[x for x in runs if x['i']==i]
        vals={}
        for k in NAMES:
            block=[x for x in chunk if x['key']==k]
            assert len(block)==24 and [x['j']for x in block]==list(range(24))
            vals[k]={}
            for v in metrics:
                a=np.array([w[v]for w in block])
                assert np.isfinite(a).all()
                vals[k][v]=a
                mid,lo,hi=ci(a)
                means.append(dict(**tag,key=k,metric=v,mean=mid,lo=lo,hi=hi))
        for name,refs in PLANS.items():
            for a,b in refs:
                row=dict(**tag,key=a,other=b,family=name,primary=True)
                for v in reportmetrics:
                    u=vals[a][v]-vals[b][v]
                    if v=='brier_prob':u=-u
                    if v=='nats':row.update(contrast(u))
                    else:
                        mid,lo,hi=ci(u)
                        row.update({v:mid,v+'_lo':lo,v+'_hi':hi})
                pairs.append(row)
    for name in PLANS:
        a=[x for x in pairs if x['family']==name]
        assert len(a)==18*len(PLANS[name])
        for key,target in [('p','holm'),('sign','holm_sign')]:
            b=[dict(x,p=x[key])for x in a]
            assert adjust(b)==len(a)
            for x,v in zip(a,b):x[target]=v['holm']
            for subset in ['all','net_pair','ridge_pair']:
                g=[x for x in a if x['key']==subset or subset=='all']
                if not g:continue
                p,q=[sum(1 for x in g if x[target]<.05 and x['delta']*s>0.) for s in (1,-1)]
                print(name,target,subset,len(g),p,q,len(g)-p-q)
                stats.append(dict(family=name,test=target,method=subset,total=len(g),positive=p,negative=q,uncertain=len(g)-p-q))
    for k,x in [('runs',runs),('means',means),('comparison',pairs),('cost',cost),('diag',diag),('audit',audit),('totals',stats)]:
        save('ends_main_'+k,x)
    print('Audit upper errors',max(a['parity']for a in audit),max(a['export']for a in audit))
if __name__=='__main__':report()
