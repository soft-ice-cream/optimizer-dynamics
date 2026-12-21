"""Paired replay error, including a true-clock diagnostic and strong low-order phase fits."""
from replay import *
def trial():
    rows=[]
    for K in (12,36,72):
        for N in (5,10):
            for strength in (.5,1.):
                group=[]
                s=1701000000+K*10000+N*100+int(strength*100)*10
                for j in range(8):
                    d=simulate(64,N,K,s+3*j,strength=strength)
                    y=d['free'];A=d['A']
                    t=measured(d['real']);z=measured(y)
                    scale=(abs(t-z)**2).mean(axis=(1,2))
                    loss0=((d['real']-y)**2).mean(axis=(1,2,3))
                    for mode in ('constant','frequency','chirp','cubic','shuffled','phase','filter','known'):
                        opt=dict(clock=d['clock'],gamma=d['gamma'])if mode=='known'else {}
                        for wave in (False,True):
                            value=replay(y,A,strength=strength,mode=mode,wave=wave,**opt)
                            err=(abs(measured(value)-t)**2).mean(axis=(1,2))
                            loss=((value-d['real'])**2).mean(axis=(1,2,3))
                            group.append(dict(K=K,n=N,strength=strength,mode=mode,wave=wave,j=j,seed=s+3*j,
                                              base=scale.mean(),err=err.mean(),raw0=loss0.mean(),raw=loss.mean()))
                rows.extend(group)
                save('replay_development',rows)
                def rate(k,r):
                    x=[v for v in group if v['mode']==k and v['wave']==r]
                    a,b=[sum(v[l]for v in x)for l in ('err','base')]
                    return round(float(a/b),3)
                print(K,N,strength,[(key,rate(key,False),rate(key,True))for key in ('constant','frequency','chirp','phase','filter','known')],flush=True)
if __name__=='__main__':trial()
