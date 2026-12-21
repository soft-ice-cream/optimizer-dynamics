"""Compare train-only decisions with paired nonlinear outcomes."""
from prefix import *
import csv
from scipy.stats import t,binomtest
METHODS=['keep','off','add','phase','single','multi','det','amp','uncorr']
MAIN=['add','phase','single','multi','det']
COMP=[('add','phase'),('single','add'),('multi','single'),('det','multi')]+[(k,'off') for k in MAIN]+[('off','keep')]
TARGETS=('last','avg','step1','step3','step8','step16')
def reduce(a,h):
    if h=='avg':return a.mean(1)
    if h=='last':return a[:,-1]
    return a[:,int(h[4:])-1]
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def read():
    keys=[(r,m,k) for r in range(R) for m in range(3) for k in st.CHECK]
    def array(name,items):
        q={k:[] for k in items}
        for r,m,k in keys:
            with np.load(OUT/f'{name}_{r}_{m}_{k}.npz')as d:
                for a in q:q[a].append(d[a].astype(float))
        return {k:np.array(v) for k,v in q.items()}
    p=array('p',METHODS[2:]+['phi'])
    y=array('y',['test','train','correct'])
    y['correct']/=360.
    assert all(np.isfinite(v).all()for k,v in p.items()if k!='phi')
    print('Nonoscillatory',np.sum(~np.isfinite(p['phi'])))
    return keys,p,y
def split(d):
    a,b=d.reshape(len(d),2,-1).mean(2).T
    low=-.5*((a<0)*b+(b<0)*a)
    plug=np.maximum(-d.mean(1),0.)
    return low.mean(),plug.mean(),np.mean(np.sign(a)==np.sign(b)),np.mean(a*b)
def room(d,label,h,metric,n):
    lo,hi,agree,m2=split(d)
    out=[]
    for name,g in [('global',d.mean(0,keepdims=True)),('setting',d.reshape(n,3,3,-1).mean((0,2))),
                   ('stage',d.reshape(n,9,-1).mean(0))]:
        a,b,_,_=split(g)
        out.append(dict(source=label,h=h,metric=metric,group=name,mean_gain=d.mean(),split_agree=agree,
                  vs_off_cross=lo,vs_off_optimistic=hi,lower_est=lo-b,upper_est=hi-a,delta2=m2))
    return out
def contrast(d,a,b,h):
    v=d.reshape(R,9).mean(1)
    m=v.mean()
    w=int((v>0).sum());l=int((v<0).sum())
    se=v.std(ddof=1)/np.sqrt(R)
    margin=t.ppf(.975,R-1)*se
    return dict(h=h,method=a,base=b,gain=m,low=m-margin,high=m+margin,win=w,loss=l,
                t_p=2*t.sf(abs(m)/se,R-1)if se else float(m==0),
                sign_p=binomtest(w,w+l).pvalue if w+l else 1.)
def holm(rows):
    assert len(rows)==20
    for f in ('t_p','sign_p'):
        prev=0.
        for j,z in enumerate(sorted(rows,key=lambda a:a[f])):
            prev=max(prev,min(1.,z[f]*(len(rows)-j)))
            z[f+'_adj']=prev
    for z in rows:
        z['pass_both']=int(np.sign(z['gain']))if max(z['t_p_adj'],z['sign_p_adj'])<.05 and np.sign(z['gain'])==np.sign(z['win']-z['loss'])else 0
def retrospective():
    ds=[]
    for r in range(12):
        for m in range(3):
            for k in st.CHECK:
                with np.load(st.OUT/f'act_{r}_{m}_{k}.npz')as a:
                    ds.append(a['keep_ce'].astype(float)-a['off_ce'].astype(float))
    return room(np.stack(ds),'previous','last','test',12)
def main():
    keys,p,y=read()
    reps=[];main=[];means=[];bounds=retrospective()
    for h in TARGETS:
        z={name:reduce(p[name],h) for name in METHODS[2:]}
        z.update(keep=np.zeros(len(keys)),off=np.ones(len(keys)))
        act={name:(q>0).astype(int)for name,q in z.items()}
        data={name:reduce(v,h).mean(-1)for name,v in y.items()}
        pick={name:np.arange(len(keys))for name in METHODS}
        for metric in ['test','train']:
            q=reduce(y[metric],h)
            bounds+=room(q[:,0]-q[:,1],'new',h,metric,R)
        task='test'
        chosen={}
        for name in METHODS:
            actions=act[name]
            score={k:v[pick[name],actions]for k,v in data.items()}
            chosen[name]=score[task]
            for m in [-1,0,1,2]:
                ix=np.array([m==-1 or key[1]==m for key in keys])
                d=dict(h=h,m=m,method=name,resets=actions[ix].sum(),count=ix.sum())
                for metric in ['train','test','correct']:
                    x=data[metric][:,0]-data[metric][:,1]
                    d[metric]=score[metric][ix].mean()
                    d[metric+'_gain']=np.mean(data[metric][ix,0]-score[metric][ix])
                    d[metric+'_vs_off']=np.mean(data[metric][ix,1]-score[metric][ix])
                    d[metric+'_hit']=np.mean((x[ix]>0)==actions[ix]) if metric!='correct' else np.mean((x[ix]<0)==actions[ix])
                    if metric!='correct':d[metric+'_mae']=np.mean(abs(x[ix]-z[name][ix]))if name not in ('keep','off')else ''
                means.append(d)
        if h in ['last','avg']:
            for a,b in COMP:main.append(contrast(chosen[b]-chosen[a],a,b,h))
        for j,key in enumerate(keys):
            r,m,k=key
            q=dict(r=r,m=m,k=k,h=h,phi=p['phi'][j],beta=st.G[m][0],eta=st.G[m][1])
            q.update({name:z[name][j]for name in METHODS[2:]})
            for a in data:
                q[a+'_K'],q[a+'_R']=data[a][j]
            reps.append(q)
    holm(main)
    for v in means:
        if v['m']==-1 and v['h']in ('avg','last'):
            print(v['h'],v['method'],v['resets'],*[round(float(v[k]),7)for k in ['train','test','correct','test_vs_off','train_hit','test_hit']])
    for v in main:print(v['h'],v['method'],v['base'],round(v['gain'],8),v['win'],v['loss'],v['pass_both'])
    save('comparisons',main);save('policies',means);save('value',bounds);save('by_state',reps)
if __name__=='__main__':main()
