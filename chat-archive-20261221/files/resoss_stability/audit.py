"""Verify selected actions and replay individual GPU trajectories using CPU float64."""
from prefix import *
import csv
from scipy.stats import binomtest
def ref(task,params,x,y,idx,xe,ye,b=None,alpha=None,u=None,method=None,matrix=None,eta=None):
    U,V,a,f=params
    cut=U.size
    for j in idx:
        h,_,_,d=tr.forward(task,x[j],y[j],U,V)
        gu,gv=tr.grad(x[j],h,d/len(j),V)
        if method is None:
            a,f=b*a-eta*gu,b*f-eta*gv
        else:
            v=np.r_[a.ravel(),f.ravel()]
            g=np.r_[gu.ravel(),gv.ravel()]
            # Independently split velocity and gradient into in/out coordinates.
            vi=matrix@(matrix.T@v);gi=matrix@(matrix.T@g)
            w=b[0]*(v-vi)+b[1]*vi-alpha*(u[0]*(g-gi)+u[1]*gi)
            a,f=w[:cut].reshape(U.shape),w[cut:].reshape(V.shape)
        U,V=U+a,V+f
    return tr.score(task,tr.forward(task,xe,ye,U,V)[1],ye)[0]
def read(filename):
    with (OUT/filename).open(encoding='utf8')as f:return list(csv.DictReader(f))
def main():
    sens=read('sensitivity.csv')
    methods=['shared','curv','energy','modal','joint','random','gain']
    errors=[];ev=[];re=[]
    raw={}
    for r in range(100,112):
        for task in range(3):
            for stage in (0,1):
                k=f'{task}_{r}_{stage}'
                rows=read(f'ctrl_{k}.csv')
                extra=[w for w in sens if [int(w[t])for t in ('task','r','phase')]==[task,r,stage]]
                with np.load(OUT/f'paths_{k}.npz')as o,np.load(OUT/f'extra_{k}.npz')as ext,\
                     np.load(OUT/f'pref_{k}.npz')as d,np.load(OUT/f'proj_{k}.npz')as p:
                    assert o['test'].shape==(7,64) and o['valid'].shape==(400,16)
                    assert np.isfinite(o['test']).all()
                    orig=np.where(np.isfinite(o['valid']),o['valid'],np.inf).mean(1)
                    add=np.where(np.isfinite(ext['valid']),ext['valid'],np.inf).mean(1)
                    full=np.r_[orig,add]
                    for a,table in enumerate([rows,extra]):
                        obj=ext if a else o
                        ptr=0;end=400
                        for m,w in enumerate(table):
                            cnt=4 if m==0 else 2
                            ids=list(range(ptr,ptr+25*cnt)) if m<7 else []
                            ptr+=25*cnt
                            if a:
                                total=13*cnt if m<7 else 76 if m==7 else 1
                                ids+=list(range(end,end+total));end+=total
                            pick=ids[np.argmin(full[ids])]
                            assert pick==obj['pick'][m] and np.isclose(full[pick],float(w['val']))
                            assert abs(obj['test'][m].mean()-float(w['test']))<1.e-10
                            if not a:raw[task,stage,r,w['method']]=float(w['test'])
                            if r not in (100,108):continue
                            q=w['method'];basis=p['joint' if q in ('gain','shared') else 'curv' if q in ('curvgain','stop') else q]
                            def path(seq,z,g):
                                return ref(task,[d[tag]for tag in ('U','V','a','b')],d['x'],d['y'],seq,d[z],d[g],
                                      [float(w[u])for u in ['bout','bin']],float(w['alpha']),
                                      [float(w[u])for u in ['go','gi']],q,basis)
                            errors.append(abs(path(o['testseq'][:,0],'xt','yt')-obj['test'][m,0]))
                            if not a:ev.append(abs(path(o['seq'][:,0],'xv','yv')-o['valid'][pick,0]))
    for j in range(36):
        rows=read(f'r_{j}.csv')
        with np.load(OUT/f'loss_{j}.npz')as z:
            scores=np.minimum(1.e6,np.nan_to_num(z['loss']/z['base'],nan=1.e6,neginf=1.e6,posinf=1.e6))
            assert np.allclose(scores.mean(1),[float(w['mean'])for w in rows])
            if (j//3)%4!=0:continue
            row=rows[0]
            task=int(row['task'])
            key=f"{task}_{row['split']}_{row['t']}"
            inp=ROOT.parent/'resoss_function'/'out'
            with np.load(inp/f's_{key}.npz')as w,np.load(inp/f'probe_{key}.npz')as y:
                for i in (-9,-8,-7):
                    actual=ref(task,[w[tag]for tag in ('U','V','vU','vV')],y['x'],y['y'],z['idx'][:,0],y['x'],y['y'],
                               b=float(rows[i]['beta']),eta=float(rows[i]['eta']))
                    re.append(abs(actual-z['loss'][i,0]))
    prev=0.
    for i,w in enumerate(sorted(read('ctrl_tests.csv'),key=lambda w:float(w['p']))):
        task,phase=int(w['task']),int(w['phase'])
        diff=np.array([raw[task,phase,r,w['other']]-raw[task,phase,r,'joint']for r in range(100,112)])
        p=binomtest(sum(diff>0),sum(diff!=0)).pvalue
        prev=max(prev,min(1.,(12-i)*p))
        assert abs(prev-float(w['holm']))<1.e-10 and abs(diff.mean()-float(w['change']))<1.e-10
    for tag,arr in zip(('test','valid','matched'),(errors,ev,re)):
        print(tag,len(arr),'max abs loss difference',max(arr))
        assert max(arr)<1.e-4
    print('PASS')
if __name__=='__main__':main()
