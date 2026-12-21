"""Independent NumPy fp64 trajectories and raw decisions. No CUDA imports."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'resoss_function'))
import train as tr
import numpy as np
import pandas as pd
from math import comb
OUT=ROOT/'out'
def pack(A,B):
    return np.r_[A.ravel(),B.ravel()]
def raw_case(k):
    with np.load(OUT/f'pref_{k}.npz')as d:
        return {key:d[key]for key in ('x','y','xt','yt','xv','yv','U','V','a','b','task')}
def path(d,W,eta,rho,seq,mode='plain',policy=None,valid=False):
    x=d['x'];y=d['y'];U=d['U'];V=d['V'];v=pack(d['a'],d['b'])
    task=int(d['task'])
    def grad(u,w,x=x,y=y):
        h,_,_,diff=tr.forward(task,x,y,u,w)
        return pack(*tr.grad(x,h,diff/len(x),w))
    def apply(u,w,v,g):
        v=.5*v-eta*(g+(rho-1)*W@(W.T@g))
        return u+v[:u.size].reshape(u.shape),w+v[u.size:].reshape(w.shape),v
    U0,V0=U,V;R,Q,w=U,V,v
    g0=grad(U0,V0);coefs=[]
    if mode=='live':
        h0=sample(U0,V0,x,y,task)
        ref=h0-h0.mean(0)
    for t,j in enumerate(seq):
        g=grad(U,V,x[j],y[j])
        if mode=='off':
            m=grad(R,Q)
            g=grad(U,V)+grad(R,Q,x[j],y[j])-m
            R,Q,w=apply(R,Q,w,m)
        else:
            if mode=='plain':c=0.
            elif mode=='unit':c=1.
            elif mode=='decay':c=1-t/7.
            elif mode=='live':
                h=sample(U,V,x,y,task)
                c=((h-h.mean(0))*ref).sum()/(ref*ref).sum()
            elif mode=='open':c=policy[t]
            else:c=1+policy[t]@pack(U-U0,V-V0)
            coefs.append(c)
            g-=c*(grad(U0,V0,x[j],y[j])-g0)
        U,V,v=apply(U,V,v,g)
    def loss(x,y):
        return tr.score(task,tr.forward(task,x,y,U,V)[1],y)[0]
    return np.array([loss(x,y),loss(d['xv'],d['yv'])if valid else loss(d['xt'],d['yt'])]),np.array(coefs)
def sample(U,V,x,y,task):
    h,_,_,e=tr.forward(task,x,y,U,V)
    du=(e@V[:-1].T)*(1.-h*h)
    return np.concatenate([(x[:,:,None]*du[:,None,:]).reshape(len(x),-1),
                            (np.c_[h,np.ones(len(x))][:,:,None]*e[:,None,:]).reshape(len(x),-1)],1)
def check_paths():
    errors=[];ks=[]
    for task in range(3):
        for phase in range(2):
            for r in (220,228,235):
                key=f'{task}_{r}_{phase}';d=raw_case(key)
                with np.load(OUT/f'pred_{key}.npz')as p,np.load(OUT/f'run_{key}.npz')as e,np.load(OUT/f'choice_{key}.npz')as sel:
                    W=p['U']
                    assert np.allclose(W.T@W,np.eye(4))
                    for j in (0,2,4,5,9,10,11):
                        eta,s=e['actions'][j]
                        for n,t in enumerate((8,32)):
                            a,_=path(d,W,eta,s,e['seq'][:t,0])
                            errors.append(max(abs(a-e['obs'][n,:,j,0])))
                        if j<5:
                            a,_=path(d,W,eta,s,e['seq'][:8,0],'off')
                            errors.append(max(abs(a-e['off'][:,j,0])))
                    j=int(sel['pickwide'])
                    a,_=path(d,W,*sel['grid'][j],sel['vseq'][:,0],valid=True)
                    errors.append(abs(a[-1]-sel['valid'][j,0]))
            for r in (320,335):
                key=f'{task}_{r}_{phase}';d=raw_case(key)
                eta=((2**-.5,.25),(.5,.125),(2**-3.5,2**-4.5))[task][phase]
                with np.load(OUT/f'bell_{key}.npz')as p,np.load(OUT/f'cv_{key}.npz')as e:
                    for j,name in enumerate(e['names']):
                        a,co=path(d,p['U'],eta,.2,e['seq'][:,0],name,p[name]if name in p else None)
                        errors.append(max(abs(a-e['obs'][j,:,0])))
                        ks.append(max(abs(co-e['k'][j,:,0])))
    print('paths',len(errors),max(errors),'coefficients',len(ks)*8,max(ks))
    assert max(errors)<1.e-4 and max(ks)<1.e-4
def test_stats():
    for table,main,ctrl in [('primary','decisions','full'),('noise_tests','noise_controls','causal')]:
        d=pd.read_csv(OUT/(main+'.csv'))
        if 'arm'in d:d=d[d.arm==0]
        tests=pd.read_csv(OUT/(table+'.csv')).sort_values('p')
        cum=0.
        for i,row in enumerate(tests.itertuples()):
            t=d[d.task==row.task].pivot(index=['r','phase'],columns='method',values='test')
            z=(1-t[ctrl]/t[row.other]).groupby('r').mean()
            wins=sum(z>0);n=sum(z!=0)
            p=min(1.,2*sum(comb(n,j)for j in range(min(wins,n-wins)+1))/2**n)
            cum=max(cum,min(1.,(len(tests)-i)*p))
            assert abs(row.p-p)<1e-12 and abs(row.holm-cum)<1e-12
            assert abs(z.mean()-(row.relative if table=='primary' else row.rel))<1.e-10
    for a in OUT.glob('pred_*.npz'):
        with np.load(a)as t,np.load(OUT/('choice_'+a.name[5:]))as w:
            assert np.array_equal(t['values'].reshape(2,5,6).argmin(1),w['predpick'])
            s=w['valid'].mean(1)
            assert s[:5].argmin()==w['pickv']and s.argmin()==w['pickwide'] and 4+5*s[4::5].argmin()==w['picks']
            assert np.ptp(t['rms'][5:])<1.e-8
    print('all selections & 27 tests passed')
if __name__=='__main__':
    test_stats();check_paths()
