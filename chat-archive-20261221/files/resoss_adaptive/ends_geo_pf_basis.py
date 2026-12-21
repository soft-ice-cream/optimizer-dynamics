"""Matched eight-direction ablations with one genuine retained endpoint.

All variants use the same posterior nuisance transport, exact finite
likelihood, nominal smoothing and local Gaussian solve. Only the visible
innovation subspace changes. The direct physical tangent needs an extra
zero-noise pass. No variant sees the anchor sign when selecting its frame.
"""
from common import np
from math import sqrt,cos,pi
from period_core import njit,S,quadrature
from ends_geo_pf_smooth import (FULL,chart,flow,tangent,anchor,_initial,paired,
                                _pilot,_walk)
import ends_geo_pf_laplace as lap

METHODS=('resonant','permuted','dct','physical','deterministic')

@njit
def _dct(h,R):
    R[:,:,:,:]=0.
    count=3 if h[6]>.5 else 2
    for src in range(2):
        for l in range(2):
            if src==1 and l==1 and h[6]>.5:
                for j in range(S):
                    for a in range(8):R[src,l,j,a]=R[src,0,j,a]
                continue
            p=count*l if src==0 else 2*count+2*l
            for a in range(count if src==0 else 2):
                for j in range(S):
                    R[src,l,j,p+a]=sqrt((1. if a==0 else 2.)/S)*cos(pi*(j+.5)*a/S)

@njit
def _physical(i,k,h,m,r,phase,coef,eps,R):
    """Zero-noise derivative of a finite uncoupled damped oscillator."""
    kk=k if k+1==phase.shape[1]else k+1
    X=np.empty(4)
    for l in range(2):
        X[2*l]=r[i,k,l];X[2*l+1]=phase[i,k,l]
    Y=np.empty(8);J=np.empty((8,5));B=np.empty((8,2,2,S))
    xi=np.zeros((2,S));C=np.empty((8,8));L=np.zeros((8,8));v=np.empty(8)
    lap._block(X,h,m,eps,phase[i,k],phase[i,kk],r[i,k],0.,k==0,coef,
               xi,xi,0.,0.,0.,Y,J,B)
    for a in range(4):
        for src in range(2):
            for l in range(2):
                for j in range(S):B[a+4,src,l,j]-=B[a,src,l,j]
    for a in range(8):
        for b in range(a+1):
            w=0.
            for src in range(2):
                for l in range(2):
                    for j in range(S):w+=B[a,src,l,j]*B[b,src,l,j]
            C[a,b]=w
    tangent._chol8(C,L)
    for src in range(2):
        for l in range(2):
            for j in range(S):
                for a in range(8):v[a]=B[a,src,l,j]
                tangent._lower(L,v,R[src,l,j])
                if src==1 and l==1 and h[6]>.5:
                    for a in range(8):R[src,l,j,a]=R[src,0,j,a]

@njit
def _frames(mid,mom,resp,kind,r,phase,coef,m,eps,perm,xi,clk,diagnostic):
    n,K=xi.shape[:2]
    R=np.empty((n,K,2,2,S,8))
    z=np.empty((n,K,8));ex=np.empty_like(xi);ec=np.empty_like(clk)
    L=np.zeros((8,8));B=np.empty((2,2,S,8))
    score=np.zeros(n);orth=np.zeros(n)
    for i in range(n):
        h=mid[i]
        for k in range(K):
            if kind in (0,1,4)or diagnostic:
                tangent._basis(i,k,h,mom,resp,L,B)
            if kind in (0,1,4):
                for src in range(2):
                    for l in range(2):
                        for j in range(S):
                            for a in range(8):R[i,k,src,l,j,a]=B[src,l,perm[j],a]
            elif kind==2:_dct(h,R[i,k])
            else:_physical(i,k,h,m,r,phase,coef,eps,R[i,k])
            if diagnostic:
                for a in range(8):
                    for b in range(8):
                        ov=err=0.
                        for src in range(2):
                            for l in range(2):
                                if src==1 and l==1 and h[6]>.5:continue
                                for j in range(S):
                                    v=R[i,k,src,l,j,a]
                                    ov+=v*B[src,l,j,b]
                                    err+=v*R[i,k,src,l,j,b]
                        score[i]+=ov*ov/(8.*K)
                        orth[i]=max(orth[i],abs(err-(1. if a==b else 0.)))
            tangent._project(h,R[i,k],xi[i,k],clk[i,k],z[i,k],ex[i,k],ec[i,k])
    return z,ex,ec,R,score,orth

def statics(state,truth,schedule=FULL,knots=9):
    n=len(truth['s']);p=state['p'];owner=np.arange(n)
    side=(truth['s']<0.).astype(int)
    h,jac=paired(state,truth['slots'],owner,side,schedule=schedule,knots=knots)
    b=flow._backends(np.repeat(owner,2),h.reshape(-1,9),p['obs'],p['r'],
                     *state['G'],state['eps'],np.tile([1.,-1.],n))
    return h,jac,b

def one(state,truth,setup,method,*,sweeps=2,diagnostic=False,replay=False):
    h,jac,b=setup
    n=len(truth['s']);p=state['p'];owner=np.arange(n)
    m=state['m'];eps=state['eps'];coef=quadrature(m)
    side=(truth['s']<0.).astype(int)
    perm=np.arange(S)
    if method=='permuted':perm=np.random.default_rng(3008670000).permutation(S)
    if method=='deterministic':perm=7*perm%S
    z,ex,ec,R,ov,ortho=_frames(h.mean(1),state['G'][0],state['U'],METHODS.index(method),
                                p['r'],p['phase'],coef,m,eps,perm,truth['xi'],truth['clk'],diagnostic)
    guide=_pilot(owner,h,m,eps,p['obs'],p['phase'],p['r'],coef,ex,ec,R,b[2],b[3],sweeps,1.e-7)
    mu,V=guide[:2]
    phase=p['phase'][:,0];x=np.empty((2*n,4));wt=np.empty(2*n)
    ix=2*owner+side;jx=2*owner+1-side
    x[ix],wt[ix],noise=_initial(mu[ix,0],V[ix,0],phase,None,truth['x'])
    x[jx],wt[jx],_=_initial(mu[jx,0],V[jx,0],phase,None,noise=noise)
    a,Xpath,Cpath,_=_walk(owner,h,m,eps,p['obs'],p['phase'],p['r'],coef,z,ex,ec,R,b[2],
                          *guide,x,wt,side,np.ones(n,dtype=bool),True,replay)
    r=np.tanh(.5*(a[:,0]-a[:,1]-jac))
    if not np.isfinite(r).all():raise ArithmeticError('Invalid subspace posterior.')
    out=dict(label=r,overlap=ov,orthogonal=ortho)
    if replay:
        xt=(x[:,::2]*np.exp(1j*x[:,1::2])).reshape(-1,2,2)
        out['other']=dict(x=xt[owner,1-side],slots=h[owner,1-side],
                          xi=Xpath[owner,:,1-side],clk=Cpath[owner,:,1-side],s=-truth['s'])
    return out

def bank(data,m,tau,seed,*,methods=METHODS,sweeps=2,chunk=64,diagnostic=False):
    rng=np.random.default_rng(seed)
    y,M,v,_=anchor(data,m,tau,rng,'prior')
    out={key:np.empty(len(y))for key in methods}
    ov={key:np.empty(len(y))for key in methods}
    for start in range(0,len(y),chunk):
        sl=slice(start,start+chunk)
        state=chart.prepare(y[sl],m,tau)
        truth={k:b[sl]for k,b in v.items()}
        setup=statics(state,truth)
        for method in methods:
            w=one(state,truth,setup,method,sweeps=sweeps,diagnostic=diagnostic)
            out[method][sl]=w['label']
            ov[method][sl]=w['overlap']
    return dict(y=y,M=M,anchor_sign=v['s'],labels=out,overlap=ov)

def labels(data,m,tau,seed,*,method='resonant',**options):
    x=bank(data,m,tau,seed,methods=(method,),**options)
    return x['y'],x['M'],x['labels'][method]
