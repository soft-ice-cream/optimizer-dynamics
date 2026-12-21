"""Exact recursion for null first- and second-order complete score-label variances.

Two uncoupled oscillators, independent clocks. No path sampling. Physical
monomials use (q,-p), averaged monomials use (u,conj u), u=(q-ip)/sqrt2.
"""
import os
if __name__=="__main__":
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
import json
from functools import lru_cache
from itertools import product,combinations_with_replacement
from math import comb,factorial
from pathlib import Path
import numpy as np
from slow_limit_check import _force_variance_checks

S=32
T=.72
GAMMA=(.16,.092)
FORCE=(.52,.41)
DELTA=(0.,.6)


def _real_moment(n):
    if n%2:return 0.
    return factorial(n)/(2**(n//2)*factorial(n//2))


def _initial(p,q,average):
    if average and p!=q:return 0.
    if not average and (p%2 or q%2):return 0.
    k=(p+q)//2
    action=(1.85**(k+1)-.45**(k+1))/(1.4*(k+1))
    if average:return action
    # Angular average times (sqrt(2I))**(p+q), p,q even.
    return action*_real_moment(p)*_real_moment(q)/factorial(k)


def _basis(m,node,j):
    power=m if node==0 else 1
    return [(p,k-p) for k in range(j*power%2,(4-j)*power+1,2)
            for p in range(k+1)]


def _kernel(m,K,node,average):
    eps=T/K
    h=eps/S
    g,F,delta=GAMMA[node],FORCE[node],DELTA[node]
    freq=(1,m)[node]
    nu=.65*freq
    dt=freq*2*np.pi/S+delta*h
    alpha=np.exp(-2*g*h)
    b=np.sqrt(F*(-np.expm1(-4*g*h)))
    lam=1+(-g+1j*delta)*eps
    sigma=np.sqrt(g*F*eps)
    @lru_cache(None)
    def trig(c,s):
        return np.real(sum(comb(c,i)*comb(s,j)*(-1)**j*
                           np.exp(1j*r*dt-.5*r*r*nu*nu*h)
                           for i in range(c+1) for j in range(s+1)
                           for r in [c+s-2*i-2*j])/(2.**c*(2j)**s))
    @lru_cache(None)
    def shift(j,l,add,power):
        src={pair:i for i,pair in enumerate(_basis(m,node,j-l))}
        dst=_basis(m,node,j)
        mat=np.zeros((len(dst),len(src)),dtype=complex if average else float)
        A,B=add
        e,f=power
        for r,(p,q) in enumerate(dst):
            if average:
                clock=np.exp(-.5*(p-q)**2*nu**2*eps)
                for a in range(p+1):
                    b_exp=a+e-f
                    if b_exp<0 or b_exp>q:continue
                    c=comb(p,a)*comb(q,b_exp)*lam**(p-a)*lam.conjugate()**(q-b_exp)
                    z=2**(a+e)*factorial(a+e)*sigma**(a+b_exp)
                    mat[r,src[p-a+A,q-b_exp+B]]+=clock*c*z
            else:
                assert f==0
                for v in range(p+1):
                    for w in range(q+1):
                        phi=comb(p,v)*comb(q,w)*(-1)**v*trig(p-v+w,v+q-w)
                        for a in range(v+w+1):
                            moment=_real_moment(a+e)
                            if not moment:continue
                            c=comb(v+w,a)*alpha**(v+w-a)*(-b)**a*moment
                            mat[r,src[p+q-v-w+A,v+w-a+B]]+=phi*c
        return mat
    return shift


def _terms(m,K,average):
    # Each term is a scalar coefficient, two coordinate monomials and
    # two innovation monomials. The two oscillator laws are independent.
    eps=T/K
    h=eps/S
    if average:
        scale=np.sqrt(eps/(np.array(GAMMA)*FORCE))*2.**(-(m+1)/2)
        terms=[(.5j*m*scale[0],(0,m-1),(1,0),(0,1),(0,0)),
               (-.5j*m*scale[0],(m-1,0),(0,1),(1,0),(0,0)),
               (.5j*scale[1],(m,0),(0,0),(0,0),(0,1)),
               (-.5j*scale[1],(0,m),(0,0),(0,0),(1,0))]
        variance=[((m*scale[0])**2,(m-1,m-1),(1,1)),
                  (scale[1]**2,(m,m),(0,0))]
    else:
        gamma=np.array(GAMMA)
        a=np.exp(-2*gamma*h)
        b=np.sqrt(FORCE*(-np.expm1(-4*gamma*h)))
        scale=-a*h/b
        terms=[(m*scale[0],(m-1,0),(1,0),(1,0),(0,0)),
               (scale[1],(m,0),(0,0),(0,0),(1,0))]
        variance=[((m*scale[0])**2,(2*m-2,0),(2,0)),
                  (scale[1]**2,(2*m,0),(0,0))]
    return terms,variance


def _factors(items,length):
    value=1.
    idx=np.zeros((length,2),dtype=int)
    for item in items:
        value*=item[0]
        idx+=np.array(item[1:])
    return value,*[tuple(z) for z in idx]


def _run_case(m,K,average):
    maps=[_kernel(m,K,i,average) for i in range(2)]
    terms,var=_terms(m,K,average)
    basis=[[_basis(m,i,j) for i in range(2)] for j in range(5)]
    ops=[]
    for j in range(5):
        for l in range(j+1):
            for idx in combinations_with_replacement(range(len(terms)),l):
                combo=[terms[i] for i in idx]
                multinomial=factorial(l)
                for i in set(idx):multinomial//=factorial(idx.count(i))
                c,p,q,e,f=_factors(combo,4)
                ops.append((j,l,c*comb(j,l)*multinomial,
                            maps[0](j,l,p,e),maps[1](j,l,q,f).T))
    moments=[np.zeros((len(u),len(v)),dtype=complex if average else float) for u,v in basis]
    moments[0][:]=np.outer(*[[_initial(p,q,average) for p,q in k] for k in basis[0]])
    def polynomial(j,degree):
        out=np.zeros(moments[j].shape)
        for combo in product(var,repeat=degree):
            c,p,q=_factors(combo,2)
            out[basis[j][0].index(p),basis[j][1].index(q)]+=c
        return out
    w00=polynomial(0,1)
    w20=polynomial(2,1)
    w02=polynomial(0,2)
    v1=v2=0.
    for step in range(K if average else K*S):
        u=1. if average or step else .5
        v1+=u**2*np.sum(moments[0]*w00)
        v2+=4*u**2*np.sum(moments[2]*w20)+2*u**4*np.sum(moments[0]*w02)
        nxt=[np.zeros_like(z) for z in moments]
        for j,l,c,A,B in ops:nxt[j]+=(c*u**l)*(A@moments[j-l]@B)
        moments=nxt
    check=abs(moments[2][0,0]-v1)
    fourth=abs(2*moments[4][0,0]/3-v2)
    assert max(check,abs(v1.imag),abs(v2.imag),abs(moments[0][0,0]-1.))<1.e-8
    assert fourth<1.e-7
    return dict(first=float(v1.real),second=float(v2.real),identity_error=float(check),
                fourth_moment_error=float(fourth))


def _run():
    exact=_force_variance_checks()
    rows=[]
    for group in exact["results"]:
        m=group["m"]
        for lev in group["levels"]:
            K=lev['K']
            a=_run_case(m,K,False)
            b=_run_case(m,K,True)
            err=max(abs(a["first"]-sum(lev["physical"])),
                    abs(b["first"]-sum(lev["average"])))
            assert err<1.e-8
            row=dict(m=m,K=K,physical=a,average=b,check_first=float(err),
                     relative_first=b["first"]/a["first"],
                     relative_second=b["second"]/a["second"])
            rows.append(row)
            print(m,K,round(row["relative_first"],7),round(row["relative_second"],7),
                  round(a["second"],4),round(b["second"],4),flush=True)
    result=dict(slow_time=T,steps=S,damping=GAMMA,force=FORCE,detuning=DELTA,
                low_clock_speed=.65,high_clock_multiplier="m",independent_clocks=True,
                initial_action=[.45,1.85],rows=rows)
    dest=Path(__file__).resolve().parent/"results"/"slow_limit_check_variance.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    _run()
