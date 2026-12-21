"""Linear-time block elimination for the same unanchored working law.

The observation differences have a scalar tridiagonal radial covariance for
each mode and a symmetric block-tridiagonal angular covariance with 2x2 blocks.
Eliminating both the design and observations yields s,H without back substitution.
"""
from common import np
from numba import njit
from period_core import TAU
from period_shift import mask
from duo_obs import basis

@njit
def _solve(r,da,rm,fr,ft,F,gam,det,nu,sig,eps,pair):
    n,_,T=fr.shape
    s=np.zeros((n,2))
    H=np.zeros((n,2,2))
    heat=np.zeros((n,2,2))
    M=np.zeros((n,2,2))
    D=np.empty(2)
    diag=np.empty(2)
    off=np.empty(2)
    radD=np.empty(2)
    radF=np.empty(2)
    radY=np.empty(2)
    last=np.empty(2)
    cur=np.empty(2)
    wa=np.empty(2)
    wb=np.empty(2)
    design=np.empty((2,3))
    rhs=np.empty((2,3))
    prev=np.empty((2,3))
    a=eps*(2./3.)
    b=eps/6.
    for i in range(n):
        for l in range(2):
            D[l]=F[i,l]*gam[i,l]
            diag[l]=D[l]*a+2.*sig[i,l]**2
            off[l]=D[l]*b-sig[i,l]**2
        share=pair[i]
        i00=i01=i11=0.
        for j in range(T):
            for l in range(2):
                z=rm[i,l,j]
                # Scalar Schur complement for the radial difference.
                q=diag[l]
                f=eps*fr[i,l,j]
                obs=r[i,l,j+1]-r[i,l,j]+eps*(gam[i,l]*z-.5*D[l]/z)
                if j>0:
                    v=off[l]/radD[l]
                    q-=off[l]*v
                    f-=radF[l]*v
                    obs-=radY[l]*v
                if not q>0.:raise ArithmeticError("Nonpositive radial innovation")
                s[i,l]+=f*obs/q
                H[i,l,l]+=f*f/q
                radD[l]=q
                radF[l]=f
                radY[l]=obs
                cur[l]=z*nu[i,l]
                design[l,0]=eps*ft[i,l,j] if l==0 else 0.
                design[l,1]=eps*ft[i,l,j] if l==1 else 0.
                design[l,2]=z*(da[i,l,j]-eps*det[i,l])
                heat[i,l,l]+=eps*(fr[i,l,j]**2+ft[i,l,j]**2)/D[l]
                wa[l]=ft[i,l,j]*cur[l]/D[l]
                wb[l]=cur[l]*cur[l]/D[l]
            if share:
                coeff=eps/(1.+wb[0]+wb[1])
                M[i,0,0]-=coeff*wa[0]*wa[0]
                M[i,0,1]-=coeff*wa[0]*wa[1]
                M[i,1,1]-=coeff*wa[1]*wa[1]
            else:
                M[i,0,0]-=eps*wa[0]*wa[0]/(1.+wb[0])
                M[i,1,1]-=eps*wa[1]*wa[1]/(1.+wb[1])
            v00=diag[0]+a*cur[0]*cur[0]
            v11=diag[1]+a*cur[1]*cur[1]
            v01=a*cur[0]*cur[1] if share else 0.
            if j>0:
                c00=off[0]+b*last[0]*cur[0]
                c11=off[1]+b*last[1]*cur[1]
                c01=b*last[0]*cur[1] if share else 0.
                c10=b*last[1]*cur[0] if share else 0.
                # B = Cov(j,j-1) times the previous inverse Schur block.
                b00=c00*i00+c10*i01
                b01=c00*i01+c10*i11
                b10=c01*i00+c11*i01
                b11=c01*i01+c11*i11
                v00-=b00*c00+b01*c10
                v01-=b00*c01+b01*c11
                v11-=b10*c01+b11*c11
                for k in range(3):
                    design[0,k]-=b00*prev[0,k]+b01*prev[1,k]
                    design[1,k]-=b10*prev[0,k]+b11*prev[1,k]
            denom=v00*v11-v01*v01
            if min(v00,v11,denom)<=0.:raise ArithmeticError("Nonpositive angular innovation")
            i00=v11/denom
            i01=-v01/denom
            i11=v00/denom
            for k in range(3):
                rhs[0,k]=i00*design[0,k]+i01*design[1,k]
                rhs[1,k]=i01*design[0,k]+i11*design[1,k]
                prev[0,k]=design[0,k]
                prev[1,k]=design[1,k]
            for l in range(2):
                last[l]=cur[l]
                s[i,l]+=design[0,l]*rhs[0,2]+design[1,l]*rhs[1,2]
                for k in range(l,2):
                    H[i,l,k]+=design[0,l]*rhs[0,k]+design[1,l]*rhs[1,k]
        H[i,1,0]=H[i,0,1]
        M[i,1,0]=M[i,0,1]
        M[i,0,0]+=heat[i,0,0]
        M[i,1,1]+=heat[i,1,1]
    return s,H,M,heat

def static_law(data,m,y,tau=TAU,*,shared=None):
    n,K=y.shape[:2]
    if K<2 or y.ndim!=3 or y.shape[-1]!=2 or not np.iscomplexobj(y):
        raise ValueError("At least two periods of complex observations are required")
    if m not in (1,2,3) or tau<=0. or not np.isfinite(tau):
        raise ValueError("Invalid design")
    reg=mask(data) if shared is None else np.asarray(shared,dtype=np.bool_)
    if reg.shape!=(n,):raise ValueError("Bad clock mask")
    r,da,rm,fr,ft=basis(y,m,tau)
    s,H,Mraw,Mheat=_solve(r,da,rm,fr,ft,*data[2:7],tau/K,reg)
    a,v=np.linalg.eigh(Mraw-H)
    M=H+(v*np.maximum(a,0.)[:,None,:])@v.swapaxes(1,2)
    return dict(s=s,H=H,M=M,Mheat=Mheat,Mraw=Mraw)
