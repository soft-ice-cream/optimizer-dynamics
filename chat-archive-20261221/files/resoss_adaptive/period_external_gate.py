"""Independent scalar gate audit by adaptive quadrature. No files are written.

The likelihood check uses Y=Z+r*noise. The separate energy check assumes the
exact heteroscedastic surrogate M=E*r'(Z)^2, as realized by Y=r(Z)+N(0,1/E).
"""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import math
import json
import numpy as np
from numpy.polynomial import HermiteE
from scipy.integrate import quad_vec
from scipy.special import eval_hermitenorm
import posterior_gate as gate


def evidence(x,t,energy,degree,obs=.8,sigma=.53,amp=.8):
    """Use raw Gaussian density and interval splitting at roots of b and b-1."""
    s=math.cos(t)
    a=math.sin(t)
    coef=gate.coefficients(x,a,s,energy,degree=degree,amp=amp)
    norm=np.sqrt([math.factorial(j) for j in range(degree+1)])
    b=HermiteE(coef/norm)
    deriv=b.deriv()
    cuts=[]
    for candidate in (b,b-1.):
        cuts.extend(float(v.real) for v in candidate.roots() if abs(v.imag)<1.e-10 and abs(v.real)<14.)
    grid=np.linspace(-6,6,241)
    within=(b(grid)>0.) & (b(grid)<1.)
    actual,slope=gate.adaptive(x,grid,a,s,energy,degree,amp)
    point_error=max(abs(actual-np.clip(b(grid),0.,1.)).max(),abs(slope-within*deriv(grid)).max())
    # Short-circuit the simulator. Direct conditional velocity under a scalar
    # normal observation gives a reference independent of the Stein formula.
    truth=s*(obs-a*x)/(s*s+sigma*sigma)
    def evaluate(v):
        z=a*x+s*v
        p=math.exp(-v*v/2.)/math.sqrt(2.*math.pi)
        py=math.exp(-.5*((obs-z)/sigma)**2)
        ell=(obs-z)/(sigma**2)
        w=s*s*energy*amp*amp*(2./math.pi)*math.exp(-z*z)
        B=b(v);G=deriv(v)
        U=min(1.,max(0.,B));D=G if 0.<B<1. else 0.
        body=gate.mix(v,s,ell,U,D)
        val=[py,py*body,py*(body-D),(1.-B)**2+G*G+w*B*B,
             (1.-U)**2+D*D+w*U*U,((1.-U)*v+D)**2+w*U*U]
        k=np.arange(degree+1)
        basis=eval_hermitenorm(k,v)/norm
        # Direct weak residual in the original standard normal coordinate.
        return p*np.r_[val,(k+1.+w)*basis*B]
    total,unc=quad_vec(evaluate,-14.,14.,points=cuts,epsabs=2.e-12,epsrel=2.e-12)
    eq=total[6:].copy()
    eq[0]-=1.
    unclip,clip=total[3:5]
    assert clip<=unclip+1.e-10
    return dict(velocity=abs(total[1]/total[0]-truth),missing_derivative=abs(total[2]/total[0]-truth),
                eq=np.max(np.abs(eq)),energy_formula=abs(total[4]-total[5]),weak_value=abs(unclip+coef[0]-1.),
                pointwise=float(point_error),quad_estimate=float(unc),unclipped=float(unclip),clipped=float(clip))


def run():
    rows=[]
    for x,t,E in ((-.7,.05,5.),(1.2,.61,8.),(-1.4,1.45,45.),(2.5,.7,50.)):
        for degree in (0,1,2,3,6):
            rows.append(evidence(x,t,E,degree))
    first,second=rows[-4:-2]
    assert first["unclipped"]>second["unclipped"] and first["clipped"]<second["clipped"]
    stats={k:max(float(r[k]) for r in rows) for k in rows[0] if k not in ("unclipped","clipped")}
    assert stats["missing_derivative"]>.01
    assert max(v for k,v in stats.items() if k!="missing_derivative")<1.e-9
    return dict(cases=len(rows),maxima=stats,clipped_example={str(i):[float(r["unclipped"]),float(r["clipped"])]
                                                             for i,r in enumerate((first,second),1)})


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
