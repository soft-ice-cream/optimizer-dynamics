"""Deterministic checks of the entropy certificate and deployed correction."""
from common import np,save
from ends_geo_bound import reward,gain
from ends_geo_bound_moments import coefficients,hermite,quadratic,correction

def run():
    r=np.r_[np.linspace(-1.,1.,2049),-1.+np.logspace(-13,-1,24),1.-np.logspace(-13,-1,24)]
    q=np.column_stack([r**j for j in range(1,7)])
    rows=[]
    for a in np.r_[np.linspace(-5.,5.,101),-1.e-6,-1.e-10,1.e-10,1.e-6]:
        f=np.full_like(r,a)
        s,w,b=coefficients(f)
        truth=gain(r)-reward(f,r)
        low=w*(r-s)**2
        g=hermite(q,f,clip=.75)
        h=hermite(q,f,clip=.75,degree=6)
        upper=quadratic(q,f,clip=.75)
        psi=.8*np.sin(17.*r+.1)
        c,t=correction(f,r,psi)
        errs=dict(lower=np.max(low-truth),quartic=np.max(truth-g),sextic=np.max(truth-h),
                  nested=np.max(h-g),quadratic=np.max(truth-upper),deployed=np.max(c+reward(f,r)-reward(t,r)))
        if max(errs.values())>1.e-10:raise ArithmeticError((a,errs))
        rows.append(dict(anchor=a,n=len(r),**errs))
    save('ends_geo_bound_hermite_check',rows)
    print('worst',max(max(list(z.values())[2:])for z in rows))
if __name__=='__main__':run()
