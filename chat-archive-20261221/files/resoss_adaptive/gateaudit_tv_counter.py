"""Explicit counterexamples and constants. All fields are synthetic.

They are valid normalized mixtures of the prescribed form. They are not
claimed to arise from the dynamical simulator for a fixed physical design.
"""
from common import np, save
from gateaudit_tv import SAT, CONST_POLY, GUARD
from gateaudit_mix import gate
from scipy.special import ndtr, erf
from math import sqrt, exp, log, pi, tanh

MASS = ndtr(3.*9./320.)-ndtr(9./320.)
TAIL = 2.*ndtr(-(80.5*9./160.))


def constants():
    a = .5
    scale = sqrt(.78)
    H = [1.+1.5*(3.+3.*a+a*a),sqrt(3.)*1.5*2.25/scale,
         sqrt(6.)/2.*1.5*1.5*(.5/.78+2.5),sqrt(6.)/6.*1.5*(.25/scale**3+7.5*.5/scale)]
    odd = sqrt(SAT)*sqrt(3.)/2.+sqrt(4./27.)*np.linalg.norm(H)
    p = sqrt(.5*(2.*log(2.))**2*(2.5+(1.+(2.+sqrt(8.))*sqrt(2.5))**2)+2.)
    n = np.arange(100)
    series = ((2.+sqrt(3.)+n)*np.exp(-.5*n*n)).sum()/sqrt(2.*pi)
    holder = 12.*(13.*sqrt(192.))**(1./3.)*series
    assert odd<7. and p<9.
    return dict(mass=MASS,tail=TAIL,odd_local=odd,poly_local=p,holder_partial=holder,
                odd_cube=np.linalg.norm(H),poly_ratio=CONST_POLY)


def harmonic():
    x = np.zeros((1,33))
    x[0,28] = log(2.)
    w = gate(x)[0]
    # On ||z_12||<=t^(-1/3)/2, 1<=z3<=1.25, |z4|<=.125,
    # |S0|<=1/8, S1>=53/64. The polynomial also increases for t>=2.
    gain = tanh(tanh(53./64.))-tanh(tanh(.125))
    height = (1.-GUARD)*w[2]*MASS*(2.*pi)**(-2)*exp(-117./128.)*gain
    maximum = CONST_POLY*6./(16.*pi*pi)
    out = []
    for t in (2.,1.e3,1.e6,1.e9,1.e12,1.e18,1.e24,1.e30):
        e = 144./(6.+144.*(t*t+1.))
        cost = MASS*sqrt(e)
        volume = pi*t**(-2./3.)/64.
        lower = volume*height
        h2 = volume*height**2/(8.*maximum)
        assert (1.+(1.+53./64.)**2)/(2.+24.*t*t+24.)>(1.+(1.+.125)**2)/(2.+24.*t*t)
        out.append(dict(t=t,field=cost,square=MASS*e,tv_lower=lower,h2_lower=h2,
                        tv_ratio=lower/cost,h2_ratio=h2/(MASS*e)))
    return out


def translated():
    out = []
    for eps in (.1,.03,.01,.003,.001,.0003,.0001):
        tv = (1.-GUARD)*MASS*erf(eps/(2.*sqrt(2.)))
        field = MASS*sqrt(2.)*eps
        classical = 2.*MASS*eps**2
        # An increasingly concentrated isotropic normal with scale
        # exp(-eps^-4), queried eps^-2 standardized units from the center.
        # Compute relative to the unshifted Gaussian common factor.
        log_density = 3.5/eps**4-2.*log(2.*pi)
        factor = log(GUARD/(1.-GUARD))+log(6./(16.*pi*pi))-log_density
        # The guard tends to g(0). Its small physical-distance correction
        # below is retained to avoid assigning it exactly zero displacement.
        r2 = exp(-2./eps**4)/eps**4
        guard_rel = factor-4.*np.log1p(.25*r2)
        lr = np.logaddexp(log(1.-MASS),log(MASS)+1./eps-.5*eps**2)
        difference = np.logaddexp(lr,guard_rel)-np.logaddexp(0.,guard_rel)
        out.append(dict(eps=eps,tv=tv,field=field,square=classical,first=0.,
                        tv_over_square=tv/classical,log_gap=difference,
                        invisible_tail=(1.-GUARD)*TAIL*erf(1./(2.*sqrt(2.))),
                        cancelled_field=field,cancelled_tv=0.))
    return out


if __name__=='__main__':
    c = constants()
    h,s = harmonic(),translated()
    print(c)
    print(h[-1])
    print(s[-1])
    save('gateaudit_tv_constants',[c])
    save('gateaudit_tv_harmonic',h)
    save('gateaudit_tv_translation',s)
