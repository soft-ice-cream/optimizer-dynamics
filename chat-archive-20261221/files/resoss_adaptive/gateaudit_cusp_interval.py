"""Outward integer intervals for one saturation crossing in design I.

All inputs and root bracket endpoints here are exact decimals. The proof uses
only integer arithmetic up to the final diagnostic CSV. The root bracket was
found numerically, then checked independently below. Every trigonometric and
exponential enclosure is made by its Taylor series on [0,1] or [-1,0].
"""
from math import factorial, isqrt

UNIT = 10**110
GAIN = '555504787360906819263879924735714649015528908552560484399326'
N = 192


class I:
    __slots__ = ('lo','hi')

    def __init__(self,lo,hi):
        assert type(lo)==int and type(hi)==int and lo<=hi
        self.lo,self.hi = lo,hi

    def __add__(self,y):
        if type(y)==int:
            return I(self.lo+UNIT*y,self.hi+UNIT*y)
        return I(self.lo+y.lo,self.hi+y.hi)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi,-self.lo)

    def __sub__(self,y):
        return self+(-y)

    def __rsub__(self,y):
        return -self+y

    def __mul__(self,y):
        if type(y)==int:
            a,b = self.lo*y,self.hi*y
            return I(min(a,b),max(a,b))
        e = (self.lo*y.lo,self.lo*y.hi,self.hi*y.lo,self.hi*y.hi)
        return I(min(e)//UNIT,-(-max(e)//UNIT))

    __rmul__ = __mul__

    def __truediv__(self,k):
        assert type(k)==int and k>0
        return I(self.lo//k,-(-self.hi//k))

    def inverse(self):
        assert self.lo>0
        return I((UNIT*UNIT)//self.hi,-(-(UNIT*UNIT)//self.lo))

    def sqrt(self):
        assert self.lo>0
        return I(isqrt(self.lo*UNIT),isqrt(self.hi*UNIT)+1)

    def absbound(self):
        return max(abs(self.lo),abs(self.hi))

    def mid(self):
        return (self.lo+self.hi)/(2*UNIT)


ONE = I(UNIT,UNIT)
TICK = I(-1,1)


def atan_reciprocal(n):
    # Alternating power series. The omitted absolute value is < 1 tick.
    assert n>=5 and n**165>UNIT
    return sum(ONE*((-1)**k)/((2*k+1)*n**(2*k+1)) for k in range(82))+TICK


PI = 16*atan_reciprocal(5)-4*atan_reciprocal(239)


def rotations(x):
    assert x.lo>=0 and x.hi<=UNIT and factorial(81)>UNIT
    xx = x*x
    c,r,total_c,total_s = ONE,x,ONE,x
    for k in range(1,41):
        c = -(c*xx)/(2*k*(2*k-1))
        r = -(r*xx)/(2*k*(2*k+1))
        total_c = total_c+c
        total_s = total_s+r
    return total_c+TICK,total_s+TICK


def decay(x):
    assert x.lo>=0 and x.hi<=UNIT and factorial(81)>UNIT
    total,v = ONE,ONE
    for k in range(1,81):
        v = -(v*x)/k
        total = total+v
    return total+TICK


SQRT = (2*ONE).sqrt()
DT = 72*ONE/(100*N)
STD = 4*((72*ONE/100).sqrt())/10
G1,G2 = decay(24*DT/100),decay(32*DT/100)
A,B = 1315*ONE/1000,12*ONE/100
C,D = 5*ONE/100,-1315*ONE/1000
T2 = -79*ONE/100
BASE = int(GAIN)*10**(110-len(GAIN))
WIDTH = 10**(110-len(GAIN))
ROOT_BRACKET = I(BASE,BASE+WIDTH)


def clip(q):
    # In the interval tests no one of these branches straddles a threshold.
    if q.absbound()<4*UNIT:
        return q,ONE
    sign = 1 if q.lo>4*UNIT else -1
    v = sign*q-4
    assert v.lo>0
    r = (ONE+v*v*v*v).sqrt().sqrt().inverse()
    return sign*(4+v*r), r*r*r*r*r


def path(gain,index,central):
    # index gives a clock category at index*9/160 standard deviations.
    angle = PI/16+9*index*STD/(160*N)
    c,r = rotations(angle)
    d,s = rotations(3*angle+4*DT/10)
    x,y,X,Y = A,B,C,D
    dx,dy,dX,dY = (0*ONE,)*4
    bound = 0
    margin = 10*UNIT
    for j in range(N):
        q1,q2 = SQRT*x,SQRT*X
        for q in ((q2,) if central and j+1==N else (q1,q2)):
            if q.absbound()<4*UNIT:
                distance = 4*UNIT-q.absbound()
            else:
                distance = max(q.lo-4*UNIT,-q.hi-4*UNIT)
            assert distance>UNIT//10**9, (index,j,distance)
            margin = min(margin,distance)
            bound = max(bound,q.absbound())
        if j+1==N:
            break
        if central:
            # All previous kicks are unsaturated. Differentiate directly
            # with respect to dimensionful terminal clock angle lambda.
            assert bound<39*UNIT//10
            u = G1*(y+6*DT*gain*x*x*X)
            v = G2*(Y+2*DT*T2*x*x*x)
            du = G1*(dy+6*DT*gain*(2*x*dx*X+x*x*dX))
            dv = G2*(dY+6*DT*T2*x*x*dx)
        else:
            a,da = clip(q1)
            b,db = clip(q2)
            u = G1*(y+DT*gain*3*a*a*b*da*SQRT/2)
            v = G2*(Y+DT*T2*a*a*a*db*SQRT/2)
        x,y,X,Y = c*x-r*u,r*x+c*u,d*X-s*v,s*X+d*v
        if central:
            dx,dy,dX,dY = (c*dx-r*du-y/N, r*dx+c*du+x/N,
                           d*dX-s*dv-3*Y/N, s*dX+d*dv+3*X/N)
    return q1,q2,SQRT*dx,bound,margin


def checked():
    zero = path(I(BASE,BASE),1,True)[0]-4
    one = path(I(BASE+WIDTH,BASE+WIDTH),1,True)[0]-4
    assert zero.hi<0<one.lo
    a,b,da,bound,_ = path(ROOT_BRACKET,1,True)
    assert a.lo<=4*UNIT<=a.hi and bound<39*UNIT//10
    assert -29*UNIT//100 < b.lo <= b.hi < -28*UNIT//100
    assert 35*UNIT//100 < da.lo <= da.hi < 36*UNIT//100
    return b.mid(),da.mid(),zero.hi/UNIT,one.lo/UNIT


def main():
    from common import save
    b,da,z,o = checked()
    print('checked root, second displacement, slope, bracket signs',b,da,z,o,flush=True)
    values = []
    for index in range(-160,161):
        a,b,deriv,bound,margin = path(ROOT_BRACKET,index,index==1)
        values.append(dict(index=index,central=int(index==1),peak_bound=bound/UNIT,
                           margin_lower=margin/UNIT,final1=a.mid(),final2=b.mid(),
                           derivative=deriv.mid() if index==1 else '',
                           sign_low=z if index==1 else '',sign_high=o if index==1 else ''))
        if index%80==0:
            print(index,'min margin',min(x['margin_lower'] for x in values),flush=True)
    save('gateaudit_cusp_check',values)


if __name__ == '__main__':
    main()
