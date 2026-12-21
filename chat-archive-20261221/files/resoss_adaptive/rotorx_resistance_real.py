"""Historical diagnostics for proper and finite-memory complex measurements."""
from rotorx_mechanism import run,get,scales
from rotorx_improper_check import *

def observed(tag,m):
    ids,z=get(tag,m)
    x,y=z[:,:,:,0],z[:,:,:,1]
    ex=scales(x,ids).sum(1);ey=scales(y,ids).sum(1)
    denom=ex*ey
    if np.min(denom)<=0.:raise ArithmeticError('energy')
    p,bank=banks(m)
    X=features(x,ex);Y=features(y,ey)
    v={k:apply(X,Y,map_matrix(p,H,u))/denom for k,u in bank.items()}
    v['difference']=v['proper']-v['robust']
    a=moments(x,y,m,center=(ex,ey))/denom
    b=explicit(x,y,m,(ex,ey))/denom
    if not np.allclose(a,v['proper'],rtol=1.e-7,atol=1.e-9):raise ArithmeticError('proper')
    if not np.allclose(b,v['explicit'],rtol=1.e-7,atol=1.e-9):raise ArithmeticError('explicit')
    return ids,v
if __name__=='__main__':
    run('resistance_real',(2,3,4),observed,('proper','robust','explicit','difference'))
