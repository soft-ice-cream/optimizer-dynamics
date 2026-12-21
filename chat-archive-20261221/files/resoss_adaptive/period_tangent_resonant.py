"""Drop-in period_bounded.labels with the actual bounded 32-phase force.
The output labels are still on true microstep observations, at arbitrary theta.
No approximations or changes to the mechanical trajectory are made here.
"""
import numpy as np
from period_bounded import _local,simulate
from period_tangent_bound import resonant_speed
from period_shift import mask,clock_stats,S,TAU
import period_flow_kernel as flow


def direction(data,m,y,tau=TAU,shared=None):
    """Positive standard-normal clock direction repeated across microsteps."""
    if shared is None:
        shared=mask(data)
    shared=np.asarray(shared,dtype=np.bool_)
    if shared.shape!=(len(y),) or np.any(shared & ~mask(data)):
        raise ValueError("inconsistent clock sharing mask")
    speed=resonant_speed(data,m,y,tau=tau,shared=shared)
    return np.broadcast_to(speed[...,None],data[8].shape).copy()


def labels(data,m,theta,tau=TAU):
    """Same inputs and return values as period_bounded.labels.
    For externally constructed clocks, the default mode assumes identical
    continuous clock arrays mean that the two oscillators share one source.
    """
    t=np.broadcast_to(theta,(len(data[0]),)).astype(float).copy()
    y,q,u=simulate(data,m,t,tau)
    shared=mask(data)
    v=direction(data,m,y,tau,shared)
    f=flow.fields(data[:7]+(u,)+data[8:],m,0.,v,tau)
    if max(abs(y-f.y).max(),abs(f.q-q).max())>1.e-8:
        raise ArithmeticError("incorrect null chart")
    raw,center,extra,d,adj=_local(data[2],data[3],data[7],t,q,u,f.uhat,f.covqu,
                                  f.qdot,f.udot,m,tau)
    proj=flow.covariance(f,(np.zeros_like(d),d),(adj,d))
    heat=raw+center+t*proj
    clock=clock_stats(data,v,shared)[0]-f.ell-extra
    scores=dict(path=raw,force=heat,clock=raw+clock,force_clock=heat+clock)
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ArithmeticError("nonfinite bounded score")
    return y,scores,abs(q).max((1,2,3))
