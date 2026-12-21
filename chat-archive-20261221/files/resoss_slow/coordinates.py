"""Canonicalise a constant frame rotation from past phasors only. q = t - (T-1)."""
import numpy as np
from features import LENGTH, GRID, unit
def phase_step(z):
    p=unit(np.asarray(z,dtype=np.complex128))
    v=p[:,1:]*p[:,:-1].conj()
    vector=v.sum(1)
    # Use a fixed nonzero increment in the exceptional cancellation case.
    fallback=v[np.arange(len(p)),np.argmax(abs(v)>.5,axis=1)]
    vector=np.where(abs(vector)<1.e-5,fallback,vector)
    return np.angle(vector)
def canonical(past,visible,k=2,gaps=GRID,which='shared'):
    """Returns the two rephased inputs and a complex rotation to undo on the output."""
    if which=='original':
        return past,visible,np.ones_like(visible,dtype=np.complex128)
    x=phase_step(past[:,:,0])
    if which=='shared':y=k*x
    elif which=='separate':y=phase_step(past[:,:,1])
    elif which=='coupled':
        # Estimate the common velocity from both partials if the harmonic is stable.
        a=unit(past[:,:,0].astype(complex));b=unit(past[:,:,1].astype(complex))
        p=(a[:,1:]*a[:,:-1].conj()).mean(1)
        q=(b[:,1:]*b[:,:-1].conj()).mean(1)
        ang=np.angle(q*np.exp(-1j*k*x))
        x=x+ang/k*(abs(q)**2/(abs(q)**2+abs(p)**2+.01))
        y=k*x
    else:raise ValueError(which)
    freq=np.stack((x,y),1)
    t=np.arange(1-LENGTH,1)
    frame=past*np.exp(-1j*freq[:,None]*t[None,:,None])
    h=np.asarray(gaps)
    return frame,visible*np.exp(-1j*x[:,None]*h),np.exp(1j*y[:,None]*h)
def shifts(pitch,sr):
    """Use the closest reference bin instead of the MIDI frequency for demodulation only."""
    f=440*2.**((np.asarray(pitch,float)-69)/12)
    p=round(sr*.064)*f/sr
    return 2*np.pi*(p-np.rint(p))
def rotated(past,visible,speed,k=2,gaps=GRID):
    w=np.asarray(speed)[:,None]
    x=past*np.exp(1j*(w*np.arange(1-LENGTH,1))[:,:,None]*np.array([1.,k]))
    v=visible*np.exp(1j*w*np.asarray(gaps))
    return x,v,np.exp(1j*w*k*np.asarray(gaps))
