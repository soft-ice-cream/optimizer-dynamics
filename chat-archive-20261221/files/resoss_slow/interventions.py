"""Mechanism controls. Keep all learned layers and dimensions unchanged."""
import numpy as np
from features import HYP, complex_of, pair

VARIANTS=('factor','noqstats','factoronly','fixedq','fixedy','fixedx','staticq','noref')
def intervention(label):
    return next((s for s in VARIANTS if label.startswith(s+'_')),None)
def intervene(encoded,name):
    if name is None:return encoded
    if name not in VARIANTS:raise ValueError(name)
    d=encoded.copy()
    if name in ('factor','noqstats'):
        # Equal-size marginal summary. No statistics of joint trajectories.
        # Terms in the middle block now are functions only of the other two blocks.
        hist=d['hist'].copy()
        hist[:,30:60]=hist[:,:30]-hist[:,60:90]
        d['hist']=hist
    m=complex_of(encoded['mom_cand']).copy()
    if name in ('factor','factoronly'):
        # First extrapolate v and u independently, then multiply. q(T) is still available.
        m[:,:,2]=m[:,:,0]*m[:,:,1].conj()
    if name in ('fixedq','fixedy','fixedx','staticq'):
        j={'fixedq':2,'fixedy':0,'fixedx':1,'staticq':2}[name]
        keep=3 if name=='staticq' else 1
        m[:,:,j,keep:]=m[:,:,j,:1]
    if name=='noref':
        # For self decoder only. Forbid reference phase at the query. Keep its magnitude.
        evidence=d['evidence'].copy()
        evidence[...,1:]=0.
        d['evidence']=evidence
    d['mom_cand']=pair(m)
    return d
