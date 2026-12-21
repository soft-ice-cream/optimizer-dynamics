"""Finite-horizon response for epoch-constant readouts, pre-update positions."""
import numpy as np

def response(curvature, pool=16, beta=.9, eta=.0001, K=16, m=30):
    assert K % pool == 0
    j = np.arange(K)
    w = 6*(j+1)*(K-j)/(K*(K+1)*(K+2))
    q = np.repeat([np.ones(K)/K,w], m, axis=1)/m
    a = eta*curvature
    F = np.array([[1-a,beta],[-a,beta]])
    h = np.zeros((2,2))
    c = np.zeros_like(q)
    for i in reversed(range(K*m)):
        c[:,i] = h.sum(1)
        h = h@F
        h[:,0] += q[:,i]
    return c

def variance_factor(curvature, pool=16, **kwargs):
    m = kwargs.get("m",30)
    c = response(curvature, pool, **kwargs).reshape(2,-1,pool*m)
    # Common eta^2 and finite-population prefactors cancel for a fixed pool.
    return np.sum((c-c.mean(2,keepdims=True))**2,axis=(1,2))

if __name__ == "__main__":
    for p in (1,2,16):
        v0 = variance_factor(0,p)
        v = variance_factor(31.25,p)
        print(p,"r(0)",v0[1]/v0[0],"scales",v/v0,"r(31.25)",v[1]/v[0])
