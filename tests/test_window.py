import unittest
import numpy as np
from finite_window import response, variance_factor

class TestResponse(unittest.TestCase):
    def test_forward_impulses(self):
        K,m=4,3
        c=response(31.25,2,K=K,m=m)
        for i in range(K*m):
            x=v=0.
            out=[]
            for t in range(K*m):
                out.append(x)
                v=.9*v-1e-4*31.25*x+float(t==i)
                x+=v
            y=np.mean(np.reshape(out,(K,m)),axis=1)
            np.testing.assert_allclose([y.mean(),y@[.2,.3,.3,.2]],c[:,i],atol=1e-12)

    def test_ratios(self):
        for p,expected in zip([1,2,16],[1.1625,1.1531,1.3647]):
            a,b=variance_factor(0,p)
            self.assertAlmostEqual(b/a,expected,delta=.0001)
        a,b=variance_factor(31.25)
        self.assertAlmostEqual(b/a,4.1900,delta=.0001)
