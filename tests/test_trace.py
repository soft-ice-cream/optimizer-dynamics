import unittest
import numpy as np
from analyze import episodes,tone,load

class TestTrace(unittest.TestCase):
    def test_spike(self):
        a = np.ones(150)
        a[32]=2
        self.assertEqual(episodes(a),([32],[]))
        a[33:42]=1.08
        self.assertEqual(episodes(a),([32],[32]))
        a[55]=2
        a[56:65]=1.08
        self.assertEqual(episodes(a)[1],[32])

    def test_single_frequency(self):
        t = np.arange(576)
        x = np.cos(2*np.pi*17*t/192)+.01*t
        k,s,r,p = tone(x,17)
        self.assertTrue(np.all(s>.99) and r>.999 and p<.001)

    def test_pairing(self):
        runs=load('screen.jsonl')
        for (seed,b,w),(a,v) in runs.items():
            self.assertLessEqual(abs(a[:,2]).max(),1.00001)
            self.assertLessEqual(abs(a[:,5]).max(),1.00001)
            self.assertTrue(np.all(a[:,[1,3,4,6]]>=0))
            self.assertTrue(np.all((v[:,1]>=0)&(v[:,1]<=1)))
            np.testing.assert_allclose(a[0],runs[seed,.9,0][0][0],rtol=2e-5,atol=1e-5)
