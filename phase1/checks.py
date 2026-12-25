"""Test protocol logic without GPU or a dataset. Run from the repository root."""
import ast
from pathlib import Path
import itertools
import math
import types
import unittest
import sys
import json
import statistics
from collections import defaultdict

import audit as a

# Execute only selected numeric pure functions, including the original LR schedule.
def pure(script,func,scope):
    tree=ast.parse(script.read_text(encoding='utf8'))
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==func)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(script),'exec'),scope)
    return scope[func]

class TestPlan(unittest.TestCase):
    def test_schedule(self):
        base=pure(a.ROOT/'train.py','rate',{'STEPS':225,'math':math})
        lr=pure(a.BASE/'run.py','lr',{'m':types.SimpleNamespace(rate=base)})
        rates={k:[lr(t,k) for t in range(6750)] for k in a.ARMS}
        w=rates['WWW']
        self.assertEqual(sorted(w),sorted(rates['swap']))
        self.assertEqual(rates['swap'][:32],w[161:193])
        self.assertEqual(rates['swap'][161:193],w[:32])
        self.assertEqual(rates['short'][31:225],[.001]*194)
        for k,v in rates.items():
            self.assertEqual(w[225:],v[225:])
            if k in a.STATES or k in ['first','both']:
                self.assertEqual(w[32:],v[32:])
        for k,idx in [('PPP',range(1,32)),('first',[0]),('both',range(32))]:
            self.assertEqual([i for i in range(225) if w[i]!=rates[k][i]],list(idx))
        for k in ('cold','relative','spectral','radam'):
            self.assertEqual(rates[k][:225],[.001]*225)
        self.assertTrue(0<w[-1]<1e-9)

    def test_intervention(self):
        mix=pure(a.BASE/'run.py','mix',{})
        p={'W':('w','m0','v0'),'P':('p','m1','v1')}
        self.assertEqual(len(set(mix(p,k) for k in a.STATES)),8)
        self.assertEqual(mix(p,'PWP'),('p','m0','v1'))
        self.assertEqual(mix(p,'WPW'),('w','m1','v0'))

    def test_contrasts(self):
        f={}
        for k in a.STATES:
            x,y,z=[int(c=='P') for c in k]
            f[k]={225:[x+2*y+3*z+4*x*y+5*x*z+6*y*z+7*x*y*z]}
        r=a.factorial(1,225,f,0)
        self.assertEqual([x['effect'] for x in r],[7.25,8.75,10.25,7.5,8.5,9.5,7,28])

    def test_no_lookahead(self):
        p={k:dict(score=i,M=8-i,rel=1) for i,k in enumerate(a.STATES)}
        h={k:{225:(i,0,0)} for i,k in enumerate(a.STATES)}
        x=a.decide(1,'P',225,p,h)
        y=a.decide(1,'P',225,p,{k:{225:(20-i,0,0)} for i,k in enumerate(a.STATES)})
        self.assertEqual([r['pick'] for r in x],[r['pick'] for r in y])
        self.assertEqual([r['pick'] for r in x],['PWW','PPP','PPP','PPP','PWW'])
        self.assertEqual([r['regret'] for r in x],[0,3,3,3,0])
        self.assertEqual([r['regret'] for r in y],[3,0,0,0,3])

if __name__=='__main__':
    unittest.main()
