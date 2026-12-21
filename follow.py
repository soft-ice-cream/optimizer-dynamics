"""Exploratory schedule contrasts after the 2 by 2 screen. Run from the repo root."""
import train as m
import numpy as np

base = m.rate
def distinguish(t,arm):
    if t>=m.STEPS or arm in (0,1):
        return base(t,arm)
    if arm==2:  # same sum as the 225-step linear warmup
        return .001*(m.STEPS+1)/(2*m.STEPS)
    if arm==3:  # same multiset, exchange two early/late blocks, match last 32 steps
        idx = t+161 if t<32 else t-161 if 161<=t<193 else t
        return base(idx,1)
    if arm==4:
        return .001*min(1.,(t+1)/32)
    raise ValueError(arm)

def check():
    a = np.array([[distinguish(t,j) for t in range(675)] for j in range(5)])
    np.testing.assert_allclose(a[1].sum(),a[2].sum(),rtol=1e-14)
    np.testing.assert_array_equal(np.sort(a[1]),np.sort(a[3]))
    np.testing.assert_array_equal(a[1,193:],a[3,193:])
    assert np.all(a[:,225:]==a[0,225:])

if __name__=='__main__':
    check()
    m.torch.set_num_threads(1)
    m.torch.backends.cuda.matmul.allow_tf32 = False
    m.rate = distinguish
    inputs = m.data()
    arms = (2,3,4)
    for k,seed in enumerate(m.SEEDS):
        for arm in arms[k:]+arms[:k]:
            m.run(seed,.9,arm,*inputs)
