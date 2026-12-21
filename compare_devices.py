import json
import numpy as np
from pathlib import Path
a = np.array(json.loads(Path('probe.json').read_text()))
b = np.array(json.loads(Path('curvature.json').read_text()))
assert a.shape == b.shape == (6,2,4) and np.isfinite(b).all()
np.testing.assert_allclose(b[:,:,0],b[:,:,1:].sum(2),atol=1.e-9)
assert (b[:,:,2]>=-1.e-12).all()
print("CPU vs GPU mean CE changes and linear terms")
print(a[:,:,:2].mean(0),b[:,:,:2].mean(0))
print("Max absolute CPU/GPU difference",np.abs(a[:,:,:2]-b[:,:,:2]).max((0,1)))
print("Mean CE, linear, KL and nonlinear network terms",b.mean(0))
print("KL share in aggregate remainder",b[:,:,2].mean(0)/b[:,:,2:].sum(2).mean(0))
