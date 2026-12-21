"""Report discrepancies between paired runs and the committed table."""
import numpy as np
import json
from pathlib import Path

def read(f):
    return np.loadtxt(f,skiprows=1,delimiter=',')

np.testing.assert_allclose(read('recalculated.csv'),read('summary.csv'),rtol=1e-10,atol=1e-12)
ggn=read('resoss_drift/out/confirm/ggn.csv')
assert np.all(ggn[:,1]>ggn[:,2]) and np.all(ggn[:,2]>ggn[:,3])
print('GGN scale at T=480',.48*ggn[:,1:].min(0),.48*ggn[:,1:].max(0))
if Path('probe.json').exists():
    a=np.array(json.loads(Path('probe.json').read_text()))
    assert a.shape==(6,2,4)
    np.testing.assert_allclose(a[:,:,0],a[:,:,1]+a[:,:,2],rtol=1e-8,atol=1e-10)
    np.testing.assert_allclose(a[:,1,1],225*a[:,0,1],rtol=1e-8)
    print('Probe means',a.mean(0),'paired CE delta',a[:,1,0]-a[:,0,0])
