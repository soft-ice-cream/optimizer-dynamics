"""2x2 paired contrasts. Use each training seed as one independent unit."""
import json
from pathlib import Path
import numpy as np

def read():
    data = json.loads(Path('pulse.json').read_text())
    rows = {(r['seed'],r['arm']):r['measurements'] for r in data}
    assert len(rows)==len(data)==12
    x = np.array([[rows[s,j] for j in range(4)] for s in range(4101,4104)])
    assert x.shape==(3,4,5,4) and np.isfinite(x).all()
    assert np.all(x[:,:,:,0]==[0,1,32,225,675])
    assert np.all(x[:,0,:,3]==0)
    np.testing.assert_allclose(x[:,:,0],np.repeat(x[:,0:1,0],4,axis=1),atol=2e-5)
    np.testing.assert_allclose(x[:,:2,1],x[:,2:,1],atol=2e-5)
    return x

def report(x):
    print("Means by arm. Steps 0,1,32,225,675. CE, accuracy, centered RMS.")
    print(np.round(x.mean(axis=0)[:,:,1:],6))
    for j,k in ((1,0),(3,2),(2,0),(3,1)):
        diff = x[:,j,:,1:3]-x[:,k,:,1:3]
        print(f"Arm {j} minus {k}. Paired delta CE and accuracy per time")
        print(np.round(diff.mean(axis=0),6))
        print("per seed at step 675",np.round(diff[:,-1],6))
    ix=x[:,3,:,1:3]-x[:,2,:,1:3]-x[:,1,:,1:3]+x[:,0,:,1:3]
    print("Interaction in CE and accuracy",ix.mean(0))

if __name__=='__main__':
    report(read())
