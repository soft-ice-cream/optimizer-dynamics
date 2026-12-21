"""Path-wise checks using only compact aggregate data, no test labels."""
from pathlib import Path
import csv
import json
import numpy as np

def hindsight(matrix):
    fixed = matrix.mean(0).min()
    return 100*(fixed-matrix.min(1).mean())/fixed

def audit(root):
    root = Path(root)
    data = json.loads((root/'six.json').read_text())
    A,B,H,P = [np.array(data[k]) for k in ('A','B','spread','pilot')]
    b = B.reshape(72,5,5)
    print("B segments CE, centered logit norm, confidence, accuracy, entropy")
    print(b[:,2:].mean(0))
    d = np.diff(b[:,2:,0],axis=1)
    assert (d>0).all() and (d[:,1]<d[:,0]).all()
    print("increments",d.mean(0),"change",np.diff(d,axis=1).mean())
    print("between-history spread of mean centered logits",H[:,2:].mean(0))
    assert (np.diff(H[:,2:],axis=1)>0).all()
    print("hindsight percentage across A, B, pilot at .001 and .01")
    gains = [hindsight(m) for m in (A.reshape(24,6),b[:,:2,0],P[:,0],P[:,1])]
    print(gains)
    assert (b[:,1,0]>b[:,0,0]).all()
    print("summary ratios")
    folder = root/'resoss_drift/out/confirm'
    with (folder/'seeds.csv').open() as file:
        rows=list(csv.DictReader(file))
    with (folder/'summary.csv').open() as file:
        ref={r['key']:float(r['estimate']) for r in csv.DictReader(file)}
    for key in ('A1','A2','A16','within','between','between_jk','between_sq'):
        ratio = np.exp(np.mean(np.log([float(r[key]) for r in rows])))
        print(key,ratio)
        np.testing.assert_allclose(ratio,ref[key])
    with (folder/'frozen_summary.csv').open() as file:
        for row in csv.DictReader(file):
            ratio = float(row['frozen_r'])*float(row['scale_W'])/float(row['scale_U'])
            np.testing.assert_allclose(ratio,float(row['observed_r']),rtol=1.e-12)
            print("quadratic identity",row['pool'],ratio,"CE",row['actual_r'])

if __name__=='__main__':
    audit(Path(__file__).resolve().parent)
