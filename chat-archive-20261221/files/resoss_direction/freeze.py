from data import *
from hashlib import sha256
METHODS=['old']+[kind+str(seed) for seed in SEEDS for kind in ('mse','tail','angle','both')]
PRIMARY='both273'
CONTROLS=['old','mse273','tail273']
def digest():
    files=[*sorted(WEIGHTS.glob('*.*')),OUT/'history_weights.npz',OUT/'vfrozen.json',ROOT/'protocol.md',
           ROOT/'train_direction.py',ROOT/'starts.py',ROOT/'predict.py',ROOT/'data.py',ROOT/'policy.py',
           ROOT/'vpolicy.py',ROOT/'calibrate.py',ROOT/'history_control.py',ROOT/'freeze.py',ROOT/'simulate.py']
    return dict(methods=METHODS,primary=PRIMARY,hashes={
            f.relative_to(ROOT).as_posix():sha256(f.read_bytes()).hexdigest() for f in files})
def check():
    if digest()!=json.loads((OUT/'locked.json').read_text()):raise ValueError('Mismatch with frozen models')
if __name__=='__main__':
    (OUT/'locked.json').write_text(json.dumps(digest(),indent=2))
    check()
    print('locked',METHODS)
