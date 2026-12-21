"""Single-threaded physical data source for reference_score.py (laplace01)."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import np,sys,json
import sensor_physics as sp

def serve():
    sp.torch.set_num_threads(1)
    sp.torch.set_num_interop_threads(1)
    for line in sys.stdin.buffer:
        size,seed,eps,lam,stress,on=json.loads(line)
        raw=sp.draw(size,seed,eps,lam,device='cpu',stress=stress,on=on)['raw']
        assert raw.shape==(size,12,16) and np.isfinite(raw).all()
        sys.stdout.buffer.write(np.ascontiguousarray(raw,dtype='<f8').tobytes())
        sys.stdout.buffer.flush()

if __name__=='__main__':serve()
