"""Supplementary training on labeled records from both populations."""
from data import *
import sys
if '--generate' in sys.argv:
    from simulate import draw
    for key,n,seed in [('wide',24576,175071),('wideval',2400,175072)]:
        d,_=draw(seed,n,True)
        np.savez(WORK/f'{key}.npz',**d)
        print(key,n,flush=True)
    sys.exit(0)
from train import tensors,train,torch
def run():
    w=np.load(WEIGHTS/'history.npy')
    def join(a,b):
        f=tensors(a,w);g=tensors(b,w)
        return tuple(torch.cat([x,y]) for x,y in zip(f,g))
    x=join('train','wide')
    y=join('val','wideval')
    rows=train(273,'joint',x,y,tag='wide')
    write('training_wide',rows)
if __name__=='__main__':run()
