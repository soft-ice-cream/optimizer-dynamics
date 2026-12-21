"""Fit networks after removal of a history-estimated carrier. No hidden pitch or query used to align."""
from train import *
from coordinates import canonical
def batch(tag,frame):
    ds=read(tag)
    past,x=input_arrays(ds)
    p,v,r=canonical(past,x,which=frame)
    d=encode(p,v)
    y=complex_of(target(ds))
    return {k:tensor(v) for k,v in d.items()},tensor(pair(y*r.conj()).astype('f')),tensor(weights(ds['ids'],ds['note']))
def run_frame(modes,seeds,frame,width,resume,epochs=60,lr=.003,prefix=''):
    prefix=prefix+('' if frame=='original' else frame+'_')
    tr,dev=(batch(tag,frame) for tag in ('fit2','dev2'))
    print(frame,len(tr[1]),len(dev[1]),flush=True)
    for kind in modes:
        for seed in seeds:
            if resume and (WEIGHTS/f'{prefix}{kind}_{seed}.json').exists():continue
            fit(kind,seed,tr,dev,width=width,epochs=epochs,lr=lr,batch=256,wd=.01,save=True,prefix=prefix)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kinds',nargs='+')
    p.add_argument('--frames',nargs='+',default=['shared','separate'])
    p.add_argument('--seeds',nargs='+',type=int,default=[273])
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--prefix',default='')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    for frame in a.frames:run_frame(a.kinds,a.seeds,frame,a.width,a.resume,a.epochs,a.lr,a.prefix)
