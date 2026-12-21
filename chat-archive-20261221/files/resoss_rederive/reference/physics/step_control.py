"""One-step martingale differences. The only true state is the training state at the gap start."""
from orbit import *
from audit_control.piecewise import training,shift
def step(par,start,eps):
    return orbit(par,start,eps,grid=(1,))[:,0]
def train_step():
    args=dict(linstep=dict(sksteps=0),step=dict(stepfn=step),fullstep=dict(sksteps=8),
              three=dict(sksteps=3),four=dict(sksteps=4))
    targets={};times={}
    for name,options in args.items():
        a=time.perf_counter()
        targets[name]=training(**options)
        times[name]=time.perf_counter()-a
    np.savez_compressed(WORK/'train_step.npz',**targets)
    print(times,flush=True)
    (ROOT/'step_train.json').write_text(json.dumps(times,indent=2))
if __name__=='__main__':train_step()
