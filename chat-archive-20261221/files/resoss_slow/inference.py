"""Public single-model API. Inputs contain no target for the gap, no instrument ID or hidden states."""
from train import load, mode, names, tensor, apply
from features import GRID, encode, complex_of
from coordinates import canonical
from interventions import intervene,intervention
import numpy as np
import torch

def framing(label):
    return next((s for s in ('shared','separate','coupled') if label.startswith(s+'_')),'original')

def prepare(past,visible,gaps=GRID,k=2,frame='original',variant='full',device='cpu',cut=None):
    p,x,r=canonical(np.asarray(past),np.asarray(visible),k,gaps,which=frame)
    d=encode(p,x,gaps=gaps,k=k,phase_only=variant=='phase',wrong=variant=='wrong')
    d=intervene(d,cut)
    return {name:tensor(z,device) for name,z in d.items()},r

def undo(out,rotation):
    return complex_of(out.detach().cpu().numpy()).astype(np.complex128)*rotation

@torch.inference_mode()
def forward(net,prepared,details=False,batch=1024):
    d,r=prepared
    feed={key:d[key] for key in names(net.kind)}
    if not details:return undo(apply(net,feed,batch),r)
    if not net.kind.startswith('proj'):raise ValueError('Moment diagnostics require a projection model')
    rows=[]
    for j in range(0,len(r),batch):
        rows.append(net({key:v[j:j+batch] for key,v in feed.items()},details=True))
    def gather(key):return torch.cat([row[key] for row in rows])
    # A, C and gain are in the model frame. B and prediction are in original coordinates.
    m=gather('moments')
    return dict(pred=undo(gather('pred'),r),base=undo(m[...,0,:],r),
                frame_moments=complex_of(m.cpu().numpy()),
                frame_gain=complex_of(gather('gain').cpu().numpy()),value=gather('improvement').cpu().numpy())

class PhaseMemory:
    """Estimate the conditional target unit phasor at the selected query times.

    history: complex [batch,12,2] containing reference first, target second
    visible: complex [batch,Q] with a separate reference reading at each requested lag
    gaps: Q positive integers in frame units. Tested primarily at 1,2,4,8
    k: harmonic order of target. Training uses 2
    Output: complex [batch,Q], squared error is computed before any renormalisation.
    """
    def __init__(self,model='proj',seed=273,device='cpu'):
        self.frame=framing(model)
        self.cut=intervention(model.removeprefix('phys_'))
        self.net=load(f'{model}_{int(seed)}',device)
        self.device=device
    def __call__(self,history,visible,gaps=GRID,k=2,details=False):
        prepared=prepare(history,visible,gaps,k,self.frame,mode(self.net.kind),self.device,self.cut)
        return forward(self.net,prepared,details)
def predict(history,visible,gaps=GRID,k=2,model='proj',seed=273,device='cpu',details=False):
    return PhaseMemory(model,seed,device)(history,visible,gaps,k,details)

if __name__=='__main__':
    from audio_data import read
    from features import input_arrays
    history,visible=input_arrays(read('dev2'))
    output=predict(history[:3],visible[:3],details=True)
    print('three examples',output['pred'].round(3))
    print('estimated reduction before clipping',output['value'].round(3))
