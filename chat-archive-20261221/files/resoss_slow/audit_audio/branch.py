"""Post-hoc synthetic branch cut diagnostic. Fixed dev weights, no audio data or refitting."""
from probe import ROOT, PhaseMemory, GRID, np, torch
import json
from pathlib import Path
from features import encode

@torch.inference_mode()
def main():
    eps=10.**np.arange(-14,0,dtype=float)
    history=np.ones((len(eps),12,2),complex)
    history[:,-1,1]=-np.exp(1j*eps)
    ref=np.ones((len(eps),len(GRID)),complex)
    reversed_h=history.conj()
    d=encode(history,ref)
    e=encode(reversed_h,ref)
    delta=abs(history-reversed_h).max((1,2))
    data={"perturbation":eps.tolist(),"input_change":delta.tolist(),"changes":{},"models":{}}
    for key in d:
        a=abs(e[key]-d[key]).reshape(len(eps),-1).max(1)
        if (a>0).any():data["changes"][key]=a.tolist()
    for name in ("shared_proj","shared_raw","shared_aligned","proj","blend","selection"):
        model=PhaseMemory(name,273)
        error=abs(model(history,ref)-model(reversed_h,ref))
        data["models"][name]=error.tolist()
        print(name,"initial",error[0].max(),"at 1e-6",error[8].max(),"at 1e-3",error[11].max())
    print("features",{key:arr[0] for key,arr in data["changes"].items()})
    (Path(__file__).parent/"branch.json").write_text(json.dumps(data,indent=2),encoding="utf8")
if __name__=="__main__":main()
