"""Same train and test examples, parameters, update schedule and inference.
Replace local alignment + separation with normalized cross-entropy at scale 10.
No tuning of this alternative, so interpret it as an ablation only.
"""
from pathlib import Path
import torch
from track import (certify, evaluate, generate, observed, oracle, save,
                   LENGTHS, SEEDS, TASKS, NTEST, fit, CLASSES)


def main():
    root = Path(__file__).resolve().parent/"runs"
    root.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results=[]
    for task,n in TASKS.items():
        for seed in SEEDS:
            tr = observed(*generate(task,seed,n,32,1))
            c,w = fit(tr,11 if task=="swaps" else CLASSES,seed,objective="ce")
            gt = oracle(task,seed)
            xx,yy = generate(task,seed,NTEST,max(LENGTHS),2)
            check = certify(c,w,gt,tr)
            row = dict(task=task,seed=seed,ntrain=n,ntest=NTEST,**check,
                       **evaluate(c,w,xx,yy,"soft"))
            print(task,seed,"unseen mistakes",check["unseen_errors"],
                  "errors and ties",check["wrong_or_tied"],"correct",row["final_512"])
            results.append(row)
    save(root/"ce.csv",results)


if __name__=="__main__":
    main()
