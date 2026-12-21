"""Cross-implementation checks plus descriptive post-hoc A control tables."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent/"out"/"confirm"


def gm(x):
    assert (x>0).all()
    return np.exp(np.log(x).mean())


def main():
    ref=pd.read_csv(ROOT.parent/"confirm_audit.csv").set_index("seed")
    data=pd.read_csv(ROOT/"seeds.csv").set_index("seed")
    detail=pd.read_csv(ROOT/"details.csv")
    assert len(ref)==len(data)==6 and len(detail)==24
    for key,other in [("A1","r1"),("A2","r2"),("A16","r16"),("J","J"),
                      ("within","r_within"),("between","r_between"),
                      ("within_jk","r_within_jack"),("between_jk","r_between_jack")]:
        np.testing.assert_allclose(ref[other],data[key],rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(detail.dM+detail.dG,detail.dR,atol=1e-13,rtol=0)
    print("Max absolute error of gaps",ref.max_abs_error.max())
    print(detail.groupby(["arm","pool"])[["dR","dM","dG","dacc","wins","mid_wins"]].agg(
        {"dR":"mean","dM":"mean","dG":"mean","dacc":"mean","wins":"sum","mid_wins":"sum"}))
    if not (ROOT/"frozen_control.csv").exists():
        return
    ctrl=pd.read_csv(ROOT/"frozen_control.csv")
    merged=ctrl.merge(detail.query("arm=='A'"),on=["seed","pool"],validate="one_to_one")
    assert len(merged)==18
    rows=[]
    for p,h in merged.groupby("pool"):
        rows.append(dict(pool=p,frozen_r=gm(h.frozen_ratio),observed_r=gm(h.observed_ratio),
                         actual_r=gm(h.G_W/h.G_U),cos_U=h.cos_U.mean(),cos_W=h.cos_W.mean(),
                         scale_U=gm(h.observed_U/h.frozen_U),scale_W=gm(h.observed_W/h.frozen_W),
                         rel_gap_err=max(abs(h.observed_U/h.G_U-1).max(),abs(h.observed_W/h.G_W-1).max())))
    s=pd.DataFrame(rows)
    s.to_csv(ROOT/"frozen_summary.csv",index=False)
    print(s.to_string(index=False))


if __name__=="__main__":
    main()
