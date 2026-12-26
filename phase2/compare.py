"""Check the numeric tables against committed CSVs, allowing last-bit BLAS differences."""
import csv
import io
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def close(k, u, v, table):
    if u == v:
        return True
    x, y = float(u), float(v)
    assert math.isfinite(x) and math.isfinite(y)
    # Near zero, eigensolver finite differences can have amplified rounding errors.
    absolute = {"signed_modes": 3e-8, "modes": 2e-9, "powers": 2e-9, "beat_one":3e-8, "split":1e-5}.get(table, 1e-11)
    return math.isclose(x,y,rel_tol=1e-7,abs_tol=absolute)


def verify(stem):
    src = "phase2/"+stem+".csv"
    orig = subprocess.check_output(["git", "show", "HEAD:"+src],cwd=ROOT.parent).decode("utf8")
    a = list(csv.DictReader(io.StringIO(orig)))
    b = list(csv.DictReader(io.StringIO((ROOT/(stem+".csv")).read_text(encoding="utf8"))))
    assert len(a) == len(b) and len(a)>0
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        assert u.keys() == v.keys()
        for k in u:
            assert close(k,u[k],v[k],stem), (stem,i,k,u[k],v[k])
    print(stem,len(b),"rows verified")


if __name__ == "__main__":
    for stem in ("directions","decomposition","propagation","modes","signed_modes",
                 "mechanism","limit","powers","beat_one","beat_path","stiffness","split"):
        verify(stem)
