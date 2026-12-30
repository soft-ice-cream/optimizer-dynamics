import itertools
from . import runner as r
SEEDS=(7501,7502)
LRS=(.001,.003)
METHODS=(r.COLD,r.WARM,r.RAD)
keys=list(itertools.product(SEEDS,LRS,METHODS))
r.GRID.extend([k for k in keys if k not in r.GRID])
r.OUT=r.HERE/'results'/'stop2_progress'
r.FIT=r.OUT/'records'/'fit'
r.CACHE=r.OUT/'resume_v3'
r.CHECKPOINTS=r.OUT/'states32'
data=r.train.data(); engine=r.Engine(); stamp=r.stamp()
for key in keys:
    r.one(engine,data,key,stamp)
    print('STOP2_BASELINE_DONE',key,flush=True)