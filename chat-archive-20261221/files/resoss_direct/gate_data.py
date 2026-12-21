"""Independent complete noisy records for learning the decision rule."""
from simulate import draw,WORK
import numpy as np
def run():
    WORK.mkdir(exist_ok=True)
    for i in (0,1):
        name='learn'+str(i)
        d,_=draw(205071+i,24576,bool(i))
        np.savez(WORK/(name+'.npz'),**d)
        print(name,len(d['pos']),flush=True)
if __name__=='__main__':run()
