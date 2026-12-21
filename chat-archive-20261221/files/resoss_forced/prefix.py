"""Generate independent splits and prefixes using the previous training protocol."""
from pathlib import Path
import runpy
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
OUT.mkdir(exist_ok=True)
def main():
    prior=runpy.run_path(str(ROOT.parent/'resoss_stability'/'prefix.py'))
    gen=prior['gen']
    gen.__globals__['OUT']=OUT
    for r in list(range(220,236))+list(range(320,336)):
        for task in range(3): gen(task,r)
    print('New files:',len(list(OUT.glob('pref_*.npz'))))
if __name__=='__main__':main()
