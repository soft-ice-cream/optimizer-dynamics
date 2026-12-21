from pathlib import Path
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from inference import PhaseMemory, mode, prepare, forward
from features import GRID, encode, input_arrays, weights
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def load_development():
    with np.load(ROOT/'data'/'dev2.npz') as f:return dict(f)

