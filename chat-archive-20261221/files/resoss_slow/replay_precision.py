"""Optional CUDA replay of the frozen block-zero comparison. Does not update the archive."""
import numpy as np, torch
from study import OUT
from physics.learn import predict,restore,eval_data,label
from physics.generate import read_phys
from features import input_arrays, unit
torch.set_num_threads(1)
d=read_phys('test')
h,x=input_arrays(d);y=unit(d['z'][:,[12,13,15,19],1].astype(complex))
print('cuda',torch.cuda.is_available(), torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
files=np.load(OUT/'control_main_test_affine_256.npz')
@torch.inference_mode()
def check(method):
 ref=files['loss_'+method][0].astype(float)
 def summarize(tag,a,b):
  e=a-b
  print(method,tag,'len',len(e),'max',abs(e).max(),'mae',abs(e).mean(),'mean',e.mean(),'rmse',np.sqrt(np.mean(e**2)))
 def ev(dev):
  inp=eval_data('affine','test',dev)
  net=restore(label('affine',256,0,method),dev)
  return np.concatenate([((net(*[v[i:i+2048] for v in inp[:3]])-inp[-1][i:i+2048]).square().sum(-1)).cpu().numpy() for i in range(0,len(h),2048)]).mean(1)
 cpu=ev('cpu')
 summarize('cpurep',cpu,ref)
 pred=predict(h[:32],x[:32],method=method)
 loss=(abs(pred-y[:32])**2).mean(1)
 summarize('api-cpu',loss,cpu[:32])
 gpu=ev('cuda')
 summarize('gpu-ref',gpu,ref)
 old=torch.backends.cudnn.allow_tf32
 try:
  torch.backends.cudnn.allow_tf32=False
  gpufull=ev('cuda')
  summarize('tf32-off-cpu',gpufull,cpu)
 finally:
  torch.backends.cudnn.allow_tf32=old
for m in ['plain','cv','orbit']:check(m)
