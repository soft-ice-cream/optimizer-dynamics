"""Optional Torch cross-check, including validation-set model selection."""
from train import *
from time import perf_counter_ns
def main():
    torch.set_num_threads(1)
    net=Corrector().cpu().eval()
    records=[]
    with np.load(OUT/'sample.npz') as f:sample=dict(f)
    with torch.inference_mode():
        for name in [m+str(s) for s in SEEDS for m in ('mse','tail')]:
            with np.load(WEIGHTS/f'{name}.npz') as f:
                net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
            x=features(sample['a'],sample['pre'],sample['pos'],sample['history'])
            est=sample['history']+net(torch.from_numpy(x)).numpy()
            err=np.max(np.abs(est-sample[name]))
            assert err<1.e-5
            print(name,'max difference',err,flush=True)
        with np.load(WEIGHTS/'tail273.npz') as f:
            net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
        scale=json.loads((OUT/'scales.json').read_text())['tail273']['global']
        w=np.load(WEIGHTS/'history.npy')
        for batch in [1,64]:
            ix=np.arange(batch)%2+8
            a,pre,pos=[sample[k][ix] for k in ('a','pre','pos')]
            def infer():
                b=np.einsum('ij,jk->ik',base_input(a,pre,pos),w,optimize=False)
                x=features(a,pre,pos,b)
                return b+scale*net(torch.from_numpy(x)).numpy()
            for i in range(5):infer()
            times=[]
            for i in range(101 if batch==1 else 21):
                t=perf_counter_ns()
                infer()
                times.append((perf_counter_ns()-t)*1.e-6/batch)
            q=np.percentile(times,[25,50,75])
            records.append(dict(batch=batch,ms_per_record=q[1],q25=q[0],q75=q[2],threads=1,
                       parameters=sum(p.numel() for p in net.parameters())))
    print(records)
    write('timing_nn',records)
if __name__=='__main__':main()
