"""Independent paired repeats at all disagreements, and double-precision re-solving."""
from rollout import *
def run(key,mode,first,second):
    task,r,phase=map(int,key.split('_'))
    with np.load(OUT/f'pref_{key}.npz') as d,np.load(OUT/f'pred_{key}.npz') as w:
        x,y=ten(d['x'])[None],ten(d['y'])[None]
        pars=[ten(d[tag])[None]for tag in ('U','V','a','b')]
        W=ten(w['U'])
        data=[(x,y),(ten(d['xt'])[None],ten(d['yt'])[None])]
        rng=np.random.default_rng(89130300+task*100000+r*31+phase)
        acts=table(w['eta'])[[first+5*mode,second+5*mode]]
        diff=[]
        for _ in range(16):
            seq=ten(rng.integers(x.shape[1],size=(T,N,B)),torch.long)
            vals=[predict(task,x,y,data,pars,W,seq,acts,what,2)[0]for what in ('on','off')]
            diff.append(np.stack(vals)[:,:,1,:]-np.stack(vals)[:,:,0,:])
        diff=np.concatenate(diff,axis=2)
        dd=np.concatenate([diff,(diff[0]-diff[1])[None]],axis=0)
        label=dict(task=task,r=r,phase=phase,arm=mode)
        for name,z in zip(('train','test','train_off','test_off','dtrain','dtest'),dd.reshape(6,-1)):
            label[name]=z.mean();label[name+'_se']=z.std(ddof=1)/np.sqrt(len(z))
        np.savez(OUT/f'branch_{key}_{mode}.npz',differences=dd)
        l,q,h,v,_=base_features(d)
        z=Problem(l,q,h,v,torch.float64)
        D,_=controls(h,BASE[task][phase])
        val=np.asarray([z.estimate(d)for d in D[mode*5:mode*5+5]])
        label['full64']=int(val[:,5].argmin())
        label['drive64']=int(val[:,2].argmin())
        assert first==label['full64'] and second==label['drive64']
        return label
def main():
    rows=[]
    with (OUT/'switches.csv').open(encoding='utf8')as f:
        for rec in csv.DictReader(f):
            if rec['other']!='drive':continue
            key='_'.join(rec[k]for k in ('task','r','phase'))
            rows.append(run(key,int(rec['arm']),int(rec['full']),int(rec['alt'])))
            print(key,rows[-1]['test'],flush=True)
    save(OUT/'robust.csv',rows)
if __name__=='__main__':main()
