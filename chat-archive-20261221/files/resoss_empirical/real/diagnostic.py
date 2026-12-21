"""Post-hoc support diagnostic plus nonoverlapping extra times in the same trials."""
import numpy as np
from pathlib import Path
from source import ROOT,WINDOW,WIDTH,read,INDEX
from learn import write,fit,apply,N,H,SPLITS
from threadpoolctl import threadpool_limits
import zlib,json

def run():
    settings=json.loads((ROOT/'settings.json').read_text())
    known=json.loads((ROOT/'ranges.json').read_text())
    w=np.array(settings['methods']['mixture']['weights'])
    assert settings['methods']['mixture']['scales']['window']==1.
    with np.load(ROOT/'statistics.npz') as f:
        trial=f['trial'];s=f['S'];corr=f['corr']
        history=f['energy'];target=f['target'];offsets=f['end']
    r=np.abs(corr[np.isin(trial,SPLITS['train'])])
    left=r[r<.95].max();right=r[r>=.95].min()
    rows=[]
    def record(split,t,start,coef,energy,signal,gram):
        u=w[int(abs(coef)>=.95)]
        loss=u@gram@u
        fir=gram[2,2]
        longer=gram[6,6]
        gap=left<abs(coef)<right
        guard=fir if gap else loss
        rows.append(dict(split=split,trial=t,offset=start,corr=coef,energy=energy,target=signal,
                         fir=fir,fir512=longer,mixture=loss,guard=guard,abstain=int(gap)))
    for j in np.where(np.isin(trial,SPLITS['test']))[0]:
        record('exploratory',trial[j],offsets[j],corr[j],history[j],target[j],s[j])
    extra=[]
    for t in SPLITS['test']:
        xy=[]
        for channel in ('A','C'):
            expected=known[str(t)][channel]
            raw,digest=read(t,channel,expected[0]-INDEX[t][0],WIDTH,False)
            assert digest==expected
            part=zlib.decompressobj().decompress(raw[8:])
            dtype=np.dtype({7:'<f4',9:'<f8'}[int.from_bytes(part[56:60],'little')])
            xy.append(np.frombuffer(part,dtype=dtype,offset=64,count=88688).astype(float))
        for start in [1648,84336]:
            a,c=[v[start:start+WINDOW] for v in xy]
            k,coef=fit(a[:N],c[:N])
            z=apply(a,k)
            for i in (1,32,128):
                np.testing.assert_allclose(z[:,:i],apply(a[:N+i],k),atol=1.e-9)
            energy=(c[:N]**2).mean()
            e=z-c[None,N:]
            gram=(e@e.T)/(H*energy)
            extra.append(gram)
            record('additional',t,start+N,coef,energy,(c[N:]**2).mean(),gram)
    np.savez_compressed(ROOT/'extra_stats.npz',S=np.stack(extra))
    write('diagnostic',rows)
    print('gap',left,right)
    for split in ['exploratory','additional']:
        seq=[d for d in rows if d['split']==split]
        print(split,len(seq),'abstain',sum(d['abstain'] for d in seq))
        b=np.array([d['fir'] for d in seq])
        for key in ['fir','fir512','mixture','guard']:
            y=np.array([d[key] for d in seq])
            print(key,y.mean(),100*(1-y.mean()/b.mean()),int((y-b>.02+1.e-10).sum()),'legacy',
                  np.mean([sum(d[key]*d['energy'] for d in seq if d['trial']==t)/sum(d['target'] for d in seq if d['trial']==t) for t in SPLITS['test']]))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
