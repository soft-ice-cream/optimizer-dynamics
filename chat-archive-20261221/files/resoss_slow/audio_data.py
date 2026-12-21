"""Extract causal DFT coordinates. Neither titles, instruments nor targets enter the network."""
from pathlib import Path
import csv, hashlib, io, json, os, re, sys, tarfile, wave, argparse
import numpy as np
from get_audio import FILES,digest
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'
CACHE=WORK/'downloads'
OUT=ROOT/'results'
DATA=ROOT/'data'
WEIGHTS=ROOT/'weights'
OLD=ROOT.parent/'resoss_v3'/'real'
PHASES=(2,3,4)
H=12
GAPS=(1,2,4,8)
N=H+max(GAPS)
TRAIN_STARTS=(1,4,9,14,19)
BASE_START=4
for d in [OUT,DATA,WEIGHTS,WORK]:d.mkdir(parents=True,exist_ok=True)

def previous_ids():
    f=DATA/'previous_ids.txt'
    if f.exists():return set(f.read_text(encoding='utf8').splitlines())
    ids=sorted(set(q['instrument'] for q in csv.DictReader((OLD/'by_note.csv').open(encoding='utf8'))))
    assert len(ids)==25
    f.write_text('\n'.join(ids)+'\n',encoding='utf8')
    return set(ids)
def training_partition(inst):
    return 'dev' if int(hashlib.sha256(inst.encode()).hexdigest()[:8],16)%5==0 else 'fit'
def paths(split):
    if split=='sol':
        items=[CACHE/FILES[k][1] for k in ('sol','csv')]
        assert all(digest(f)==FILES[k][4] for f,k in zip(items,['sol','csv']))
        return items
    if split=='valid':
        f=CACHE/FILES['valid'][1]
        assert f.stat().st_size==FILES['valid'][3] and digest(f)==FILES['valid'][4]
        return [f]
    head=CACHE/'train.part'
    if not head.exists():head=OLD/'cache'/'train.part'
    assert digest(head,'sha256')=='a8a1213c2dc00fb807f832fe17c599106f05a6e0b48d95f0acaed27305647932'
    if split=='sample':return [head]
    more=CACHE/FILES['more'][1]
    assert more.stat().st_size==FILES['more'][3]
    return [head,more]
class Stream:
    def __init__(self,files):
        self.files=iter(files)
        self.f=None
    def read(self,n):
        r=bytearray()
        while len(r)<n:
            if self.f is None:
                p=next(self.files,None)
                if p is None:break
                self.f=p.open('rb')
            x=self.f.read(n-len(r))
            if not x:self.close()
            else:r.extend(x)
        return bytes(r)
    def close(self):
        if self.f is not None:
            self.f.close()
            self.f=None
def extract(data,sr,pitch,k=4):
    L=round(sr*.064)
    A=data[:(len(data)//L)*L].reshape(-1,L)
    f=440*2**((pitch-69)/12)*np.arange(1,k+1)
    bins=np.rint(f*L/sr).astype(int)
    assert len(set(bins))==k and min(bins)>0 and max(bins)<L//2
    z=np.fft.rfft(A,axis=1)[:,bins]*(2/L)
    z*=np.exp(-2j*np.pi*np.arange(len(z))[:,None]*f*L/sr)
    return z,(A**2).mean(1)
def frame(z,rms2,k,start):
    if len(z)<start+N:return None
    u=z[start:start+N,[0,k-1]]
    rms=np.sqrt(rms2[start:start+H].mean())
    if rms<1e-12 or np.min(np.sqrt(np.mean(abs(u[:H])**2,0)))<.05*rms:return None
    # A start-relative demodulation fixes the oscillator's (arbitrary) origin.
    return u.copy()
def add(dest,grp,inst,note,pitch,raw,sol,ks):
    with wave.open(io.BytesIO(raw),'rb') as f:
        sr=f.getframerate()
        assert f.getnchannels()==1 and f.getsampwidth()==2 and sr==(44100 if sol else 16000)
        data=np.frombuffer(f.readframes(round(sr*.064)*(max(TRAIN_STARTS)+N)),dtype='<i2')/32768.
    z,rms2=extract(data,sr,pitch)
    hz=440*2**((pitch-69)/12)
    for start in (TRAIN_STARTS if grp=='fit' else [BASE_START]):
        for k in ks:
            u=frame(z,rms2,k,start)
            if u is None:continue
            u*=np.exp(2j*np.pi*start*hz*np.array([1,k])*round(sr*.064)/sr)
            dest.setdefault((grp,k),[]).append((inst,note,start,pitch,u))
def batch(split):
    ps=paths(split)
    manifest={p.name:{'bytes':p.stat().st_size,'sha256':digest(p,'sha256')} for p in ps}
    sol=split=='sol'
    prev=previous_ids()
    if sol:
        with ps[1].open(encoding='utf-8-sig') as f:
            meta={r['Path']:r for r in csv.DictReader(f)}
        assert len(meta)==2913
        ps=ps[:1]
    seen=set()
    dest={}
    acoustic=eligible=prev_count=0
    src=Stream(ps)
    try:
        with tarfile.open(fileobj=src,mode='r|gz',bufsize=1024*256) as tf:
            for file in tf:
                name=file.name.removeprefix('./')
                if not file.isfile() or not name.lower().endswith('.wav') or Path(name).name.startswith('._'):continue
                assert file.size<3000000
                # Read the member fully even if ineligible. A truncated member is not counted.
                raw=tf.extractfile(file).read()
                assert len(raw)==file.size and name not in seen
                seen.add(name)
                if sol:
                    row=meta[name];inst=row['Instrument (abbr.)'];pitch=int(row['Pitch ID'])
                    note=name;grp=split
                else:
                    m=re.fullmatch(r'nsynth-(train|valid)/audio/([a-z]+_acoustic_[0-9]+)-([0-9]+)-[0-9]+\.wav',name)
                    if m is None:continue
                    assert (m[1]=='valid')==(split=='valid')
                    inst=m[2];pitch=int(m[3]);note=Path(name).stem
                    if split=='valid' and inst in prev:
                        prev_count+=1;continue
                    grp=training_partition(inst) if split=='train' else split
                acoustic+=1
                if not 40<=pitch<=84:continue
                eligible+=1
                add(dest,grp,inst,note,pitch,raw,sol,(2,) if split in ('train','sample') else PHASES)
    except (tarfile.ReadError,EOFError) as e:
        if split not in ('train','sample') or 'unexpected end of data' not in str(e):raise
    finally:src.close()
    if sol:assert seen==set(meta)
    if split=='valid':assert len(seen)==12678
    summary=dict(full_wav=len(seen),acoustic=acoustic,prior_excluded=prev_count,eligible=eligible,
                 files=manifest,parts={})
    for (grp,k),rows in dest.items():
        inst,notes,start,pitch,arr=map(np.asarray,zip(*rows))
        if grp in ('fit','dev'):assert not set(inst)&prev
        if grp=='valid':
            for old in ['fit','dev']:
                with np.load(DATA/f'{old}2.npz') as prior:assert not set(inst)&set(prior['ids'])
        path=(WORK if grp=='sample' else DATA)/f'{grp}{k}.npz'
        np.savez_compressed(path,ids=inst,note=notes,start=start,pitch=pitch,z=arr.astype(np.complex64))
        summary['parts'][f'{grp}{k}']=dict(rows=len(rows),notes=len(set(notes)),ids=len(set(inst)))
    print(split,summary,flush=True)
    if split=='sample':
        assert len(seen)==1722 and len(dest['sample',2])==272
    else:
        (DATA/f'{split}_manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    return summary
def read(tag):
    with np.load((WORK if tag.startswith('sample') else DATA)/f'{tag}.npz') as f:return dict(f)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('splits',nargs='+',choices=['sample','train','valid','sol'])
    for s in p.parse_args().splits:batch(s)
