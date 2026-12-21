"""Causal held-out musical windows beyond the old waveform decoding boundary."""
from rotorx_core import *
import tarfile,wave,io,re
from collections import Counter
DOWNLOADS=ORIG/'work'/'downloads'
LATE=('musiclate','solate')
OLD=('sol','electronic','synthetic','revisited')
START=39
def audio_files(prefix):
    meta={'musiclate':'valid','solate':'sol'}[prefix]
    manifest=json.loads((SRC/(meta+'_manifest.json')).read_text(encoding='utf8'))
    out=[]
    for name,item in manifest['files'].items():
        p=DOWNLOADS/name
        with p.open('rb')as f:token=hashlib.file_digest(f,'sha256').hexdigest()
        if p.stat().st_size!=item['bytes']or token!=item['sha256']:raise ValueError(name)
        out.append(dict(prefix=prefix,name=name,bytes=p.stat().st_size,sha256=token))
    return out
def observed_file(prefix,m,truth=False):
    return CACHE/f'{prefix}_{m}{"_labels"if truth else""}.npz'
def verification():
    train=load(SRC/'fit2.npz');dev=load(SRC/'dev2.npz')
    for k in ('ids','note'):assert not set(train[k])&set(dev[k])
    return {k:set(train[k])|set(dev[k])for k in ('ids','note')}
def legacy(sol):
    result={}
    for k in ('sol',)if sol else (*OLD[1:],'valid'):
        for m in (2,3,4):
            p=SRC/f'{k}{m}.npz'
            if not p.exists():continue
            d=load(p)
            assert np.all(d['start']==4)
            for j,note in enumerate(d['note']):
                assert (note,m)not in result
                result[note,m]=d['z'][j]
    return result
def metadata(sol):
    if not sol:return {}
    with (DOWNLOADS/'TinySOL_metadata.csv').open(encoding='utf-8-sig')as f:
        d={r['Path']:r for r in csv.DictReader(f)}
    assert len(d)==2913
    return d
def entries(sol,meta):
    path=DOWNLOADS/('TinySOL.tar.gz'if sol else'nsynth-valid.tar.gz')
    names=set()
    with tarfile.open(path,mode='r|gz',bufsize=262144)as bundle:
        for entry in bundle:
            name=entry.name.removeprefix('./')
            if not entry.isfile()or not name.lower().endswith('.wav')or Path(name).name.startswith('._'):continue
            assert entry.size<3_000_000 and name not in names
            names.add(name)
            if sol:
                row=meta[name]
                inst=row['Instrument (abbr.)']
                family=row['Family'];pitch=int(row['Pitch ID']);kind='sol';note=name
            else:
                m=re.fullmatch(r'nsynth-valid/audio/([a-z]+_(acoustic|electronic|synthetic)_[0-9]+)-([0-9]+)-[0-9]+\.wav',name)
                if not m:raise ValueError(name)
                inst=m[1];family=inst.split('_')[0];kind=m[2];pitch=int(m[3]);note=Path(name).stem
            yield inst,family,kind,note,pitch,bundle.extractfile(entry).read()
    if sol:assert names==set(meta)
    else:assert len(names)==12678
def process(buf,sol,pitch):
    with wave.open(io.BytesIO(buf),'rb')as f:
        sr=f.getframerate();L=round(sr*.064)
        assert sr==(44100 if sol else 16000)and f.getnchannels()==1 and f.getsampwidth()==2
        num=f.getnframes()
        v=np.frombuffer(f.readframes((START+20)*L),dtype='<i2')/32768.
    assert len(v)==min(num,(START+20)*L)
    nf=len(v)//L
    a=v[:nf*L].reshape(nf,L)
    freq=440.*2.**((pitch-69.)/12.)*np.arange(1,5)
    bins=np.rint(freq*L/sr).astype(int)
    assert min(bins)>0 and max(bins)<L//2 and len(set(bins))==4
    z=np.fft.rfft(a,axis=1)[:,bins]*(2./L)
    z*=char(-2.*np.pi*np.arange(nf)[:,None]*freq*L/sr)
    return a,z,bins,L,sr
def sample_pair(a,z,pitch,L,sr,m,j):
    if len(a)<j+20:return None
    x=z[j:j+20,[0,m-1]]
    sig=np.sqrt(np.mean(np.mean(a[j:j+H]**2,axis=1)))
    if sig<1.e-12 or np.min(np.sqrt(np.mean(abs(x[:H])**2,axis=0)))<.05*sig:return None
    hz=440.*2.**((pitch-69.)/12.)
    x=x*char(2.*np.pi*j*hz*np.array([1,m])*L/sr)
    return x.astype(np.complex64)
def perturb(frame,bins,m):
    L=len(frame)
    d=np.fft.rfft(frame)
    d[bins[m-1]]+=.13j*L
    other=np.fft.irfft(d,n=L)
    err=(2./L)*abs(np.fft.rfft(other)-np.fft.rfft(frame))
    assert err[bins[m-1]]>.25 and err[bins[0]]<1.e-12
    return float(err[bins[0]])
def build(prefix):
    sol=prefix=='solate'
    files=audio_files(prefix)
    exclude=set((SRC/'previous_notes.txt').read_text(encoding='utf8').splitlines())
    retain=verification()
    former=legacy(sol)
    old_total=len(former)
    items={m:[]for m in (2,3,4)}
    counts=Counter()
    high=leak=0.
    eligible=0
    for inst,family,kind,note,pitch,buf in entries(sol,metadata(sol)):
        counts['files']+=1
        if not 40<=pitch<=84:continue
        counts['in_range']+=1
        if not sol:
            assert inst not in retain['ids']and note not in retain['note']
        a,z,bins,L,sr=process(buf,sol,pitch)
        for m in (2,3,4):
            previous=former.pop((note,m),None)
            if previous is None:continue
            match=sample_pair(a,z,pitch,L,sr,m,4)
            if match is None:raise ArithmeticError((note,m))
            delta=float(np.max(abs(match-previous)));high=max(high,delta)
            counts['old']+=1
        if not sol and note in exclude:
            counts['excluded']+=1
            continue
        if len(a)<START+20:
            counts['short']+=1
            continue
        eligible+=1
        for m in (2,3,4):
            x=sample_pair(a,z,pitch,L,sr,m,START)
            if x is None:
                counts['weak'+str(m)]+=1
                continue
            if len(items[m])%37==0:
                leak=max(leak,perturb(a[START+T[-1]],bins,m))
                counts['perturb']+=1
            items[m].append((inst,note,kind,family,pitch,x))
    assert len(former)==0 and counts['old']==old_total and high<1.e-7
    assert counts['in_range']==eligible+counts['short']+counts['excluded']
    rows=[]
    for m,values in items.items():
        assert len(values)+counts['weak'+str(m)]==eligible
        ids,notes,kind,family,pitch,x=map(np.asarray,zip(*values))
        assert len(notes)==len(set(notes))
        signals=dict(ids=ids,note=notes,origin=kind,family=family,pitch=pitch,start=np.full(len(ids),START))
        archive(observed_file(prefix,m),dict(**signals,hist=x[:,:H],ref=x[:,T,0]),True)
        archive(observed_file(prefix,m,True),dict(note=notes,target=x[:,T,1]),True)
        rows.append(dict(prefix=prefix,m=m,files=counts['files'],in_range=counts['in_range'],
              excluded=counts['excluded'],short=counts['short'],weak=counts['weak'+str(m)],usable=len(ids),
              groups=len(set(ids)),old=counts['old'],old_error=high,changed=counts['perturb'],
              leak=leak,L=L,sr=sr,first=START*L,first_target=(START+T[0])*L,stop=(START+20)*L,
              zero_ref=int((x[:,T,0]==0.).sum()),zero_y=int((x[:,T,1]==0.).sum())))
        print(rows[-1],flush=True)
    write(f'audio_files_{prefix}',files)
    write(f'audio_material_{prefix}',rows)
def sample(prefix,m,truth=False):
    if prefix in LATE:
        d=load(observed_file(prefix,m))
        d['hist']=d['hist'].astype(complex)
        d['ref']=d['ref'].astype(complex)
        if truth:
            y=load(observed_file(prefix,m,True))
            assert np.array_equal(y['note'],d['note'])
            raw=y['target'].astype(complex)
    else:
        if prefix=='vibrato' and m!=2:raise ValueError
        p=(ORIG/'work'if prefix=='vibrato'else SRC)/f'{prefix}{m}.npz'
        d=load(p);z=d.pop('z').astype(complex)
        d.update(hist=z[:,:H],ref=z[:,T,0])
        if truth:raw=z[:,T,1]
    if truth:d.update(target=unit(raw),power=abs(raw)**2)
    d['m']=m
    assert np.isfinite(d['hist']).all()and np.isfinite(d['ref']).all()
    return d
if __name__=='__main__':
    for p in sys.argv[1:]or LATE:build(p)
