"""Order phasors from the four measured acceleration channels. No tachometer input."""
from audio_data import *
import zipfile
SITE='https://zenodo.org/records/14388093/files/'
ROTOR={'Baseline':'5c8c48af4d5a565dfdb388f9d9b958b5',
'Misalignment_NDE':'95e0b84da1e84aac930c51906c220926',
'Unbalance_DE':'90b28adf7fe70aa4c17d3af17515056e',
'Unbalance_NDE':'275910fa84b138179b85c8d53606259b',
'Bearing':'8282a24b61e926789add7659bb8fb6f1',
'Bearing+Unbalance':'b792b0bcae6b7e8a68708c2b2139f6e1'}
L=1200
def locate(name):
    p=CACHE/(name+'.zip')
    if name=='Baseline' and (CACHE/'Baseline.prefix').exists():
        alt=CACHE/'Baseline.prefix'
        if alt.stat().st_size==279825671:p=alt
    if p.exists() and digest(p)==ROTOR[name]:return p
    raise ValueError('Missing, incomplete or unexpected archive '+name)
def parse(raw,f):
    h=raw.index(b'X_Value')
    a=raw.index(b'\n',h)
    table=raw[h:a].lower().split(b'\t')
    assert b'trig' in table[2] and all(b'accel' in x for x in table[3:7]),table[:8]
    values=np.loadtxt(io.BytesIO(raw[a+1:]),delimiter=b'\t',usecols=(0,3,4,5,6),max_rows=(BASE_START+N)*L)
    assert len(values)==(BASE_START+N)*L and np.all(np.diff(values[:,0])==1)
    data=values[L*BASE_START:,1:].reshape(N,L,4)
    data=data-data.mean(1,keepdims=True)
    fft=(2/L)*np.fft.rfft(data,axis=1)[:,np.arange(1,5)*(f//5),:]
    scale=np.sqrt((data[:H]**2).mean((0,1)))
    return fft.transpose(2,0,1),scale
def read_archive(key):
    p=locate(key)
    dest={k:[] for k in PHASES}
    count={}
    with zipfile.ZipFile(p) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith('.lvm'):continue
            m=re.search(r'(10|20|30|40)\s*Hz',name,flags=re.I)
            assert m,name
            f=int(m[1]);count[f]=count.get(f,0)+1
            id_=key+'_'+str(f)
            record=id_+'_'+str(count[f])
            assert z.getinfo(name).file_size<8_000_000
            w,s=parse(z.read(name),f)
            for c,(v,rms) in enumerate(zip(w,s)):
                if rms<1.e-12:continue
                for k in PHASES:
                    pair=v[:,[0,k-1]]
                    strength=np.min(np.sqrt((abs(pair[:H])**2).mean(0)))/rms
                    dest[k].append((id_,record,BASE_START,f,pair,key,c,strength,strength>=.05,name))
    assert count=={10:50,20:50,30:50,40:50},count
    print(key,count,flush=True)
    for k,rows in dest.items():
        d=dict(zip(('ids','note','start','frequency','z','condition','sensor','strength','eligible','source'),map(np.asarray,zip(*rows))))
        d['z']=d['z'].astype('complex64')
        np.savez_compressed(WORK/f'orders_{key}_{k}.npz',**d)
def join():
    summary={}
    for k in PHASES:
        parts=[]
        for key in ROTOR:
            with np.load(WORK/f'orders_{key}_{k}.npz') as f:parts.append(dict(f))
        d={key:np.concatenate([f[key] for f in parts]) for key in parts[0]}
        assert len(set(d['note']))==1200
        assert len(set(d['ids']))==24
        np.savez_compressed(DATA/f'rotor{k}.npz',**d)
        summary[k]=dict(all=len(d['ids']),records=len(set(d['note'])),passed=int(d['eligible'].sum()),
                         groups=len(set(d['ids'][d['eligible']])))
    (DATA/'rotor_manifest.json').write_text(json.dumps(dict(md5=ROTOR,parts=summary),indent=2))
    print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--keys',nargs='+',choices=list(ROTOR),default=list(ROTOR))
    p.add_argument('--join',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    for key in args.keys:
        if args.resume and all((WORK/f'orders_{key}_{k}.npz').exists() for k in PHASES):continue
        read_archive(key)
    if args.join or len(args.keys)==len(ROTOR):join()
