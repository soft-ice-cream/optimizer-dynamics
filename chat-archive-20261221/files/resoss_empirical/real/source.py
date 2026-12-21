"""Read a small portion of two MATLAB arrays in the public ETH/PoliMi archive."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, subprocess, sys, zlib
import numpy as np
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
SITE='https://zenodo.org/api/records/15516419/files/LabStructure_DynamicTestData.zip/content'
OLD=ROOT.parents[1]/'resoss_reliability'/'real'/'cache'
PREV=ROOT.parents[1]/'resoss_risk'/'real'/'cache'
# From ZIP directory of official archive. MAT header offset, TXT header offset, TXT size including ZIP header.
INDEX={
1:(396297002,452945647,684),2:(452946331,459450520,686),
3:(459451206,465557140,686),4:(465557826,471189277,684),
5:(471189961,476229153,687),6:(476229840,481378806,686),
7:(481379492,486855536,685),8:(486856221,492326198,687),
9:(492326885,497215792,689),10:(402922498,408071560,690),
11:(408072250,413301921,689),12:(413302610,418987446,689),
13:(418988135,426957743,689),14:(426958432,433683351,689),
15:(433684040,440493128,689),16:(440493817,446760397,689),
17:(446761086,452944958,689)}
OLD_NAMES={1:'series',9:'test9',10:'block1',11:'block2',12:'block3'}
C_INDEX={1:1630929,9:1218672,10:1286482,11:1306779,12:1419927,13:1984860,14:1677006}
WIDTH=420000
START=6000
WINDOW=4352
COUNT=18

def local(t,kind,off):
    key=f't{t}{kind}.part'
    if (CACHE/key).exists():return CACHE/key,0
    if t in (13,14):return PREV/key,0
    if t in OLD_NAMES:
        if kind=='meta':return (OLD/'tail.bin',42992) if t==9 else (OLD/f'text{t}.bin',0)
        if kind=='C' and t>=10:return OLD/f'C{t}.bin',0
        return OLD/(OLD_NAMES[t]+'.bin'),off
    return CACHE/key,0

def read(t,kind,off,size,fetch):
    block=INDEX[t][1] if kind=='meta' else INDEX[t][0]+off
    path,k=local(t,kind,off)
    if not path.exists() or path.stat().st_size<k+size:
        if not fetch: raise FileNotFoundError(f'Run python source.py --fetch to download trial {t} {kind}')
        CACHE.mkdir(exist_ok=True)
        path=CACHE/f't{t}{kind}.part'
        k=0
        curl=['curl.exe','--ssl-revoke-best-effort'] if sys.platform=='win32' else ['curl']
        subprocess.run(curl+['-fsSL','--range',f'{block}-{block+size-1}','--max-filesize',str(size),
                            '--max-time','60','--retry','2','--retry-delay','2','-o',str(path),SITE],check=True)
    with path.open('rb') as file:
        file.seek(k)
        raw=file.read(size)
    if len(raw)!=size:raise ValueError((t,kind,len(raw)))
    return raw,[block,size,hashlib.sha256(raw).hexdigest()]

def inspect(t,fetch):
    n=INDEX[t][2]
    raw,md=read(t,'meta',0,n,fetch)
    assert raw[:4]==b'PK\x03\x04'
    p=30+int.from_bytes(raw[26:28],'little')+int.from_bytes(raw[28:30],'little')
    txt=zlib.decompress(raw[p:],-15)
    assert zlib.crc32(txt)==int.from_bytes(raw[14:18],'little')
    text=txt.decode('ascii','ignore').splitlines()
    def field(name):return next(s.split(': ',1)[-1] for s in text if s.startswith(name+':'))
    assert 'Samples/s): 500' in '\n'.join(text)
    assert int(field('Test ID'))==t
    assert 'Node 25, direction -x' in field('Data1_C')
    meta=dict(state=field('Structure State'),rms=field('Excitation RMS Level'),direction=field('Excitation Direction'),
              config=field('Sensor Configuration'),aux=field('Data1_A').split('Node ')[1].split(' (')[0])
    return meta,md

def one(t,fetch=False,known=None):
    meta,md=inspect(t,fetch)
    ao=254 if t<10 else 255
    a,ma=read(t,'A',ao,WIDTH,fetch)
    if known:co=known[str(t)]['C'][0]-INDEX[t][0]
    elif t in C_INDEX:co=C_INDEX[t]
    else:
        bo=ao+8+int.from_bytes(a[4:8],'little')
        b,_=read(t,'B_header',bo,8,fetch)
        assert int.from_bytes(b[:4],'little')==15
        co=bo+8+int.from_bytes(b[4:8],'little')
    c,mc=read(t,'C',co,WIDTH,fetch)
    row=dict(info=meta,meta=md,A=ma,C=mc)
    if known: assert known[str(t)]==row
    values=[]
    for name,data in [('A',a),('C',c)]:
        assert int.from_bytes(data[:4],'little')==15
        raw=zlib.decompressobj().decompress(data[8:])
        assert raw[48:55]==('Data1_'+name).encode()
        dtype=np.dtype({7:'<f4',9:'<f8'}[int.from_bytes(raw[56:60],'little')])
        x=np.frombuffer(raw,dtype=dtype,offset=64+START*dtype.itemsize,count=COUNT*WINDOW).astype(float)
        assert np.isfinite(x).all()
        values.append(x.reshape(COUNT,WINDOW))
    return row,values

def load(fetch=False):
    manifest=json.loads((ROOT/'ranges.json').read_text())
    return {t: one(t,fetch,manifest)[1] for t in INDEX}

if __name__=='__main__':
    manifest=ROOT/'ranges.json'
    fetch='--fetch' in sys.argv
    if manifest.exists():
        print({i: v[0].shape for i,v in load(fetch).items()})
    else:
        def get(t):
            try:
                row,_=one(t,fetch)
                print(t,row['info'],flush=True)
                return str(t),row
            except Exception as exc:
                print(t,str(exc),flush=True)
                return str(t),None
        with ThreadPoolExecutor(3) as pool:rows=dict(pool.map(get,INDEX))
        if not all(rows.values()): raise RuntimeError('Incomplete dataset')
        manifest.write_text(json.dumps(rows,indent=2),encoding='utf8')
