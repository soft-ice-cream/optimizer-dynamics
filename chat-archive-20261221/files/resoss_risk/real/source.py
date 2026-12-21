"""Read hashed MAT V5 prefixes from the official ETH/PoliMi dataset. Network is opt-in."""
from pathlib import Path
import sys,json,subprocess,zlib,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
PREV=ROOT.parents[1]/'resoss_reliability'/'real'/'cache'
URL='https://zenodo.org/api/records/15516419/files/LabStructure_DynamicTestData.zip/content'
TRIALS=[ # test, start byte, local A, local C, text offset, text bytes, channel byte count, legacy file
    (1,396297002,254,1630929,452945647,684,460000,'series'),
    (10,402922498,255,1286482,408071560,690,500000,'block1'),
    (11,408072250,255,1306779,413301921,689,500000,'block2'),
    (12,413302610,255,1419927,418987446,689,500000,'block3'),
    (13,418988135,255,1984860,426957743,689,420000,''),
    (14,426958432,255,1677006,433683351,689,420000,'')]
COUNTS={1:3,10:6,11:6,12:6,13:19,14:19}

def load(fetch=False):
    manifest={}
    def get(key,start,n,base,offset):
        path=CACHE/(key+'.part')
        if path.exists() and path.stat().st_size==n:
            raw=path.read_bytes()
        elif base and (PREV/(base+'.bin')).exists():
            with (PREV/(base+'.bin')).open('rb') as f:
                f.seek(offset)
                raw=f.read(n)
        elif fetch:
            CACHE.mkdir(exist_ok=True)
            cmd=['curl.exe','--ssl-revoke-best-effort'] if sys.platform=='win32' else ['curl']
            subprocess.run(cmd+['-fsSL','-r',f'{start}-{start+n-1}','--max-time','180',
                                '--max-filesize',str(n),'-o',str(path),URL],check=True)
            raw=path.read_bytes()
        else: raise FileNotFoundError(f'No local cache for {key}. Use python source.py --fetch')
        assert len(raw)==n
        manifest[key]=[start,n,hashlib.sha256(raw).hexdigest()]
        return raw
    out={}
    for t,first,a,c,md,size,width,base in TRIALS:
        b=get(f't{t}meta',md,size,f'text{t}',0)
        assert b[:4]==b'PK\x03\x04'
        off=30+int.from_bytes(b[26:28],'little')+int.from_bytes(b[28:30],'little')
        txt=zlib.decompress(b[off:],-15)
        assert zlib.crc32(txt)==int.from_bytes(b[14:18],'little')
        assert b'Node 25, direction -x' in txt and b'Baseline' in txt and b'Samples/s): 500' in txt
        assert (b'Node 29, direction +x' if t<11 else b'Node 26, direction +x') in txt
        start=108000 if t<13 else 6000
        length=4352*COUNTS[t]
        vals=[]
        for key,k in [('A',a),('C',c)]:
            aux=key=='C' and t>=10
            raw=get(f't{t}{key}',first+k,width,f'C{t}' if aux else base,0 if aux else k)
            assert int.from_bytes(raw[:4],'little')==15
            z=zlib.decompressobj().decompress(raw[8:])
            assert z[48:55]==('Data1_'+key).encode()
            dtype={7:np.dtype('<f4'),9:np.dtype('<f8')}[int.from_bytes(z[56:60],'little')]
            x=np.frombuffer(z,dtype=dtype,offset=64+dtype.itemsize*start,count=length).astype(float)
            assert np.isfinite(x).all()
            vals.append(x.reshape(-1,4352))
        out[t]=vals
    check=ROOT/'ranges.json'
    if '--record' in sys.argv and not check.exists():
        check.write_text(json.dumps(manifest,indent=2))
    assert json.loads(check.read_text())==manifest
    return out

if __name__=='__main__':
    print({t:len(xs[0]) for t,xs in load('--fetch' in sys.argv).items()})
