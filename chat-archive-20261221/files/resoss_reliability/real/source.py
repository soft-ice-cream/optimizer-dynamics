"""Small, reproducible byte ranges of MAT v5 acceleration data from Zenodo."""
from pathlib import Path
import hashlib,json,zlib,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
URL='https://zenodo.org/api/records/15516419/files/LabStructure_DynamicTestData.zip/content'
# trial, local block, first remote byte, local A offset, local C offset, metadata first byte, length
TRIALS=[
 (1, 'series',396297002,254,1630929,452945647,684),
 (9, 'test9',492326885,254,1218672,497215792,689),
 (10,'block1',402922498,255,1286482,408071560,690),
 (11,'block2',408072250,255,1306779,413301921,689),
 (12,'block3',413302610,255,1419927,418987446,689)]
COUNT=108000
WIDTH=440000

def source(fetch=False):
    digest={}
    if fetch:CACHE.mkdir(exist_ok=True)
    def chunk(key,origin,size,backup,offset):
        path=CACHE/(key+'.part')
        if path.exists(): data=path.read_bytes()
        elif (CACHE/(backup+'.bin')).exists():
            with (CACHE/(backup+'.bin')).open('rb') as f:
                f.seek(offset)
                data=f.read(size)
        elif fetch:
            subprocess.run(['curl.exe' if sys.platform=='win32' else 'curl',
                '-sSfL','--max-time','150','--max-filesize',str(size),'-r',
                f'{origin}-{origin+size-1}','-o',str(path),URL],check=True)
            data=path.read_bytes()
        else:raise FileNotFoundError('Missing cache. Run python source.py --fetch')
        assert len(data)==size
        digest[key]=hashlib.sha256(data).hexdigest()
        return data
    trials={}
    for n,name,start,A,C,md,size in TRIALS:
        d=chunk(f't{n}meta',md,size,('tail' if n==9 else f'text{n}'),42992 if n==9 else 0)
        assert d[:4]==b'PK\x03\x04'
        t=30+int.from_bytes(d[26:28],'little')+int.from_bytes(d[28:30],'little')
        text=zlib.decompress(d[t:],-15)
        assert zlib.crc32(text)==int.from_bytes(d[14:18],'little')
        assert b'Node 25, direction -x' in text and b'Baseline' in text and b'Samples/s): 500' in text
        assert (b'Node 29, direction +x' if n<11 else b'Node 26, direction +x') in text
        vals=[]
        for label,offset in [('A',A),('C',C)]:
            aux=(label=='C' and n>=10)
            raw=chunk(f't{n}{label}',start+offset,WIDTH,'C'+str(n) if aux else name,0 if aux else offset)
            assert int.from_bytes(raw[:4],'little')==15
            z=zlib.decompressobj().decompress(raw[8:])
            assert z[48:55]==('Data1_'+label).encode() and z[56:60]==b'\x07\x00\x00\x00'
            arr=np.frombuffer(z,offset=64,count=COUNT,dtype='<f4').astype(float)
            assert np.isfinite(arr).all()
            vals.append(arr)
        trials[n]=vals
    manifest=ROOT/'ranges.json'
    assert json.loads(manifest.read_text())==digest
    return trials
if __name__=='__main__':
    print('Validated',list(source('--fetch' in sys.argv)))
