"""Try to recover two additional official MAT header and channel ranges, under 3 MB."""
from pathlib import Path
import zlib,sys,subprocess
ROOT=Path(__file__).resolve().parent
C=ROOT/'cache'
C.mkdir(exist_ok=True)
def get(name,start,n):
    p=C/name
    if not p.exists() or p.stat().st_size!=n:
        subprocess.run((['curl.exe','--ssl-revoke-best-effort'] if sys.platform=='win32' else ['curl'])+['-fsSL','-r',f'{start}-{start+n-1}',
                    '--max-time','70','--max-filesize',str(n),'-o',str(p),
                    'https://zenodo.org/api/records/15516419/files/LabStructure_DynamicTestData.zip/content'],check=True)
    b=p.read_bytes()
    assert len(b)==n
    return b
def i(x):
    assert int.from_bytes(x[:4],'little')==15
    return int.from_bytes(x[4:8],'little')+8
def meta(t,md):
    raw=get(f't{t}meta.part',md,689)
    k=30+int.from_bytes(raw[26:28],'little')+int.from_bytes(raw[28:30],'little')
    print(t,zlib.decompress(raw[k:],-15).decode('latin1')[:1600],flush=True)
def pull(t,start):
    A=255
    aa=i(get(f'm{t}a',start+A,16))
    bb=i(get(f'm{t}b',start+A+aa,16))
    print('offsets',t,A,A+aa+bb,flush=True)
    for key,offset in [('A',A),('C',A+aa+bb)]:
        chunk=get(f't{t}{key}.part',start+offset,420000)
        print(t,key,i(chunk),len(zlib.decompressobj().decompress(chunk[8:])),flush=True)
if __name__=='__main__':
    if '--fetch' in sys.argv:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as ex:
            res=[ex.submit(pull,t,start) for t,start in [(13,418988135),(14,426958432)]]
            for h in res:h.result()
    else:
        meta(13,426957743)
        meta(14,433683351)
