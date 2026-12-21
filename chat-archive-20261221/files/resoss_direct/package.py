"""Make an offline release and execute the bundled verification suites in a clean directory."""
from pathlib import Path
import sys,subprocess,re
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parent
def main():
    dest=ROOT.parent/'resoss_direct.zip'
    files=[]
    for path in (ROOT,ROOT/'real',ROOT/'results',ROOT/'weights',ROOT/'controls'):
        files.extend(f for f in path.iterdir() if f.is_file() and f.suffix in
                     ('.py','.md','.csv','.npz','.json','.npy','.png'))
    with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(files):z.write(f,'resoss_direct/'+f.relative_to(ROOT).as_posix())
    print('Packed',len(files),'files',round(dest.stat().st_size/1.e6,2),'MB',flush=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        with ZipFile(dest) as z:
            assert z.testzip() is None
            assert all('cache/' not in k and '/work/' not in k and '__pycache__' not in k for k in z.namelist())
            z.extractall(temp)
        base=Path(temp)/'resoss_direct'
        for md in base.rglob('*.md'):
            for href in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf8')):
                if '://' not in href:assert (md.parent/href).is_file(),(md,href)
        for f in ('generate.py --stage verify','verify.py','verify_inference.py','verify_vpolicy.py','real/verify.py'):
            subprocess.run([sys.executable,*f.split()],cwd=base,check=True)
        demo=(base/'README.md').read_text(encoding='utf8').split('~~~python\n')[1].split('~~~')[0]
        subprocess.run([sys.executable,'-c',demo],cwd=base,check=True)
        print('PASS integrity, local links, 5 offline checks and deployed model example')
if __name__=='__main__':main()
