"""Package explicit reproducibility inputs. Verify extracted files before delivery."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from tempfile import TemporaryDirectory
import subprocess,sys,re
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT.parent/'resoss_empirical.zip'
    files=[]
    for p in (ROOT,ROOT/'physics',ROOT/'real',ROOT/'results',ROOT/'weights'):
        files.extend(f for f in p.iterdir() if f.is_file() and
                     f.suffix in ('.py','.md','.png','.csv','.npz','.npy','.json'))
    with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(files):z.write(f,ROOT.name+'/'+f.relative_to(ROOT).as_posix())
    print('Packed',len(files),'files',round(dest.stat().st_size/1.e6,2),'MB',flush=True)
    with TemporaryDirectory(dir=ROOT) as folder:
        with ZipFile(dest) as z:
            assert z.testzip() is None
            assert all('cache/' not in k and '/work/' not in k and '__pycache__' not in k for k in z.namelist())
            z.extractall(folder)
        home=Path(folder)/ROOT.name
        for f in home.rglob('*.md'):
            for href in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):
                if '://' not in href:assert (f.parent/href).is_file(),(f,href)
        for file in ('verify.py','physics/verify.py','real/verify.py'):
            subprocess.run([sys.executable,file],cwd=home,check=True)
        demo=(home/'README.md').read_text(encoding='utf8').split('~~~python\n')[1].split('~~~')[0]
        subprocess.run([sys.executable,'-c',demo],cwd=home,check=True)
        print('PASS extracted archive, local links, three verification suites and standalone inference')
if __name__=='__main__':main()
