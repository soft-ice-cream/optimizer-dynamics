"""Package only reproducibility files, then verify the extracted archive offline."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import sys,subprocess,tempfile,re
ROOT=Path(__file__).resolve().parent
def main():
    name=ROOT.parent/'resoss_risk.zip'
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.py','.md','.png')]
    files.extend(p for p in (ROOT/'results').iterdir() if p.is_file() and p.suffix in ('.npz','.csv'))
    files.extend(ROOT/'real'/v for v in ['README.md','protocol.md','source.py','verify.py','calibrate.py','segments.csv','metrics.json','ranges.json'])
    with ZipFile(name,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(files):
            z.write(p,'resoss_risk/'+p.relative_to(ROOT).as_posix())
    print('Packed',len(files),'files',round(name.stat().st_size/1.e6,2),'MB',flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        with ZipFile(name) as z:
            assert z.testzip() is None
            assert not any('cache/' in key or '__pycache__' in key or 'extra.py' in key for key in z.namelist())
            z.extractall(folder)
        work=Path(folder)/'resoss_risk'
        for md in work.rglob('*.md'):
            for href in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf8')):
                if '://' not in href:assert (md.parent/href).is_file(),(md,href)
        for arg in ['verify.py','real/verify.py']:
            subprocess.run([sys.executable,arg],cwd=work,check=True)
        demo=(work/'README.md').read_text(encoding='utf8').split('~~~python\n')[1].split('~~~')[0]
        subprocess.run([sys.executable,'-c',demo],cwd=work,check=True)
    print('Verified archive, internal links and example.')
if __name__=='__main__':main()
