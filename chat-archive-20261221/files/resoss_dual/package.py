"""Offline research bundle, checked with only included files."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from tempfile import TemporaryDirectory
import sys,re,subprocess
ROOT=Path(__file__).resolve().parent
def main():
    target=ROOT.parent/'resoss_dual.zip'
    dirs=[ROOT,ROOT/'ideal',ROOT/'probe',ROOT/'weights',ROOT/'results']
    paths=sorted(p for d in dirs for p in d.iterdir() if p.is_file() and p.suffix in
                ('.py','.md','.npy','.npz','.csv','.json','.png'))
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths:z.write(p,ROOT.name+'/'+p.relative_to(ROOT).as_posix())
    print('bundle',len(paths),target.stat().st_size,flush=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        with ZipFile(target) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        base=Path(tmp)/ROOT.name
        assert not (base/'work').exists()
        for md in base.rglob('*.md'):
            for h in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf8')):
                if '://' not in h:assert (md.parent/h).exists(),(md,h)
        for f in ('verify.py','ideal/verify.py','probe/verify.py'):
            subprocess.run([sys.executable,f],cwd=base,check=True)
        demo=(base/'README.md').read_text(encoding='utf8').split('~~~python\n')[1].split('~~~')[0]
        subprocess.run([sys.executable,'-c',demo],cwd=base,check=True)
        print('PASS full offline bundle, primary, ideal, probe, links, example')
if __name__=='__main__':main()
