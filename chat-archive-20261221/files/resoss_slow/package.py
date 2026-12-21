"""Create a local archive, then verify hashes, inference and recalculation in a fresh directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import os,sys,subprocess,csv,math
from study import ROOT, filehash

DIRECTORIES={'audit_audio','audit_math','audit_literature','audit_control','physics','data','results','weights'}
TYPES={'.md','.py','.npz','.json','.txt','.csv','.png'}
WORK={f'{key}_{tag}.npz' for key in ('phys','hidden') for tag in ('train','dev','test','stress')}
WORK.update({'train_control.npz','train_orbit.npz','train_step.npz'})
REPLICA={'dev.npz','test.npz','stress.npz'}|{f'train{i}.npz' for i in range(12)}
def files():
    paths=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in {'.py','.md','.png','.json'}]
    for label in DIRECTORIES:
        for p in (ROOT/label).rglob('*'):
            if p.is_file() and p.suffix in TYPES and '__pycache__' not in p.parts:paths.append(p)
    paths.extend(ROOT/'work'/p for p in WORK)
    paths.extend(ROOT/'work'/'replica'/p for p in REPLICA)
    for p in sorted(paths):
        assert p.resolve().is_relative_to(ROOT) and p.is_file() and not p.is_symlink()
        rel=p.relative_to(ROOT).as_posix()
        assert not rel.startswith('work/downloads/') and not rel.endswith('/vibrato2.npz')
        yield p,rel

def compare_csv(a,b):
    with a.open(encoding='utf-8-sig',newline='') as f,b.open(encoding='utf-8-sig',newline='') as g:
        for row1,row2 in zip(csv.reader(f),csv.reader(g),strict=True):
            for x,y in zip(row1,row2,strict=True):
                if x==y:continue
                assert math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=1.e-9),(a.name,x,y)

def verify(path):
    with TemporaryDirectory(dir=ROOT/'work',prefix='check_') as tmp:
        assert Path(tmp).resolve().parent==(ROOT/'work').resolve()
        with ZipFile(path) as z:
            assert len(z.namelist())==len(set(z.namelist()))
            for name in z.namelist():
                assert (Path(tmp)/name).resolve().is_relative_to(Path(tmp).resolve()/ROOT.name)
            assert z.testzip() is None
            z.extractall(tmp)
        folder=Path(tmp)/ROOT.name
        env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
        def check(*cmd):
            subprocess.run([sys.executable,'-B',*cmd],cwd=folder,check=True,env=env)
        check('verify_release.py')
        check('study.py','physics','audio','rotor','extra','--check')
        check('-W','error','analyze.py')
        tables=['metrics','instrument','seeds','paired','physical_paired','subgroups',
                'confirm','gaps','gain','articulation','rotor_pass']
        for key in tables:
            compare_csv(ROOT/'results'/f'{key}.csv',folder/'results'/f'{key}.csv')
        print('Clean extraction and all',len(tables),'recalculated tables passed.',flush=True)

def main():
    path=ROOT.parent/'resoss_slow.zip'
    if path.exists():raise FileExistsError('Archive already exists. Use --check for a fresh verification.')
    manifest=[]
    with ZipFile(path,'x',allowZip64=True) as z:
        for p,rel in files():
            manifest.append(f'{filehash(p)}  {rel}\n')
            z.write(p,ROOT.name+'/'+rel,compress_type=ZIP_STORED if p.suffix in ('.npz','.png') else ZIP_DEFLATED)
        z.writestr(ROOT.name+'/SHA256SUMS.txt',''.join(manifest).encode('utf8'),compress_type=ZIP_DEFLATED)
    print('Packed',len(manifest),'files plus SHA256SUMS.txt',path.stat().st_size,'bytes',filehash(path),flush=True)
    verify(path)
if __name__=='__main__':
    if not __debug__:raise ValueError('Run without Python -O')
    if sys.argv[1:]==['--check']:verify(ROOT.parent/'resoss_slow.zip')
    elif len(sys.argv)==1:main()
    else:raise ValueError('Use no arguments to build or --check to verify.')
