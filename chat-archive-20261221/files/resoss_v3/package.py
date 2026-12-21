"""Create and verify an offline research bundle, excluding audio and temporary data."""
import zipfile
from pathlib import Path
import subprocess,sys,tempfile,re,hashlib
from data import ROOT,WORK
parent=ROOT.parent
archive=parent/'resoss_v3.zip'
items=[p for p in ROOT.rglob('*') if p.is_file() and not set(p.relative_to(ROOT).parts)&{'work','cache','__pycache__'}]
items.extend(parent/'resoss_v2'/f'{s}.py' for s in ['fit','evaluate','sweep','resoss','signals'])
items.extend((parent/'resoss_v2'/'models').glob('all_*.pt'))
items.extend(parent/'resoss_analysis'/f'{s}.py' for s in ['diagnose','reverse_probe'])
files=sorted(items)
for p in files:
    assert p.is_relative_to(parent) and p.is_file()
    if p.suffix=='.py': compile(p.read_text(encoding='utf-8-sig'),str(p),'exec')
    if p.suffix=='.md':
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if not link.startswith(('https://','http://','#')):
                assert (p.parent/link).resolve() in files,(p,link)
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files: z.write(p,p.relative_to(parent).as_posix())
    z.writestr('SHA256SUMS.txt',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(parent).as_posix()+'\n' for p in files))
WORK.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=WORK) as path, zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert not any('/cache/' in k or '/work/' in k for k in z.namelist())
    z.extractall(path)
    subprocess.run([sys.executable,'verify.py'],cwd=Path(path)/'resoss_v3',check=True)
print(archive,len(files),'files',archive.stat().st_size,'bytes')
