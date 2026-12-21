from physics import ROOT,WORK
import sys,re,subprocess,zipfile,tempfile,hashlib
files=sorted(p for p in ROOT.rglob('*') if p.is_file() and not set(p.relative_to(ROOT).parts)&{'work','cache','__pycache__'})
for f in files:
    if f.suffix=='.py':compile(f.read_text(encoding='utf-8-sig'),str(f),'exec')
    if f.suffix=='.md':
        for link in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):
            if not link.startswith(('https://','http://','#')): assert (f.parent/link).resolve() in files,link
dest=ROOT.parent/'resoss_reliability.zip'
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p,p.relative_to(ROOT.parent).as_posix())
    z.writestr('SHA256SUMS.txt',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT.parent).as_posix()+'\n' for p in files))
with tempfile.TemporaryDirectory(dir=WORK) as d,zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    z.extractall(d)
    for program in ('verify.py','real/verify.py','demo.py'):
        subprocess.run([sys.executable,program],cwd=ROOT.__class__(d)/ROOT.name,check=True)
print('Offline checks passed.',dest,len(files),dest.stat().st_size)
