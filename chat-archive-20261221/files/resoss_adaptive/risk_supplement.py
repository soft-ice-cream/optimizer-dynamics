"""Small supplement for the threshold analysis. The simulation tables stay in the main archive."""
from release import HERE,BASE,ROOT,indexcheck
import zipfile,hashlib,json,tempfile,sys,subprocess,os
def paths():
    yield BASE/'研究主线与长期记录.md'
    for name in ('本轮结论.md','后验误差与决策损害.md','threshold_view.html','audit.py','release.py','risk_supplement.py','requirements-cpu.txt'):
        yield HERE/name
    yield from HERE.glob('threshold_*.py')
    yield from ROOT.glob('threshold_*.csv')
    yield from ROOT.glob('*.md')
    for folder in ('state_tracking','stochastic_dynamics_demo'):
        for f in (BASE/folder).rglob('*'):
            if f.is_file() and f.suffix.lower() in ('.md','.html','.csv','.py','.png','.svg','.json'):
                yield f
    for name in ('tilt_runs','mixed_runs'):yield ROOT/(name+'.csv')
def check(target):
    h=hashlib.sha256(target.read_bytes()).hexdigest()
    assert target.with_suffix('.zip.sha256').read_text().split()==[h,target.name]
    with zipfile.ZipFile(target)as z:
        indexcheck(z,'risk')
        with tempfile.TemporaryDirectory(dir=BASE,prefix='riskcheck_')as tmp:
            z.extractall(tmp)
            folder=BASE/tmp/HERE.name
            env=dict(os.environ);env.pop('PYTHONPATH',None)
            for name in ['threshold_verify.py','threshold_view.py']:
                subprocess.run([sys.executable,'-X','utf8','-B','-W','error',name],cwd=folder,check=True,env=env)
            assert (folder/'threshold_view.html').read_bytes()==(HERE/'threshold_view.html').read_bytes()
    print('RISK FRESH VERIFICATION PASS',target.stat().st_size,h)
if __name__=='__main__':
    dst=BASE/'resoss_adaptive_update.zip'
    if '--verify'not in sys.argv:
        ix={}
        with zipfile.ZipFile(dst,'x',compression=zipfile.ZIP_DEFLATED)as z:
            for f in sorted(paths()):
                name=f.relative_to(BASE).as_posix()
                assert name not in ix
                b=f.read_bytes()
                z.writestr(name,b)
                ix[name]=[len(b),hashlib.sha256(b).hexdigest()]
            z.writestr('INDEX_risk.json',json.dumps(ix,ensure_ascii=False,indent=1))
        with dst.with_suffix('.zip.sha256').open('x',encoding='ascii') as out:
            out.write(hashlib.sha256(dst.read_bytes()).hexdigest()+'  '+dst.name+'\n')
    check(dst)
