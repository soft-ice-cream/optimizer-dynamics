"""Build exclusive, local archives with relative paths and per-entry hashes."""
from pathlib import Path
from hashlib import sha256
import zipfile,sys,json,tempfile,subprocess,os
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE/'results'
HEAVY="""gateform_data gateform_models gateform_scores gatetrans_data gatetrans_models gateadapt_models
markov_draws markov_revised markov_scores phaseform_models phaseform_scores phasefast_models phasefast_scores
orbitform_models orbitform_scores orbit_extra_scores gainform_models gainform_scores graph_scores graph_weights
graphchallenge_averaging_locked graphchallenge_locked graphchallenge_raw_locked graphchallenge_rawlearn_locked
graphchallenge_rawresponse_locked graphchallenge_response_locked scalar_models""".split()
LIGHT="""markov_models curve_data curve_refined curve_models curve_price_models curve_teacher_training
curve_teacher_models curve_teacher_hold wave_dev wave_hold knots_hold mixed_hold retrain_batches retrain_models counterexample_models""".split()
def members(portion):
    if portion=='evidence':
        for name in HEAVY:
            files=list((ROOT/name).glob('*.npz'))
            if not files:raise FileNotFoundError(name)
            yield from files
        return
    if portion!='main':raise ValueError(portion)
    for n in ['AGENTS.md','研究主线与长期记录.md','随机动力学与神经网络_讨论总结.md','ResOSS_A会选题与研究边界.md',
               'resoss_rederive/reference/weights/control/affine_00256_00_plain.npz',
              'state_tracking.zip','stochastic_dynamics_demo.zip','resoss_v3/results/paired_2_fresh.npz']:
        yield BASE/n
    for d in BASE.glob('resoss_*'):
        if d==HERE or not d.is_dir():continue
        for f in d.rglob('*'):
            if f.is_file()and f.suffix.lower()in ('.json','.md','.py','.csv','.png','.svg')and not any(s.startswith('.')for s in f.relative_to(d).parts):
                yield f
    for f in HERE.iterdir():
        if f.is_file() and f.suffix in ('.py','.md','.html','.txt'):yield f
    for f in (HERE/'figures').glob('*'):
        if f.is_file()and f.suffix in ('.png','.svg','.html','.pdf'):yield f
    for f in ROOT.iterdir():
        if f.is_file() and (f.suffix in ('.csv','.json') or (f.suffix=='.npz'and
            f.stem.startswith(('ends_geo','wavebase','knots_','kuramoto_', 'graphnet_dev_','cone_compact','period_exact_records','reference_outcomes','reference_followup_outcomes')))):
            yield f
    yield ROOT/'rotorx_weights'/'source_half_2300300000.npz'
    for d in LIGHT:
        files=list((ROOT/d).glob('*.npz'))
        if not files:raise FileNotFoundError(d)
        yield from files

def pack(portion,out):
    entries=sorted(set(f.resolve()for f in members(portion)))
    assert len(entries)>100
    inventory={};size=0
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2)as z:
        for f in entries:
            name=f.relative_to(BASE).as_posix()
            if not f.is_file()or name in inventory:raise ValueError(name)
            data=f.read_bytes()
            inventory[name]=[len(data),sha256(data).hexdigest()]
            z.writestr(name,data)
            size+=len(data)
        z.writestr('INDEX_'+portion+'.json',json.dumps(inventory,ensure_ascii=False,indent=1))
    print('PACK',out.name,len(entries),size,out.stat().st_size,flush=True)
    with out.open('rb')as g:
        h=sha256()
        for block in iter(lambda:g.read(2**20),b''):h.update(block)
    with (out.parent/(out.name+'.sha256')).open('x',encoding='ascii')as g:
        g.write(h.hexdigest()+'  '+out.name+'\n')

def indexcheck(z,portion):
    ix='INDEX_'+portion+'.json'
    a=json.loads(z.read(ix))
    if len(z.namelist())!=len(a)+1 or set(z.namelist())!=set(a)|{ix}:raise ValueError('Entries')
    for n in a:
        if Path(n).is_absolute()or '..' in Path(n).parts or ':'in n or '\\'in n:raise ValueError(n)
        data=z.read(n)
        if a[n]!=[len(data),sha256(data).hexdigest()]:raise ArithmeticError(n)
    print('HASH PASS',len(a),flush=True)
def verify(portion,out,replay):
    s=out.with_suffix('.zip.sha256').read_text().split()
    with out.open('rb')as g:
        h=sha256()
        for b in iter(lambda:g.read(2**20),b''):h.update(b)
    if s!=[h.hexdigest(),out.name]:raise ArithmeticError('Archive hash')
    with zipfile.ZipFile(out)as z:
        indexcheck(z,portion)
        if not replay:return
        # A newly allocated disposable extraction root. Nothing in the project is overwritten.
        with tempfile.TemporaryDirectory(dir=BASE,prefix='check_')as tmp:
            target=Path(tmp).resolve()
            if target.parent!=BASE or not target.name.startswith('check_'):raise ValueError('location')
            z.extractall(target)
            d=target/HERE.name
            env=dict(os.environ);env.pop('PYTHONPATH',None)
            for args in [['audit.py'],['demo.py','selected'],['demo.py','transition'],['demo.py','posterior'],
                         ['wave_serve.py','quick'],['rotorx_light_audit.py'],['ends_geo_verify.py','demo']]:
                print('CHECK',' '.join(args),flush=True)
                cmd=[sys.executable,'-X','utf8','-B','-W','error',*args]
                subprocess.run(cmd,cwd=d,check=True,env=env)
            print('FRESH EXTRACTION PASS',flush=True)
if __name__=='__main__':
    portion=sys.argv[1]
    if portion not in ('main','evidence'):raise ValueError(portion)
    tag='_evidence' if portion=='evidence'else ''
    if '--trial'in sys.argv:tag+='_trial'
    out=BASE/('resoss_adaptive'+tag+'.zip')
    if '--verify'not in sys.argv:pack(portion,out)
    verify(portion,out,'--replay'in sys.argv)
