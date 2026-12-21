"""Experiment families and pre-scoring integrity checks. No target access or model fitting."""
from pathlib import Path
import argparse,json,hashlib,datetime
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SEEDS=[273,419,991,1357,2371]
CORE='proj raw aligned linoss tcn attention jointgru selection blend self relative projwrong projphase projnodrift factor_proj noqstats_proj factoronly_proj fixedq_proj fixedy_proj noref_self'.split()
EXTENDED='projlinear projfree projonly projpure projflat projdirect projgru projlinoss fixedx_proj staticq_proj'.split()
FRAMES='shared_proj shared_aligned shared_raw separate_proj separate_aligned separate_raw'.split()
SMALL='small_raw small_aligned small_linoss small_tcn small_attention'.split()
AUDIO=CORE+EXTENDED+FRAMES
EXTRA='grublend linblend projtcn projattention'.split()+SMALL
TRANSFER='proj raw aligned linoss jointgru selection blend self relative projwrong projphase projfree projnodrift projgru projlinoss fixedq_proj fixedy_proj factor_proj noref_self shared_proj separate_aligned'.split()
LIGHT='proj aligned raw jointgru blend selection projfree projlinear projflat fixedq_proj fixedy_proj factor_proj shared_proj shared_aligned shared_raw separate_proj separate_aligned separate_raw'.split()
PHYS='proj raw aligned linoss jointgru joint grublend selection blend self projwrong projgru projlinoss projfree projnodrift factor_proj factoronly_proj noqstats_proj fixedq_proj fixedy_proj noref_self'.split()
BORROW='proj raw aligned jointgru blend selection factor_proj noref_self'.split()
HOLM='v3 wide_cv raw aligned separate_aligned jointgru selection blend factor_proj'.split()
DATA_MAIN=['sol2','electronic2','synthetic2','revisited2','vibrato2']
DATA_TRANSFER=[f'{s}{k}' for s in ('sol','electronic','synthetic','revisited') for k in (3,4)]+['valid3','hann2','blind2']
DATA_MECH=['rotor2','rotor3','rotor4']
TAGS=DATA_MAIN+DATA_TRANSFER+DATA_MECH+['test','stress']
def all_jobs(block):
    if block=='physics':return [('test','main'),('stress','main')]
    if block=='audio':return ([(x,'main') for x in DATA_MAIN+DATA_TRANSFER]
              +[(x,t) for x in DATA_MAIN[:4] for t in ('bin','gaps')])
    if block=='rotor':return [(x,'main') for x in DATA_MECH]
    if block=='extra':return [(x,'extra') for x in DATA_MAIN]
    raise ValueError(block)
def cohort(tag):
    if tag in DATA_MECH:return 'rotor'
    if tag in ('test','stress'):return 'physics'
    if tag in DATA_MAIN+DATA_TRANSFER:return 'audio'
    return 'development'
def models(tag,case):
    if case=='extra':return EXTRA
    if tag in ('test','stress','physdev'):return ['phys_'+s for s in PHYS]+BORROW
    if case in ('bin','gaps'):return LIGHT
    if tag in DATA_MAIN or tag=='dev2':return AUDIO
    return TRANSFER
def filehash(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def spec(block):
    jobs=all_jobs(block)
    plan={f'{tag}_{case}':models(tag,case) for tag,case in jobs}
    names=sorted(set(name for group in plan.values() for name in group))
    files=['features.py','baselines.py','inference.py','coordinates.py','interventions.py','nets.py',
        'train.py','projection.py','wrapped.py','study.py','evaluate.py','protocol.md','extension.md','confirmation.md']
    if block=='physics':
        files+=['physics/generate.py','physics/plan.md','weights/phys_ridge.npz','physics/fit.py']
    else:
        files+=['weights/ridge.npz','weights/ridge.json','audio_data.py','data/fit2.npz','data/dev2.npz']
        if block=='audio':
            files+=['front_end.md','front_end.py','vibrato.py','vibrato.md','extra_ns.py']
            files+=['data/'+tag+'.npz' for tag in DATA_MAIN+DATA_TRANSFER if tag!='vibrato2']
            files+=['data/vibrato_manifest.json']
        if block=='rotor':files+=['rotor.md','rotor.py']
    for name in names:
        for s in SEEDS:
            files.extend(f'weights/{name}_{s}.{ext}' for ext in ('npz','json'))
    return plan,files
def freeze(block,check=False):
    plan,paths=spec(block)
    file=OUT/f'lock_{block}.json'
    hashes={p:filehash(ROOT/p) for p in paths}
    d=dict(block=block,jobs=plan,seeds=SEEDS,sha256=hashes)
    if file.exists() or check:
        x=json.loads(file.read_text())
        x.pop('timestamp')
        if d!=x:
            key=[p for p in hashes if x['sha256'].get(p)!=hashes[p]]
            raise ValueError('Lock mismatch: '+str(key))
        return
    d['timestamp']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    file.write_text(json.dumps(d,indent=2))
    print('frozen',block,len(paths),'files',filehash(file))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('blocks',nargs='+',choices=['audio','physics','rotor','extra'])
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    for block in a.blocks:freeze(block,a.check)
