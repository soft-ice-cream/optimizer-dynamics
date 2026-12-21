"""Evaluate the fixed neural transfer baselines on the newly cut time windows."""
from rotorx_score import *
from rotorx_rate_pre import sample,GRIDS
from rotorx_rate_score import split_predictions
def score_file(tag,m):return SAVE/f'network_{tag}_{m}.npz'
def network(tag,m,tr):
    start=time.perf_counter()
    if tag in ('d05','rotor','tail','far'):
        old='short'if tag=='d05'else tag
        d=load(SAVE/f'tangent_{old}_{m}.npz')
        want=('risk_local_half','risk_source_half','order','grid','records','ids','condition','frequency')
        out={k:d[k]for k in want}
        out['split']='network'
    else:
        d=sample(tag,m)
        rows=[]
        for j in parts(len(d['hist']),128):
            chunk=visible(d['hist'][j],d['ref'][j],m,arms=('half',))
            rows.append({k:chunk[k]for k in ('ref','info','pref','spec','half')})
        z=mixed(rows)
        source=np.stack([infer(z,load(weights_file('half',s)))for s in SOURCE])
        local=np.full((3,len(d['ids']),4),np.nan+1j*np.nan)
        for sel,f in split_predictions(d,tr):
            v=cut(z,sel)
            for j,seed in enumerate(local_seeds(f)):
                w=load(weights_file('half',seed,local_name(f)))
                assert int(w['seed'])==seed and int(w['fold'])==f
                local[j,sel]=infer(v,w)
        assert np.isfinite(local).all()
        out=blank(d,'network')
        y=sample(tag,m,True)['target']
        for k,a in [('local',local),('source',source)]:store(out,d,k+'_half',abs(a-y)**2)
    assert np.array_equal(out['grid'],GRIDS[tag])
    if tag=='d20':
        earlier=load(SAVE/f'tangent_far_{m}.npz')
        for k in ('risk_local_half','risk_source_half'):
            err=np.max(abs(out[k][:,:,3]-earlier[k][:,:,1]))
            if err>2.e-6:raise AssertionError((m,k,err))
    archive(score_file(tag,m),out,True)
    print('network',tag,m,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    tr=data('rotor2',False)
    for tag in sys.argv[1:]or GRIDS:
        for m in (2,3,4):
            if not score_file(tag,m).exists():network(tag,m,tr)
