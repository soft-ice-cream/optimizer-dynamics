"""Independent predeclared replication data. Separate files for learning and for fresh evaluation."""
from orbit import *
from step_control import step
from audit_control.piecewise import shift
from hashlib import sha256
REP=WORK/'replica'
REP.mkdir(parents=True,exist_ok=True)
REPS=12
def draw(n,seed,stress=False,with_controls=False):
    start=time.perf_counter()
    par=setup(n,seed,stress)
    states=simulate(par,seed+1)
    meas=np.random.default_rng(seed+2)
    obs=states+par['sigma'][:,None]*(meas.normal(size=states.shape)+1j*meas.normal(size=states.shape))
    data=dict(z=obs.astype('complex64'))
    times=dict(simulation=time.perf_counter()-start)
    if with_controls:
        y=labels(obs[:,H-1+GRID])
        state=states[:,H-1]
        mark=time.perf_counter()
        g,noise=normals(par,seed+1,seed+2,H-1,20)
        times['replay']=time.perf_counter()-mark
        assert abs(obs[:,H-1+GRID]-states[:,H-1+GRID]-noise).max()<1.e-12
        mark=time.perf_counter()
        frozen,realization=surrogate(par,state,deepcopy(g),noise)['avg']
        data['cv']=y+frozen-realization
        times['cv_with_comparators']=time.perf_counter()-mark
        controls_,times_=controls(par,state,g,noise,with_flow=False)
        times.update(times_)
        for key,(mu,sample) in controls_.items():data[key]=y+mu-sample
        for name,kwargs in [('step',dict(stepfn=step)),('three',dict(sksteps=3)),
                            ('four',dict(sksteps=4)),('fullstep',dict(sksteps=8))]:
            t=time.perf_counter()
            data[name]=y+shift(par,state,deepcopy(g),noise,**kwargs)
            times[name]=time.perf_counter()-t
        for k,v in data.items():
            assert np.isfinite(v).all()
            data[k]=v.astype('complex64')
    return data,times
def train_block(i):
    seed=9203101+100*i
    first,t=draw(1024,seed,with_controls=True)
    durations={1024:t['simulation']}
    all_obs=[first['z']]
    for j,size in enumerate([1024,2048,4096]):
        ds,elapsed=draw(size,seed+10*(j+1))
        durations[2*size]=durations[size]+elapsed['simulation']
        all_obs.append(ds['z'])
    first['z']=np.concatenate(all_obs)
    assert first['z'].shape==(8192,20,2)
    np.savez_compressed(REP/f'train{i}.npz',**first)
    return dict(block=i,seed=seed,seconds=t,cumulative=durations)
def stage(name):
    if name=='learn':
        rows=[]
        for i in range(REPS):
            r=train_block(i);rows.append(r)
            print(i,round(sum(r['seconds'].values()),3),round(r['cumulative'][8192],3),flush=True)
        (ROOT/'replica_cost.json').write_text(json.dumps(rows,indent=2))
        ds,_=draw(4096,9204901)
        np.savez_compressed(REP/'dev.npz',**ds)
        return
    assert (ROOT.parent/'results'/'lock_replica.json').exists(),'Freeze all replication weights first'
    for tag,n,seed in [('test',32768,9205101),('stress',16384,9205201)]:
        ds,_=draw(n,seed,stress=tag=='stress')
        np.savez_compressed(REP/f'{tag}.npz',**ds)
        print(tag,n,seed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['learn','holdout'])
    stage(p.parse_args().stage)
