"""Portable cross-check of calibration, recorded trajectories, reported estimates and limits."""
from calibrate import select_gamma
from veval import calibrate,vcfg,vscales,config,scales,OUT,np
import csv
def check_run(prefix,cfg,params,proc,main,n):
    def records(fn):
        with (OUT/(prefix+fn+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
    s,rows=proc(False)
    assert s==params
    saved=records('steps')
    assert len(rows)==len(saved)
    for r,w in zip(rows,saved):
        for key,x in r.items():
            if isinstance(x,(float,np.floating)):
                if not np.isclose(x,float(w[key]),atol=1e-10,rtol=1e-9):raise ValueError((key,x,w[key]))
            else:assert str(x)==w[key]
    assert params[main]['gamma']>0
    summary={(a['name'],int(a['domain']),a['stage']):a for a in records('summary')}
    for domain in (0,1):
        with np.load(OUT/f'{prefix}test{domain}.npz') as d:
            assert len(d['base'])==n
            base=d['base']
            deltas={}
            for name,c in cfg.items():
                a,b,t,s,bc,pts,bad,rbad=d[name].T
                assert np.all((a>=0)&(a<=.25+1e-10)&(t<=96)&(t>=0)&(s<=1)&(s>=0))
                assert np.all(b*b<=a*base+1e-9)
                for stage,g in (('cal',params[name]['gamma']),('raw',c.get('cap',1.))):
                    r=summary[name,domain,stage]
                    x=g*g*a-2*g*b
                    active=x[(a>0)&(g>0)]
                    if stage=='cal':deltas[name]=x
                    def match(k,y):
                        if not np.isclose(float(r[k]),y,atol=1.e-11,rtol=1.e-8,equal_nan=True):raise ValueError((name,k,r[k],y))
                    match('active',len(active));match('wrong_n',np.sum(x>0))
                    match('effective',np.mean(x<0));match('material',np.mean(x<=-.01))
                    match('mse',np.mean(base+x));match('gain_pct',-100*np.mean(x)/np.mean(base))
                    if len(active):
                        q=np.quantile(active,.99,method='inverted_cdf')
                        match('cvar99',q+100*np.maximum(0.,active-q).mean())
                        match('wrong',np.mean(active>0))
                        match('point_wrong',np.sum(bad if stage=='cal' else rbad)/pts.sum())
                    else:match('wrong',np.nan);match('cvar99',np.nan)
            assert np.array_equal(d[main][:,:2],d['fixed_output' if prefix else 'constant'][:,:2])
            if prefix:
                used=d[main][:,0]>0
                assert np.all(d['k_'+main][used]==1) and np.all(d[main][used,3]==1)
            for row in records('paired'):
                if int(row['domain'])!=domain:continue
                x,y=deltas[main],deltas[row['control']]
                np.testing.assert_allclose([float(row[k]) for k in ('effective_pp','material_pp','gain_pp','mse_diff')],
                    [100*((x<0).mean()-(y<0).mean()),100*((x<=-.01).mean()-(y<=-.01).mean()),
                     -100*(x-y).mean()/base.mean(),(x-y).mean()],atol=1e-11)
    print('PASS',main,len(cfg),'methods,',len(rows),'calibration checks,',2*n,'test records',flush=True)
if __name__=='__main__':
    check_run('',config(),scales(),select_gamma,'split273',12000)
    check_run('v',vcfg(),vscales(),calibrate,'v273',18000)
