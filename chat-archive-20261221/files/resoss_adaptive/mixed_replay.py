"""Deploy the two candidate tables without reading endpoint labels."""
from mixed_report import *
from knots_serve import build,apply_table
def run(tilt_only=False):
    models=load_b_models();par=parameters()
    rows=[]
    for j,k in enumerate(C_KEYS):
        r=0;a=load(c_path(k,r));d=validate(a,k,r)
        d0=load(refit_file(r))
        z=unstack(a['X'][:,0,12:16])
        tests=[('field','hybrid'),('real','hybrid'),('tree','hybrid'),('field','tilt'),('field','kernel')]
        if tilt_only:tests=[(p,'tilt')for p in ('real','tree','first','raw','n21')]
        for s,h in tests:
            init=j if n_init(s)>1 else 0
            tables=[build(z,a['X'][:,i,16:18],d,models,s,h,init)for i in (0,1)]
            v=np.column_stack([apply_table(q,a['Y'],par)for q in tables])
            choice=c_assign(a,models,d0,s,init)
            assert np.array_equal(LEVELS[choice],np.column_stack([t.levels for t in tables]))
            err=abs(v-candidate(a,s+'_'+h,choice)).max()
            assert err<1.e-7 and sum(q.solves for q in tables)==21504
            rows.append(dict(group=k,r=r,init=init,policy=s,kind=h,solves=sum(q.solves for q in tables),err=err))
        print(k,flush=True)
    save('tilt_replay' if tilt_only else 'mixed_replay',rows)
    print('checked',len(rows),max(q['err']for q in rows))
if __name__=='__main__':run('--tilt'in sys.argv)
