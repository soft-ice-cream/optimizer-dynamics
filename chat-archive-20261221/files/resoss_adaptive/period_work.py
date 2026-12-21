"""Cache physics features and exact first/second training labels for development and replication."""
from period_shift import *
from period_store import dump,load
import period_readout as pr
def make(n,K,m,seed,theta=.25,shift=True,block=True,alternatives=True,only=False,clock='mix',coarse=False,fast=False):
    import period_global_second as pg
    output=[]
    for j in range(0,n,256):
        d=draws(min(256,n-j),K,m,seed+j//256,clock=clock)
        y,s,aux=physical(d,m)
        base=pg.from_observations(d,m,y)
        a={'global1':base[:,0],'global2':base[:,1],'clock':mask(d)}
        if not only:
            u,t,D=averaged(d,m)
            a.update(y=y,values=s,avg=u,bar=t)
            if alternatives:
                a.update(p=physical(d,m,theta=theta)[0],n=physical(d,m,theta=-theta)[0])
        if shift:
            a['shift']=combine(base,*global_parts(d,m,y))
            sm=global_parts(d,m,y,z=smooth(d,y))
            a['smooth']=combine(base,*sm)
            if fast:
                import period_fast_rb
                alt=period_fast_rb.labels(d,m)
                assert np.max(abs(alt[:,0]-base[:,0]))<1.e-8
                a['fast']=combine(alt,*sm)
        if block:a['local']=combine(s[:,5],*block_parts(d,m))
        if coarse:
            import period_coarse
            a['cheap'],a['coarse'],_=period_coarse.generate(d,m)
            if fast:
                import period_coarse_shift
                other,a['coarse_shift']=period_coarse_shift.generate(d,m)
                assert np.max(abs(other-a['cheap']))<1.e-9
        output.append(a)
    data={k:np.concatenate([v[k]for v in output])for k in output[0]}
    for k in ('y','p','n','avg','cheap'):
        if k in data:data[k]=pr.features(data[k],m)
    return data
def temp(m,u):
    return ROOT/'period_dev_cache'/f'full_{m}_{u}.npz'
def dev(shift,block):
    import period_store as ps
    for m in (3,2,1):
        for u in range(3):
            seed=1421000000+m*100000+1000*u
            src=ps.devfile(m,u)
            data=load(temp(m,u)if temp(m,u).exists()else src)
            if 'global2'in data and (not shift or 'shift'in data)and(not block or 'local'in data)and '--refresh' not in sys.argv:continue
            obs=make(2048,12,m,seed,shift=shift,block=block,only=True,coarse=True)
            assert np.max(abs(data['global1']-obs['global1']))<1.e-9
            data.update(obs)
            dump(temp(m,u),data)
            print(m,u,{key:np.round(data[key].std(0),3) for key in ('global2','shift','local')if key in data},flush=True)
if __name__=='__main__':dev('--shift'in sys.argv,'--block'in sys.argv)
