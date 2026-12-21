"""Match every teacher variant on original and previously unused target times."""
from rotorx_teacher import *
from rotorx_time_data import records
from rotorx_teacher_data import FAR_LABEL
from rotorx_report import unit_means,confidence,exact,boot,holm
from rotorx_score import axis

def score(extra=False,balanced=False):
    if balanced:
        from rotorx_balance import BALANCE,BBASE
        methods=BBASE+BALANCE
    else:methods=VARIANTS+('realGLS',)if extra else VARIANTS
    base=data('rotor2',False)
    pack0={'old':HORIZONS,'tail':HORIZONS[:3],'far':(8,8)}
    for m in (2,3,4):
        orig=data('rotor'+str(m),False)
        tail=records('tail',m,False)
        assert np.array_equal(orig['source'],base['source'])and np.array_equal(tail['source'],base['source'])
        names=('ref','info','pref','spec','half')
        d0=load(file('rotor'+str(m)))
        d1=load(file('tail'+str(m)))
        far=[load(CACHE/f'far{m}_{j}.npz')for j in (0,1)]
        # Check all arrays refer to the same records and preserve all four channels.
        assert np.array_equal(np.array([d0[k].shape[0]for k in names]),np.full(len(names),4800))
        x={k:np.concatenate([d0[k],d1[k][:,:3],far[0][k],far[1][k]],axis=1)for k in names}
        del d0,d1,far
        out=np.full((len(SIZES),len(methods),3,len(base['note']),9),np.nan+1j*np.nan)
        for fold in range(24):
            _,_,sel=partitions(base,fold)
            inp=cut(x,sel)
            for i,n in enumerate(SIZES):
                for j,k in enumerate(methods):
                    for l,s in enumerate(local_seeds(fold)):
                        wt=load(gate_weight(fold,n,k,s))
                        assert int(wt['fold'])==fold and int(wt['seed'])==s
                        if not(n==40 and k=='hard'):assert str(wt['teacher'])==k and int(wt['n'])==n
                        out[i,j,l,sel]=infer(inp,wt)
        assert np.isfinite(out).all()
        final=load(FAR_LABEL)
        truth=dict(old=data('rotor'+str(m),True)['target'],tail=records('tail',m,True)['target'],
                   far=unit(np.column_stack([final[k][:,m-2]for k in ('y0','y1')]).astype(complex)))
        start=0
        for tag,grid in pack0.items():
            stop=start+len(grid);label=truth[tag]
            losses=abs(out[...,start:stop]-label)**2
            start=stop
            rec,ii=np.unique(base['note'],return_index=True)
            result=dict(m=m,sizes=np.array(SIZES),methods=np.array(methods),notes=rec,ids=base['ids'][ii],grid=np.array(grid))
            for i,n in enumerate(SIZES):
                for j,k in enumerate(methods):
                    p,e=axis(base['note'],losses[i,j])
                    assert np.array_equal(p,rec)
                    result[f'{n}_{k}']=e.astype(np.float32)
            if tag!='far':
                root='rotor'if tag=='old'else'tail'
                trial=load(SAVE/f'{root}{m}_local.npz')
                assert np.array_equal(result['notes'],trial['records'])
                assert np.max(abs(result['40_hard']-trial['risk_half']))<2.e-6
            if balanced:
                archive(SAVE/f'teach_balance_{tag}_{m}.npz',result,True)
            elif extra:
                result['methods']=np.array(['realGLS','hard','projection'])
                result={k:v for k,v in result.items()if not k[0].isdigit()or k.split('_',1)[1]in result['methods']}
                archive(SAVE/f'teach_real_{tag}_{m}.npz',result,True)
            else:archive(SAVE/f'teach_{tag}_{m}.npz',result,True)
            print(m,tag,'record risk saved',flush=True)
        assert start==9
if __name__=='__main__':score('real'in sys.argv,'balance'in sys.argv)
