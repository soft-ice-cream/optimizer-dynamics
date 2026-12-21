"""Secondary validation check because 0.003 won at the edge in both arms.
Repeat 0.003 within this run to keep the prefixes shared. Test only if an arm moves.
"""
from pilot import *
def run():
    train,val,load_test=make_train()
    eng=Engine(train)
    start=time.perf_counter()
    for tune in (True,False):
        metrics_data=val if tune else load_test()
        y=metrics_data[1].cpu().numpy()
        rows=[]
        for r in (range(2) if tune else range(2,8)):
            eng.reset(r)
            eng.train(plan(9823000+r,6,'rr'),.01)
            ref=eng.snapshot()
            rec=dict(prefix=eng.scores(metrics_data).astype(np.float32),y=y)
            for mode in MODES:
                for eta in ((.0003,.001,.003) if tune else (choice[mode],)):
                    preds=[]
                    for j in range(2 if tune else 4):
                        eng.restore(ref)
                        eng.train(plan(3934100+100*r+j,10,mode),eta)
                        p=eng.scores(metrics_data)
                        assert np.isfinite(p).all()
                        l,acc=metrics(p,y)
                        rows.append(dict(r=r,mode=mode,j=j,eta=eta,loss=l,acc=acc))
                        preds.append(p.astype(np.float32))
                    rec[mode+'_'+str(eta)]=np.stack(preds)
            np.savez(OUT/f'boundary_{r}.npz',**rec)
            save('boundary_val' if tune else 'boundary_test',rows)
            print(r,round(time.perf_counter()-start,1),flush=True)
        if tune:
            choice={}
            for mode in MODES:
                v={l:np.mean([a['loss'] for a in rows if a['mode']==mode and a['eta']==l])
                   for l in (.0003,.001,.003)}
                choice[mode]=min(v,key=v.get)
                print('validation',mode,v,flush=True)
            (OUT/'boundary_choice.json').write_text(json.dumps(choice))
            if set(choice.values())=={.003}:break
if __name__=='__main__':run()
