"""Development only. Compare loss functions, variational feature choices, and numerical trial."""
from learn_response import *
from side_learning_dev import physical,assess,SETTINGS,ss
def run():
    torch.set_num_threads(1)
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        s=948200000+i*300000
        t=time.perf_counter()
        y=mc.generate(s,eps,lam,'triple',6144,2,True).reshape(-1,12,16)
        x=make_data(y,eps)
        g=np.concatenate([grid(u,fetch(u,eps),eps,5,True)for u in np.split(y,12)])
        models={}
        for key,mode,width,loss in (('plain','plain',32,'variational'),('conv','conv',32,'variational'),
             ('linear','linear',32,'variational'),('step','step',32,'variational'),
             ('stepconv','stepconv',32,'variational'),('matched','step',32,'response'),
             ('slim','step',12,'variational'),('large','stepconv',64,'variational')):
            start=time.perf_counter()
            models[key]=fit_layer(x,eps,mode,s+50000,width,steps=600,loss=loss,teacher=g if loss=='response' else None)
            print(name,key,round(time.perf_counter()-start,1),flush=True)
        del x
        y=physical(s+100000,12288,eps,lam)
        pred={};info={};opt=[]
        for b in np.split(y,len(y)//512):
            x=fast_x(b,eps)
            q=grid(b,fetch(b,eps),eps,p=5,physical=True)
            opt.append(q[:,:,2])
            z={'full':score(q,lam),'llr':ss.projected(ss.components(b@sa.BASIS,eps),eps,lam)[0]}
            for key,w in [('initial',x['W'])]+[(k,forward(x,u))for k,u in models.items()]:
                r=eval_weights(w,x)
                z[key]=score(r,lam)
                a=r[:,:,1];m=r[:,:,2]
                v=quadratic(w,x)
                z[key+'_opt']=score(assemble(a*m/v,m*m/v,x['log']),lam)
                info.setdefault(key,[]).append(np.stack([v-2*m+q[:,:,2],m*m/v],-1))
            for key,a in z.items():pred.setdefault(key,[]).append(a)
        denom=np.concatenate(opt)
        pred={k:np.concatenate(z) for k,z in pred.items()}
        truth=pred['full']
        for k,a in pred.items():
            q=info.get(k.split('_')[0])
            r=np.concatenate(q) if q else None
            mse=((a-truth)**2).mean()/(truth**2).mean()
            frac=(r[:,:,1]/denom).mean() if q else ''
            err=(r[:,:,0]/denom).mean() if q else ''
            rows.append(dict(case=name,key=k,info=frac,excess=err,mse=mse,correlation=np.corrcoef(a,truth)[0,1],**assess(a,n//4)))
        save('response_layer_dev',rows)
        print(name,round(time.perf_counter()-t,2),[(r['key'],round(float(r['shift']),2),round(float(r['mse']),3))for r in rows[-len(pred):]],flush=True)
if __name__=='__main__':run()
