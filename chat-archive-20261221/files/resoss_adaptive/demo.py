"""Offline examples for the two core studies. No training, user files or GPU needed."""
import argparse
from pathlib import Path

def transition(args):
    from wave_serve import (np,BATCH,FINAL_DESIGN,DESIGN,EXTRA_TEST,conditions,draws,physical,stack,
        prepare_table,log_density,physics_prior,physics_log,guarded,query,slow_features)
    models={**DESIGN,**EXTRA_TEST,**FINAL_DESIGN}
    if args.design not in models or models[args.design].nu<=0.:
        raise ValueError('Choose a positive-clock design such as Q, W or A2.')
    d=models[args.design]
    if args.input is None:
        z,t=conditions(BATCH,args.seed)
    else:
        h=np.loadtxt(args.input,delimiter=',',ndmin=2)
        if h.shape!=(BATCH,10) or not np.isfinite(h).all():
            raise ValueError('Expect a headerless 512 by 10 real CSV file. See README.')
        z=h[:,[0,2]]+1j*h[:,[1,3]]
        t=h[:,4:6]
    plan=prepare_table(z,t,d,args.policy)
    assert plan.assignment.sum()==plan.solves
    # The decision is complete before any endpoint is generated or scored.
    y=stack(physical(z,t,*draws(BATCH,d,args.seed+1),d,False)['end'])if args.input is None else h[:,6:10]
    result=log_density(plan,y,args.kind)
    levels,counts=np.unique(plan.assignment,return_counts=True)
    print('design',args.design,'policy',args.policy,'reconstruction',args.kind)
    print('total solves',plan.solves,'per condition',plan.solves/BATCH,'counts',dict(zip(levels.tolist(),counts.tolist())))
    print('first three protected log densities',result[:3].round(8))
    if args.check:
        n=args.check
        w=physics_prior(slow_features(z[:n],t[:n],d)[2])
        v=query(z[:n],t[:n],d,y[:n],321,mode='exact')
        ref=guarded(physics_log(v,w)[:,None],y[:n])[:,0]
        a=abs(result[:n]-ref)
        print('checked rows',n,'absolute error against finite 321-angle reference, mean and max',
              f'{a.mean():.9g}',f'{a.max():.9g}')
        if args.policy=='exact' and a.max()>1.e-7:raise ArithmeticError('Exact evaluation mismatch')
    if args.output:
        with args.output.open('x',encoding='utf8')as f:
            np.savetxt(f,np.column_stack([plan.assignment,result]),delimiter=',',fmt=['%d','%.17g'],
                       header='solves,protected_log_density',comments='')

def selected(args):
    from knots_serve import (np,B_DESIGN,BATCH,load_b_models,build,apply_table,parameters,
        conditions,draws,physical,stack,physics_log,physics_prior,slow_features,guarded,query)
    from orbit_form import alternative
    from scipy.special import expit
    d=B_DESIGN[args.design];s=args.seed
    if args.input:
        h=np.loadtxt(args.input,delimiter=',',ndmin=2)
        if h.shape!=(BATCH,12)or not np.isfinite(h).all():raise ValueError('Expected 512 real rows and 12 columns')
        z=h[:,[0,2]]+1j*h[:,[1,3]]
        options=[h[:,4:6],h[:,6:8]]
    else:
        z,t=conditions(BATCH,s)
        t2=alternative(t,s)[0]
        flip=np.random.default_rng(s+2).integers(0,2,(BATCH,1))
        options=[np.where(flip,t2,t),np.where(flip,t,t2)]
    models=load_b_models();par=parameters()
    plans=[build(z,q,d,models,args.policy,args.kind,args.init)for q in options]
    y=h[:,8:] if args.input else stack(physical(z,t,*draws(BATCH,d,s+1),d,False)['end'])
    ll=[apply_table(plan,y,par)for plan in plans]
    pr=expit(ll[0]-ll[1])
    print(args.design,args.policy,args.kind,'two candidates, equal prior')
    print('solves',sum(plan.solves for plan in plans),'first three posterior probabilities for candidate 1',pr[:3].round(6))
    if args.check:
        n=args.check
        def reference(q):
            w=physics_prior(slow_features(z[:n],q[:n],d)[2])
            u=query(z[:n],q[:n],d,y[:n],321,mode='exact')
            return guarded(physics_log(u,w)[:,None],y[:n])[:,0]
        q,r=[reference(a)for a in options]
        print('checked rows',n,'mean posterior error',f'{abs(pr[:n]-expit(q-r)).mean():.9g}')
    if args.output:
        with args.output.open('x',encoding='utf8')as f:
            np.savetxt(f,np.column_stack([plans[0].levels,plans[1].levels,*ll,pr]),delimiter=',',
                       fmt=['%d','%d','%.17g','%.17g','%.17g'],header='solves1,solves2,log1,log2,posterior1',comments='')

def posterior(args):
    from markov_sampler import standalone,weights,sample,np
    if args.input is None:
        _,x=sample(args.seed,1,args.steps);x=x[0]
    else:
        x=np.loadtxt(args.input,delimiter=',',ndmin=2)
        if x.shape[1]!=2 or len(x)<2 or not np.isfinite(x).all():
            raise ValueError('Expected a headerless real CSV, one observed 2-vector per row')
    model=weights(10000,0)[args.model]
    y,d=standalone(x,model,n=args.draws,seed=args.seed+1)
    if y.shape!=(args.draws,2)or not np.isfinite(y).all():raise ArithmeticError('Sampler failed')
    print('PeriodicSDE transitions',len(x)-1,'model',args.model,'draws',len(y))
    print('mean absolute parameters',abs(y).mean(0).round(5))
    print('acceptance',round(d['accept'],5),'fraction never moved',round(d['initial'],5))
    if args.output:
        with args.output.open('x',encoding='utf8')as f:
            np.savetxt(f,y,delimiter=',',header='theta1,theta2',comments='')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='command',required=True)
    t=s.add_parser('transition',help='Build and score a two-mode nonlinear transition batch')
    t.set_defaults(function=transition)
    t.add_argument('--design',default='A2')
    t.add_argument('--policy',choices=['slow','raw','rough','peak','first','spectrum','n11','n21','n41','n81','n161','exact'],default='slow')
    t.add_argument('--kind',choices=['local','harmonic','kernel','gaussian','wrong','foreign','flat','all'],default='kernel')
    t.add_argument('--check',type=int,default=16,help='First 0 to 512 rows to compare to full reference')
    m=s.add_parser('posterior',help='Sample a continuous two-dimensional PeriodicSDE posterior')
    m.set_defaults(function=posterior)
    m.add_argument('--model',choices=['N','O','P','I'],default='N')
    m.add_argument('--steps',type=int,default=10,choices=[1,10,100])
    m.add_argument('--draws',type=int,default=1024)
    b=s.add_parser('selected',help='Joint node selection and two-candidate posterior')
    b.set_defaults(function=selected)
    b.add_argument('--design',choices=['B1','B2','B3','B4','B5'],default='B5')
    b.add_argument('--policy',choices=['field','real','first','raw','tree','slow','n11','n21','rough','probe','peak'],default='field')
    b.add_argument('--kind',choices=['risk','uniform','kernel','local','extra','maxvar','qdeim','gauss','other','gauss_place','tilt','hybrid'],default='hybrid')
    b.add_argument('--init',type=int,choices=range(5),default=0)
    b.add_argument('--check',type=int,default=16)
    for a in [m,t,b]:
        a.add_argument('--seed',type=int,default=4250101000)
        a.add_argument('--input',type=Path,help='Optional headerless CSV, uses generated observations by default')
        a.add_argument('--output',type=Path,help='Save new CSV, fails if already present')
    a=p.parse_args()
    if a.seed<0 or not 0<=getattr(a,'check',0)<=512 or getattr(a,'draws',1)<1:
        p.error('Invalid seed, check count or sample count.')
    if a.command=='selected':
        from knots_serve import supports_selection,n_init
        compatible=supports_selection(a.policy,a.kind)
        if not compatible or a.init>=n_init(a.policy):
            p.error('Unsupported combination. See README or knots_serve.supports_selection.')
    a.function(a)
if __name__=='__main__':main()
