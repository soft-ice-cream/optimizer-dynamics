from orientation_dev import *
def run():
    rows=[]
    for eps,lam in [(.06,.5),(.06,1.),(.015,1.)]:
        n=3840;seed=105100000
        Z=hs.measured(32768,104200000,eps,False,True,lam)
        rng=np.random.default_rng(104250000)
        X=Z*np.exp(.5*rng.choice([-1.,1.],size=(len(Z),1,1))*.35*CLOCK[None,:,None]/11*np.array([1.,-1.]))
        print(eps,lam,flush=True)
        for kind in ('full','slim'):
            test=[representation(t,kind=kind) for t in (Z,X)]
            norm=normalizer(seed,eps,kind)
            for law,k,gain in [('raw',1,0.),('paired',3,0.),('orbit5',5,0.),('orbit4',4,0.),
                              ('raw',1,.35),('orbit5',5,.35),('orbit4',4,.35)]:
                if kind=='slim' and law not in ('orbit5','raw'):continue
                out={}
                for j in range(3):
                    rngseed=seed+10000*(j+1)
                    z=encode(paths(n//k,rngseed,eps,lam,law,gain=gain),kind=kind)
                    for name,model in [('ridge',ridge(z,norm,law,reg=.1)),('r1',ridge(z,norm,law,reg=1.)),
                        ('fit',fit(z,norm,law,.5,rngseed+100,steps=150,rows=480)),
                        ('short',fit(z,norm,law,.3,rngseed+100,steps=60,rows=480)),
                        ('fit2',fit(z,norm,law,.15*lam**2*(eps/.06),rngseed+100,steps=300,rows=480))]:
                        pair=[efficiency(forward(a,model,norm)) for a in test]
                        rows.append(dict(eps=eps,lam=lam,seed=j,kind=kind,law=law,gain=gain,model=name,base=pair[0],opposed=pair[1]))
                        out.setdefault(name,[]).append(pair)
                print(kind,law,gain,*(np.round(np.mean(v,0),3) for v in out.values()),flush=True)
                save('orbit_dev',rows)
if __name__=='__main__':run()
