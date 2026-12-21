"""Post-hoc scalar stability check and harmonic cancellation over the averaging window."""
from report import *
def main():
    keys,p,y=read()
    rows=[]
    for i,(r,m,k) in enumerate(keys):
        with np.load(OUT/f's_{r}_{m}_{k}.npz')as z:
            t,U,lam=z['t'],z['U'],z['lam']
        if i==0:
            with np.load(OUT/'digits.npz') as d:x,y0=d['x'],d['y']
        from predict import proj
        G,H=proj(t,x,y0,U[:,:1],lam[:1])
        b,e=st.G[m];a=1+b-e*lam[0]
        v=H.var()/st.B
        M=np.array([[a*a+e*e*v,-2*a*b,b*b],[a,-b,0.],[1.,0.,0.]])
        rho=max(abs(np.linalg.eigvals(M)))
        threshold=(1-b)*((1+b)**2-a*a)/(1+b)
        assert (rho<1)==(e*e*v<threshold)
        phi=p['phi'][i];n=np.arange(1,33)
        harmonic=abs(np.sum(b**n*np.exp(2j*n*phi)))/np.sum(b**n)
        v0=U[:,0]@zv(r,m,k)
        x0=G.mean()/lam[0]
        d=b-a*a/4
        def w(pos):return (x0-1j*(a*x0/2-b*pos)/np.sqrt(d))**2
        radius=abs(w(x0-v0)-w(x0))*lam[0]/4
        bound=radius*np.mean(b**n)*harmonic
        gap=abs(p['add'][i].mean()-p['phase'][i].mean())
        assert gap<=bound+1e-10
        train=y['train'][i].mean(-1)
        true=train[:,0]-train[:,1]
        rows.append(dict(r=r,m=m,k=k,rho=rho,ratio=e*e*v/threshold,attenuation=harmonic,
                  limit=bound,observed=gap,margin=abs(p['phase'][i].mean())-bound,
                  avg_same=int((p['add'][i].mean()>0)==(p['phase'][i].mean()>0)),
                  last_same=int((p['add'][i,-1]>0)==(p['phase'][i,-1]>0)),
                  stable=int(rho<1),actual=true[-1],pred=p['single'][i,-1],
                  flips=int(np.any(true>0) and np.any(true<0)),
                  **{f'{name}_error':abs(p[name][i,-1]-true[-1])for name in METHODS[2:]}))
    save('local_checks',rows)
    safe=np.array([v['margin']>0 for v in rows])
    assert all(v['avg_same'] for v in rows if v['margin']>0)
    pos=p['phase'].mean(1)>0
    print('certified within additive model',safe.sum())
    for metric in ('train','test'):
        d=y[metric].mean((1,3))
        print(metric,'matches empirical sign inside certified set',np.sum(((d[:,0]>d[:,1])==pos)&safe))
    for name,group in [('all',rows),('stable',[z for z in rows if z['stable']]),
                      ('unstable',[z for z in rows if not z['stable']])]+[(m,[z for z in rows if z['m']==m])for m in range(3)]:
        if not group:continue
        print(name,len(group),'stable, window agrees, endpoint agrees, flips',
            *[sum(z[a]for z in group)for a in ('stable','avg_same','last_same','flips')],
            'median attenuation, median single & multi, mean single & multi',
            *[round(np.median([z[a]for z in group]),7)for a in ('attenuation','single_error','multi_error')],
            *[round(np.mean([z[a]for z in group]),7)for a in ('single_error','multi_error')])
def zv(r,m,k):
    with np.load(OUT/f's_{r}_{m}_{k}.npz')as z:return z['v']
if __name__=='__main__':main()
