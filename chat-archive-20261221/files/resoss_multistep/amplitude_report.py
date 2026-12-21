from report import *
def main():
    raw=[]
    for r in range(4):
        for m in range(3):
            for k in st.CHECK:
                f=f'{r}_{m}_{k}.npz'
                with np.load(OUT/('alpha_'+f))as a,np.load(OUT/('jet_'+f))as z:
                    ref=z['ref'].astype(float)[:,-1]
                    coeff=z['shift'].astype(float)[:,-1]+z['variance'].astype(float)[:,-1]
                    ev=a['end'].astype(float)
                    for j,amplitude in enumerate([.1,.5]):
                        val=(ev[:,j].mean(1)-ref[:,None])/amplitude**2
                        for action in [0,1,2]:
                            def take(q):return (q[action] if action<2 else q[0]-q[1]).mean()
                            raw.append(dict(r=r,m=m,k=k,action=action,amplitude=amplitude,
                                normalized=take(val),predicted=take(coeff),absolute=abs(take(val-coeff))))
    save('amplitudes',raw)
    for group in ('both','delta'):
        for a in [.10,.5]:
            sub=[q for q in raw if q['amplitude']==a and (q['action']==2)==(group=='delta')]
            print(group,a,len(sub),*[round(np.mean([s[t]for s in sub]),8) for t in ('normalized','predicted','absolute')])
if __name__=='__main__':main()
