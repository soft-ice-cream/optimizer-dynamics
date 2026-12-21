from report import *
def main():
    rows=[]
    for r in range(4):
        for m in range(3):
            for k in st.CHECK:
                f=f'{r}_{m}_{k}.npz'
                with np.load(OUT/('jet_'+f)) as a,np.load(OUT/('y_'+f))as b,np.load(OUT/('p_'+f))as g:
                    loss=b['train'].transpose(1,0,2).astype(float)
                    ref=a['ref'].astype(float)
                    assert abs(ref[0]-ref[1]-g['det']).max()<1.e-5
                    v=a['variance'].astype(float);w=a['shift'].astype(float)
                    y=loss-ref[:,:,None]
                    for q in (1,3,8,16,32):
                        for j,label in enumerate(('keep','off','difference')):
                            def take(arr):
                                if j<2:return arr[j,q-1]
                                return arr[0,q-1]-arr[1,q-1]
                            h,z,truth=map(take,(v,w,y))
                            d=h+z
                            a1,b1=np.split(d,2)
                            rows.append(dict(r=r,m=m,k=k,h=q,action=label,variance=h.mean(),
                              shift=z.mean(),total=d.mean(),truth=truth.mean(),
                              sign_flip=int(h.mean()*d.mean()<0),
                              stable_flip=int(h.mean()*a1.mean()<0 and h.mean()*b1.mean()<0),
                              truth_se=truth.std(ddof=1)/np.sqrt(len(truth)),
                              total_se=d.std(ddof=1)/np.sqrt(len(truth))))
    tab=[]
    for m in [-1,0,1,2]:
        for q in [1,3,8,16,32]:
            for lab in ['actions','difference']:
                ix=[a for a in rows if (m==-1 or a['m']==m)and a['h']==q and (a['action']=='difference')==(lab=='difference')]
                def ar(k):return np.array([a[k]for a in ix])
                d=ar('total');y=ar('truth');v=ar('variance');z=ar('shift')
                row=dict(m=m,h=q,target=lab,n=len(ix),variance=v.mean(),shift=z.mean(),
                         total=d.mean(),actual=y.mean(),mean_abs_shift=np.mean(abs(z)),mean_abs_var=np.mean(abs(v)),
                         flips=ar('sign_flip').sum(),repeat_flips=ar('stable_flip').sum(),neg=(d<0).sum(),
                         error0=np.mean(abs(y)),error_var=np.mean(abs(y-v)),error_both=np.mean(abs(y-d)))
                tab.append(row)
                if m==-1 or q==32:
                    print(m,q,lab,*['%.5g'%z for z in list(row.values())[3:]])
    save('jet_details',rows);save('jet_summary',tab)
if __name__=='__main__':main()
