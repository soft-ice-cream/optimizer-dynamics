"""Training-only trigger archive and the last two additional h=8 queries."""
from rotorx_time_data import *
LAMP=CACHE/'teacher_lamp.npz'
FAR=CACHE/'far.npz'
FAR_LABEL=CACHE/'far_labels.npz'
def total():
    d=data('rotor2',False)
    z0=load(SRC/'rotor2.npz')['z']
    z1=load(SRC/'rotor3.npz')['z']
    z2=load(SRC/'rotor4.npz')['z']
    lamp=np.empty((1200,30),np.complex64)
    series=np.empty((4800,30,4),np.complex64)
    done=np.zeros(1200,int)
    for group,path,digest in verify_archives():
        t=time.perf_counter()
        with zipfile.ZipFile(path)as z:
            for j in np.flatnonzero(d['condition']==group)[::4]:
                name=d['source'][j]
                buf=z.read(name)
                begin=buf.index(b'\n',buf.index(b'X_Value'))
                v=np.loadtxt(io.BytesIO(buf[begin+1:]),delimiter=b'\t',usecols=(2,3,4,5,6))
                assert v.shape==(36000,5)and np.isfinite(v).all()
                raw=v.reshape(30,1200,-1)
                k=d['frequency'][j]//5
                spec=(2./1200)*np.fft.rfft(raw-raw.mean(1,keepdims=True),axis=1)
                lamp[j//4]=spec[:,k,0]
                series[j:j+4]=spec[:,k*np.arange(1,5),1:].transpose(2,0,1)
                done[j//4]+=1
        print(group,round(time.perf_counter()-t,2),flush=True)
    assert np.all(done==1)
    for m,base in zip((2,3,4),(z0,z1,z2)):
        assert np.array_equal(series[:,4:24,[0,m-1]],base)
    assert np.array_equal(load(capture('tail'))['light'],lamp[:,12:28])
    # Keep all trigger references out of the later-time prediction data.
    archive(LAMP,dict(samples=lamp[:,4:24]))
    archive(FAR,dict(h0=series[:,9:21],h1=series[:,10:22],r0=series[:,28,0],r1=series[:,29,0]))
    archive(FAR_LABEL,dict(y0=series[:,28,1:],y1=series[:,29,1:]))
def far_observed(m,j):
    d=load(FAR)
    hist=d['h'+str(j)][:,:,[0,m-1]].astype(complex)
    r=np.zeros((len(hist),4),complex)
    r[:,-1]=d['r'+str(j)]
    return hist,r
def far_features(m,j):
    from rotorx_pre import visible
    dest=CACHE/f'far{m}_{j}.npz'
    if dest.exists():return
    start=time.perf_counter()
    h,r=far_observed(m,j)
    vals=[]
    for p in parts(len(h),192):
        # Do not compute irrelevant queries with alternative references.
        out=visible(h[p],r[p],m,arms=('half',))
        vals.append({k:v[:,[-1]]for k,v in out.items()if k in ('half','ref','info','pref','spec')})
    archive(dest,mixed(vals))
    print(m,j,round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='build':total()
    elif sys.argv[1]=='features':
        for m in (2,3,4):
            for j in (0,1):far_features(m,j)
    else:raise KeyError
