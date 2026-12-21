"""End-aligned rectangular windows for the time-unit check."""
from rotorx_time_data import *
from rotorx_teacher_data import FAR,FAR_LABEL
DURATION={'d05':.05,'d10':.10,'d15':.15,'d20':.20,'d25':.25,'d30':.30}
def location(tag,labels=False):
    return CACHE/f'rate_{tag}{"_labels"if labels else""}.npz'
def observed(tag,m,labels=False):
    if tag=='d05':return records('short',m,labels)
    d=load(location(tag))
    a=data('rotor2',False)
    idx=d['index']
    out={k:a[k][idx]for k in ('ids','note','source','condition','frequency','sensor')}
    out.update(hist=d['hist'][:,:,[0,m-1]].astype(complex),ref=d['ref'].astype(complex),m=m)
    if labels:
        y=load(location(tag,True))
        assert np.array_equal(d['index'],y['index'])
        out['target']=unit(y['target'][:,:,m-2].astype(complex))
    return out
def cutframes(a,f,L):
    assert a.shape==(36000,4) and (f*L)%FS==0
    k=(f*L)//FS
    p=a[-20*L:].reshape(20,L,4)
    p=p-p.mean(axis=1,keepdims=True)
    s=2./L*np.fft.rfft(p,axis=1)[:,k*np.arange(1,5)]
    return s.transpose(2,0,1).astype(np.complex64)
def build():
    d=data('rotor2',False)
    old=load(SRC/'rotor2.npz')['z']
    inputs=load(FAR);truth=load(FAR_LABEL)
    short=load(file('short'));short_y=load(file('short_labels'))
    small=np.zeros(len(d['note']),int);small[short['index']]=np.arange(len(short['index']))
    out={k:[]for k in DURATION}
    indices={k:[]for k in DURATION}
    log=[]
    for group,path,token in verify_archives():
        start=time.perf_counter()
        pick=np.flatnonzero(d['condition']==group)[::4]
        assert len(pick)==200
        with zipfile.ZipFile(path)as zip0:
            for j in pick:
                f=int(d['frequency'][j]);sel=np.arange(j,j+4)
                assert np.array_equal(d['sensor'][sel],np.arange(4))
                name=d['source'][j]
                assert np.all(d['source'][sel]==name)
                buf=zip0.read(name)
                line=buf.index(b'X_Value')
                begin=buf.index(b'\n',line)
                columns=buf[line:begin].lower().split(b'\t')
                assert all(b'accel'in k for k in columns[3:7])
                v=np.loadtxt(io.BytesIO(buf[begin+1:]),delimiter=b'\t',usecols=(0,3,4,5,6))
                assert v.shape==(36000,5)and np.isfinite(v).all()and np.all(np.diff(v[:,0])==1.)
                for tag,step in DURATION.items():
                    L=round(step*FS)
                    if L*f%FS:continue
                    s=cutframes(v[:,1:],f,L)
                    if tag=='d05':
                        idx=small[sel]
                        assert np.array_equal(s[:,:H],short['hist'][idx])
                        assert np.array_equal(s[:,T,0],short['ref'][idx])
                        assert np.array_equal(s[:,T,1:],short_y['target'][idx])
                    if tag=='d20':
                        assert np.array_equal(s[:,:14,:2],old[sel,6:20])
                        assert np.array_equal(s[:,:H],inputs['h1'][sel])
                        assert np.array_equal(s[:,-1,0],inputs['r1'][sel])
                        assert np.array_equal(s[:,-1,1:],truth['y1'][sel])
                    out[tag].append(s)
                    indices[tag].append(sel)
        log.append(dict(group=group,md5=token,n=len(pick),seconds=time.perf_counter()-start))
        print(log[-1],flush=True)
    for tag,b in out.items():
        idx=np.concatenate(indices[tag])
        order=np.argsort(idx);ii=idx[order]
        L=round(DURATION[tag]*FS)
        assert np.array_equal(ii,np.flatnonzero(d['frequency']*L%FS==0))
        if tag=='d05':continue
        s=np.concatenate(b)[order]
        archive(location(tag),dict(hist=s[:,:H],ref=s[:,T,0],index=ii))
        archive(location(tag,True),dict(target=s[:,T,1:],index=ii))
    write('rate_archive_check',log)
if __name__=='__main__':build()
