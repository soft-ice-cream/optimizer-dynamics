"""Build previously unused time targets from verified local .lvm archives."""
from rotorx_core import *
import zipfile,io
INPUT=ORIG/'work'/'downloads'
TH=28800
FS=6000
RANGES={'old':(4800,1200,20),'tail':(14400,1200,16),'short':(30000,300,20)}
def file(tag):return CACHE/('time_'+tag+'.npz')
def capture(tag):return CACHE/('light_'+tag+'.npz')
def widths(tag):return 3 if tag=='tail'else 4
def raw(buf,f):
    line=buf.index(b'X_Value')
    begin=buf.index(b'\n',line)
    columns=buf[line:begin].lower().split(b'\t')
    assert b'trig'in columns[2]and all(b'accel'in k for k in columns[3:7])
    seq=np.loadtxt(io.BytesIO(buf[begin+1:]),delimiter=b'\t',usecols=(0,2,3,4,5,6))
    if seq.shape!=(36000,6)or not np.all(np.diff(seq[:,0])==1.)or not np.isfinite(seq).all():
        raise ArithmeticError('Unexpected samples')
    sensor=seq[:,2:];lamp=seq[:,1]
    for tag,(start,L,nf)in RANGES.items():
        if (L*f)%FS:continue
        k=(L*f)//FS
        idx=np.arange(start,start+L*nf)
        if tag!='old':
            assert start+L*H>=TH and idx[-1]<36000
            assert idx[T[widths(tag)-1]*L]>=TH
            if tag=='short':assert idx[0]>=TH
        def project(a,orders):
            data=a[idx].reshape(nf,L,-1)
            centered=data-data.mean(1,keepdims=True)
            hats=(2./L)*np.fft.rfft(centered,axis=1)[:,np.asarray(orders)*k,:]
            return hats.transpose(2,0,1).astype(np.complex64)
        X=project(sensor,[1,2,3,4]);Z=project(lamp,[1])[0,:,0]
        yield tag,X,Z
def verify_archives():
    expected=json.loads((SRC/'rotor_manifest.json').read_text(encoding='utf8'))['md5']
    meta=json.loads((INPUT/'rotor_meta.json').read_text(encoding='utf8'))
    published={v['key']:v['checksum'].split(':')[-1]for v in meta['files']}
    assert str(meta['doi'])=='10.5281/zenodo.14388093'
    for name,val in expected.items():
        path=INPUT/(name+('.prefix'if name=='Baseline'else'.zip'))
        if published[name+'.zip']!=val or md5(path)!=val:raise ArithmeticError(name)
        yield name,path,val
def extract():
    d=data('rotor2',False)
    old={m:load(SRC/f'rotor{m}.npz')['z']for m in (2,3,4)}
    m0={tag:[]for tag in ('tail','short')}
    indices={tag:[]for tag in m0};light={tag:[]for tag in m0}
    rows=[]
    for group,path,token in verify_archives():
        start=time.perf_counter()
        idx=np.flatnonzero(d['condition']==group)[::4]
        assert len(idx)==200
        maxerr=0.
        with zipfile.ZipFile(path)as f:
            for j in idx:
                name=d['source'][j]
                sel=np.arange(j,j+4)
                assert np.array_equal(d['sensor'][sel],np.arange(4))and np.all(d['source'][sel]==name)
                if f.getinfo(name).file_size>8_000_000:raise ValueError
                for label,obs,angle0 in raw(f.read(name),int(d['frequency'][j])):
                    if label=='old':
                        for m in (2,3,4):
                            delta=np.max(abs(old[m][sel]-obs[:,:,[0,m-1]]))
                            maxerr=max(maxerr,float(delta))
                    else:
                        m0[label].append(obs)
                        light[label].append(angle0)
                        indices[label].append(sel)
        assert maxerr<1.e-7
        rows.append(dict(condition=group,records=len(idx),md5=token,error=maxerr,seconds=time.perf_counter()-start))
        print(rows[-1],flush=True)
    for label in m0:
        a=np.concatenate(m0[label]);b=np.concatenate(indices[label]);c=np.stack(light[label])
        pick=np.argsort(b)
        sel=b[pick]
        assert np.array_equal(sel,np.flatnonzero(np.isin(d['frequency'],(20,40)))if label=='short'else np.arange(len(d['hist'])))
        assert np.array_equal(sel.reshape(-1,4)[:,0]//4,np.sort(sel[::4]//4))
        K=widths(label)
        archive(file(label),dict(index=sel,hist=a[pick,:H],ref=a[pick][:,T[:K],0]))
        # Target files and the light sensor are isolated from the model API.
        archive(file(label+'_labels'),dict(index=sel,target=a[pick][:,T[:K],1:]))
        archive(capture(label),dict(index=sel[::4],light=c[pick[::4]//4]))
    write('time_archive_check',rows)
def records(tag,m,labels=False):
    allrow=data('rotor2',False)
    # Do not propagate the original numerical measurements or masks.
    d=load(file(tag));ii=d['index']
    ans={k:allrow[k][ii]for k in ('ids','note','frequency','sensor','condition','source')}
    n=len(ii)
    ref=np.zeros((n,4),complex)
    q=widths(tag)
    ref[:,:q]=d['ref']
    ans.update(hist=d['hist'][:,:,[0,m-1]].astype(complex),ref=ref,m=m)
    if labels:
        y=load(file(tag+'_labels'))
        assert np.array_equal(y['index'],ii)
        ans.update(target=unit(y['target'][:,:,m-2].astype(complex)))
    return ans
if __name__=='__main__':extract()
