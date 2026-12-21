"""Causal blind harmonic selection and a no-overlap leakage sensitivity check for TinySOL."""
from audio_data import *
def yin(x,sr,threshold=.1):
    """YIN-style estimator from independent frames with equal overlap length at every lag."""
    x=np.asarray(x,float)
    n,L=x.shape
    lo=max(2,round(sr/1320));hi=round(sr/65);width=L-hi-1
    assert width>=hi
    x=x-x.mean(1,keepdims=True)
    nf=1<<(L-1).bit_length()
    # Circular FFT suffices because only lags 0...hi+1 on the first 'width' samples are read.
    corr=np.fft.irfft(np.fft.rfft(x,nf)*np.fft.rfft(x[:,:width],nf).conj(),nf)[:,:hi+2]
    cum=np.column_stack([np.zeros(n),np.cumsum(x*x,1)])
    energy=cum[:,width:]-cum[:,:hi+2]
    delta=np.maximum(energy+energy[:,0:1]-2*corr,0.)
    v=delta[:,1:]
    v=v*np.arange(1,hi+2)/np.maximum(np.cumsum(v,axis=1),1e-24)
    v=np.column_stack([np.ones(n),v])
    minima=(v[:,lo:hi+1]<=v[:,lo-1:hi])&(v[:,lo:hi+1]<v[:,lo+1:hi+2])
    good=minima&(v[:,lo:hi+1]<threshold)
    pick=lo+np.where(good.any(1),good.argmax(1),v[:,lo:hi+1].argmin(1))
    i=np.arange(n)
    a,b,c=delta[i,pick-1],delta[i,pick],delta[i,pick+1]
    offset=np.clip(.5*(a-c)/np.maximum(a-2*b+c,1.e-24),-.5,.5)
    hz=sr/(pick+offset)
    active=energy[:,0]>1.e-16
    return np.exp(np.median(np.log(hz[active]))) if active.any() else None
def bins(hz,L,sr):
    return np.rint(np.arange(1,3)*hz*L/sr).astype(int)
def pair_coeff(a,hz,sr,hann):
    n,L=a.shape
    p=bins(hz,L,sr)
    assert p[1]>p[0]>0 and p[1]<L//2
    w=np.hanning(L+1)[:-1] if hann else np.ones(L)
    z=np.fft.rfft(a*w)[:,p]*(2/w.sum())
    return z*np.exp(-2j*np.pi*np.arange(n)[:,None]*hz*np.arange(1,3)*L/sr)
def sanity():
    sr=44100;L=round(.064*sr)
    err=[]
    for f in [82.4,122.8,250.,444.4,1101.]:
        d=2*np.pi*f*np.arange(H*L)/sr
        hz=yin((np.sin(d)+.55*np.sin(2*d-.8)).reshape(H,L),sr)
        err.append(abs(1200*np.log2(hz/f)))
    assert max(err)<3.
    return max(err)
def main():
    test=sanity()
    sol=read('sol2')
    known=set(sol['note'])
    pos={n:i for i,n in enumerate(sol['note'])}
    audio,table=paths('sol')
    with table.open(encoding='utf-8-sig') as f:meta={r['Path']:r for r in csv.DictReader(f)}
    dest={'hann2':[],'blind2':[]}
    err=[];same=[]
    sr=44100;L=round(.064*sr)
    with tarfile.open(audio,mode='r|gz',bufsize=262144) as tf:
        for rec in tf:
            key=rec.name.removeprefix('./')
            if not rec.isfile() or key not in meta:continue
            row=meta[key]
            midi=int(row['Pitch ID'])
            if not 40<=midi<=84:continue
            with wave.open(io.BytesIO(tf.extractfile(rec).read()),'rb') as w:
                assert w.getframerate()==sr and w.getnchannels()==1 and w.getsampwidth()==2
                data=np.frombuffer(w.readframes((BASE_START+N)*L),dtype='<i2')/32768.
            if len(data)<(BASE_START+N)*L:continue
            a=data[BASE_START*L:].reshape(N,L)
            pitch=440*2.**((midi-69)/12)
            inst=row['Instrument (abbr.)']
            tuned=row['Needed digital retuning'].strip().lower()=='true'
            if key in known:
                z=pair_coeff(a,pitch,sr,False)
                assert np.max(abs(sol['z'][pos[key]]-z))<2.e-6
                u=pair_coeff(a,pitch,sr,True)
                dest['hann2'].append((inst,key,BASE_START,midi,u,tuned,0.,True,True,pitch))
            hz=yin(a[:H],sr)
            if hz is None:continue
            cents=1200*np.log2(hz/pitch)
            match=np.array_equal(bins(hz,L,sr),bins(pitch,L,sr))
            err.append(cents);same.append(match)
            u=pair_coeff(a,hz,sr,False)
            if frame(u,(a*a).mean(1),2,0) is None:continue
            dest['blind2'].append((inst,key,BASE_START,midi,u,tuned,cents,match,key in known,hz))
    result=dict(valid_pitch=len(err),median_abs_cents=float(np.median(abs(np.asarray(err)))),
        fraction_50c=float(np.mean(abs(np.asarray(err))<=50)),fraction_same_bins=float(np.mean(same)),
        pure_sine_max_cents=float(test))
    for tag,rows in dest.items():
        keys=['ids','note','start','pitch','z','tuned','cents','same','overlap','hz']
        d=dict(zip(keys,map(np.asarray,zip(*rows))))
        d['z']=d['z'].astype(np.complex64)
        if tag=='hann2':assert np.array_equal(d['note'],sol['note'])
        np.savez_compressed(DATA/f'{tag}.npz',**d)
        result[tag]=dict(n=len(rows),ids=len(set(d['ids'])),n_tuned=int(d['tuned'].sum()),
              match_and_overlapping=int((d['same']&d['overlap']).sum()),
              same=int(d['same'].sum()),in50=int((abs(d['cents'])<=50).sum()))
    (DATA/'front_manifest.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main()
