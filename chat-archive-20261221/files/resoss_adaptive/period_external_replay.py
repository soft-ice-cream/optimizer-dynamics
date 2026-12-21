"""Reproduce selected physical groups independently of period_core and period_evaluate.

The shared component is the deterministic per-record feature extraction, checked
separately for grouping and high-channel parity. Training and test archives are
only read. Prints diagnostics to stdout. All numerical work uses one CPU thread.
"""
import period_external_audit as audit
from period_external_audit import np,verify,require
from collections import Counter,defaultdict
import json
import argparse
import period_readout as readout


def innovations(n,m,seed):
    rng=np.random.default_rng(seed)
    amp=np.sqrt(2.*rng.uniform(.45,1.85,(n,2)))
    phi=rng.uniform(-np.pi,np.pi,(n,2))
    q,p=amp*np.cos(phi),-amp*np.sin(phi)
    F=rng.uniform(.18,.75,(n,2))
    gamma=rng.uniform(.055,.22,(n,2))
    delta=np.column_stack([np.zeros(n),rng.uniform(-1.3,1.3,n)])
    speed=rng.uniform(.5,1.75,(n,1))*np.array([1,m])
    sigma=rng.uniform(.018,.16,(n,2))
    common=rng.random(n)<.5
    thermal=rng.standard_normal((n,12,2,32))
    clk=rng.standard_normal((n,12,2,32))
    clk[common,:,1]=clk[common,:,0]
    err=rng.standard_normal((n,12,2,2))
    return q,p,F,gamma,delta,speed,sigma,thermal,clk,err,common


def sample(total,m,seed,rows,theta):
    # Replay a whole RNG block first. Earlier parameter draws depend on its true size.
    ids=np.asarray(rows,dtype=int)
    require(np.all(ids[1:]>ids[:-1]) and ids[0]>=0 and ids[-1]<total,"unordered sample")
    selections=[]
    for j in np.unique(ids//256):
        block=innovations(min(total-256*int(j),256),m,seed+int(j))
        use=ids[ids//256==j]%256
        selections.append([f[use] for f in block])
    full=tuple(np.concatenate(items) for items in zip(*selections))
    return full+(np.broadcast_to(theta,(total,))[ids],)


def simulate(blocks,m):
    q,p,F,gamma,delta,speed,sigma,thermal,clk,err,common,theta=(
        np.concatenate(v) for v in zip(*blocks))
    h=.72/(12*32)
    damping=np.exp(-2.*h*gamma)
    amplitude=np.sqrt((1.-damping*damping)*F)
    nominal=np.pi*np.array([1,m])/16.+delta*h
    angular=speed*np.sqrt(h)
    position=np.empty((len(q),12,2,16))
    force=np.empty_like(q)
    H=np.zeros(len(q))
    D=np.zeros(len(q))
    for t in range(384):
        k,j=divmod(t,32)
        if not j%2:
            position[:,k,:,j//2]=q
        force[:,0]=m*q[:,0]**(m-1)*q[:,1]
        force[:,1]=q[:,0]**m
        step=.5*h if t==0 else h
        angle=nominal+angular*clk[:,k,:,j]
        c,s=np.cos(angle),np.sin(angle)
        noise=thermal[:,k,:,j]
        score_vector=-step*force*damping/amplitude
        H+=(noise*score_vector).sum(axis=1)
        D+=(score_vector**2).sum(axis=1)
        pv=(p-(theta*step)[:,None]*force)*damping+noise*amplitude
        q,p=q*c+pv*s,pv*c-q*s
    # Direct FFT bins, independent of the simulator's carrier quadrature code.
    bins=np.fft.rfft(position,axis=-1,norm="forward")
    y=np.sqrt(2.)*np.stack([bins[:,:,0,1],bins[:,:,1,m]],axis=-1)
    y+=sigma[:,None,:]*(err[:,:,:,0]+1j*err[:,:,:,1])
    return y,common,np.column_stack([H,H*H-D])


def features(y,m,errors):
    x=readout.features(y,m)
    pick=np.unique([0,1,31,len(y)//2,len(y)-1])[::-1]
    plain=readout.features(y[pick],m,batch=1)
    mirror=readout.features(y[pick]*np.array([1.,-1.]),m,batch=2)
    for key in x:
        verify(plain[key],x[key][pick],"feature_batch",errors)
        parity={"odd":-1,"even":1}.get(key,np.array([-1.,1.]))
        verify(mirror[key],x[key][pick]*parity,"feature_flip",errors)
    return x


def aggregate(f):
    a=.25*f[:,:24,:,0]
    b=f[:,:24,:,1]/32.
    logcosh=np.abs(a)+np.log1p(np.exp(-2.*np.abs(a)))-np.log(2.)
    return np.stack([4.*a.sum(axis=1),f[:,:,:,1].sum(axis=1),
                     np.sum(a+b-logcosh,axis=1),np.arcsinh(f[:,:,:,1]/32.).sum(axis=1)],axis=-1)


def replay(m,u,found,errors,coverage):
    seed=audit.base(m,u)
    length=audit.SIZE[m-1]
    parts={}
    fit_ids=np.array([0,95,255,256,681,682,1363,1364,2045,2046,2047])
    risk_ids=np.array([0,255,256,4095,4096,8191])
    if (m,u) in found["fit"]:
        src=sample(2048,m,seed,fit_ids,0.)
        for name,theta in [("y",0.),("p",.25),("n",-.25)]:
            parts[name]=src[:-1]+(np.full(len(fit_ids),theta),)
    if (m,u) in found["risk"]:
        parts["risk"]=sample(8192,m,seed+1000,risk_ids,0.)
    if (m,u) in found["stats"]:
        output=audit.read("stats",m,u)
        models=audit.read("network",m,u)
        # Last calibration and first test may share one draw but use different rows.
        # Positive group 10 spans records [240,264), crossing another draw boundary.
        indices={"null":[0,398,399,798],"mixed":[0,399],"positive":[0,10,399]}
        signs=.25*(2*np.random.default_rng(seed+9000).integers(0,2,length*400)-1)
        for key,off,L,N,theta in (("null",3000,length,799,0.),("mixed",5000,length,400,signs),
                                   ("positive",7000,24,400,.25)):
            rows=np.concatenate([np.arange(i*L,(i+1)*L) for i in indices[key]])
            parts[key]=sample(N*L,m,seed+off,rows,theta)
    if not parts:
        return
    y,shared,labels=simulate(parts.values(),m)
    x=features(y,m,errors)
    offset=0
    if "y" in parts:
        cache=audit.read("fit",m,u)
    for key,block in parts.items():
        stop=offset+len(block[0])
        xx=audit.section(x,offset,stop)
        if key in ("y","p","n","risk"):
            if key=="risk":
                src=audit.read("risk",m,u)["y"]
                ids=risk_ids
            else:
                src=cache[key]
                ids=fit_ids
            for field in xx:
                verify(xx[field],src[field][ids],"features_"+key,errors,1.e-7)
            if key=="y":
                require(np.array_equal(shared[offset:stop],cache["clock"][ids]),(m,u,"common clock"))
                verify(labels[offset:stop],cache["values"][ids,0,:],"raw_label",errors,1.e-8)
            coverage[key+"_records"]+=len(ids)
        else:
            rows=indices[key]
            f=audit.numpy_all(xx,models).reshape(len(rows),-1,len(audit.ALL),2)
            scores=aggregate(f)
            if key=="null":
                target=np.stack([output["cal"][i] if i<399 else output["null"][i-399] for i in rows])
                verify(scores,target,"scores_null",errors,1.e-7)
            else:
                cols=slice(0,None,2) if key=="positive" else slice(1,None,2)
                verify(scores[:,:,cols],output["alt"][rows,:,cols],"scores_"+key,errors,1.e-7)
            coverage[key+"_groups"]+=len(rows)
        offset=stop
    require(offset==len(y),(m,u,"unexamined records"))
    coverage["simulated_records"]+=len(y)


def check(full=False,limit=None):
    found=audit.snapshot()
    if full:
        require(all(len(v)==len(audit.CASES) for v in found.values()),"missing files")
        require(limit is None,"cannot combine --limit and --complete")
    errors=defaultdict(float)
    coverage=Counter()
    for m,u in audit.CASES[:limit]:
        replay(m,u,found,errors,coverage)
    return {"archives":{k:len(v) for k,v in found.items()},"checked":dict(coverage),"maxima":dict(errors)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete",action="store_true")
    parser.add_argument("--limit",type=int,default=None)
    options=parser.parse_args()
    print(json.dumps(check(options.complete,options.limit),indent=2))
