"""Separate audit of the locked choices and of the raw recorded validation batches.

No training, no PyTorch, and no selection on draws 3 and 4. The rows here are
recomputed from the saved block coordinates, using an independent orthogonal basis.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from itertools import product

from phase3.audit import add, dot, norm, reject, require, unit

ARM = ('W','R')
PANEL = tuple(product(ARM, range(6801,6809)))
METHODS = ('ref','pool','all','end','full','corr')
LABELS = ('base',)+METHODS
TAU = 1.e-5


def average(*x):
    return [math.fsum(v)/len(v) for v in zip(*x,strict=True)]


def scaled(x,a):
    return [v*a for v in x]


def read(p):
    raw=p.read_bytes()
    # SHA-256 refers to LF bytes committed to the repository.
    require(b'\r' not in raw, f'{p} is not LF-normalized')
    j=json.loads(raw)
    json.dumps(j,allow_nan=False)
    return j,hashlib.sha256(raw).hexdigest()


def close(x,y):
    return math.isclose(x,y,abs_tol=2.e-14,rel_tol=1.e-9)


def stamp(x):
    require(len(x)==64 and all(c in '0123456789abcdef' for c in x),'hash')


def summary_job(j):
    arm,seed=j['arm'],j['seed']
    ds=j['draws']
    require((arm,seed) in PANEL and j['backend'] in ('cpu','cuda'),'panel')
    require(j['n']==5_362_762 and len(ds)==4,'wrong problem')
    require(0<=j['max_replay']<1.e-4,'gradient replay')
    for k in ('init','order','state'):
        stamp(j[k])
    require(j['lock_order']==[d['ids'] for d in ds[:2]], 'recorded prefix for choice')
    for key in ('ids','crop_rng','probe_ids','suffix_ids'):
        for d in ds:
            stamp(d[key])
        require(len({d[key] for d in ds})==4,'duplicated draw: '+key)
    for k,size in [('overlap',3400),('probe_overlap',400)]:
        mat=j[k]
        require(len(mat)==4 and all(len(row)==4 for row in mat),'matrix')
        for i,row in enumerate(mat):
            require(row[i]==size,'membership count')
            require(all(y==mat[t][i] and 0<=y<=size for t,y in enumerate(row)),'symmetric overlap')
    require(len(j['probe_in_preview'])==2 and all(0<=x<=400 for x in j['probe_in_preview']),
            'readout/preview overlap')
    for i,d in enumerate(ds):
        require(d['i']==i and all(0<d[k]<j['total'] for k in
                ('static_seconds','end_seconds','back_seconds','full_seconds')), 'time or order')
        require(close(d['back_seconds']+d['end_seconds'],d['full_seconds']),'timing identity')
        require(('losses' in d)==(i>=2) and d['base']>0,'wrong split')
        if i>=2:
            for k in ('accuracy','losses','parts'):
                require(set(d[k])==set(LABELS),'wrong comparison')
            require(set(d['errors'])==set(METHODS),'writeback missing')
            for name in LABELS:
                p=d['parts'][name]
                require(len(p)==2 and min(p)>0 and close(mean(p),d['losses'][name]),
                        'readout batches for '+name)
                a=d['accuracy'][name]
                require(0<=a<=1 and close(400*a,round(400*a)), 'readout accuracy')
            require(d['base']==d['losses']['base'],'baseline')
            for v in d['errors'].values():
                require(len(v)==3 and 0<=min(v) and max(v[:2])<1.e-4,'geometry after FP32 writeback')

    w,a,t,c2=j['w'],j['a'],j['t'],j['c2']
    require(all(len(z)==14 for z in [w,a,t,j['mid']]) and min(w)>0 and dot(t,t)<=c2*(1+1e-10),
            'block parameters')
    basis=[]
    for x in (a,t,w):
        v=reject(x,basis)
        require(norm(v)>1e-10*norm(x),'singular constraints')
        basis.append(unit(v))
    perp=reject(w,basis[:2])
    diag=[max(0.,1.-math.fsum(v*v for v in vals)) for vals in zip(*basis,strict=True)]
    alpha=.1
    while alpha>=1e-7:
        mid=add(w,perp,math.cos(alpha)-1)
        r=norm(perp)*math.sin(alpha)
        margin=min(m-r*math.sqrt(z) for m,z in zip(mid,diag,strict=True))
        if margin>=0 and r>1.e-17:
            break
        alpha/=2
    require(alpha>=1e-7 and alpha==j['alpha'] and close(j['r'],r) and close(j['margin'],margin)
            and math.dist(j['mid'],mid)<2.e-12, 'angle or feasible sphere')
    b=j['b']
    require(norm(b)>1e-17 and set(j['unit'])==set(METHODS),'bad reference')
    s=unit(b)
    K=lambda x: reject(x,[s])
    packets=[b]+[d[k] for d in ds for k in ('q','e','a','h','edecay')]
    require(all(len(x)==14 and math.dist(x,reject(x,basis))<=
                2e-10*max(norm(x),1e-16) for x in packets),'wrong tangent space')
    q=[d['q'] for d in ds]
    e=[d['e'] for d in ds]
    delta=[add(x,y,-1) for x,y in zip(q,e,strict=True)]
    h=average(ds[0]['h'],ds[1]['h'])
    f,E=average(*q[:2]),average(*e[:2])
    correction=K(average(*delta[:2]))
    raw=dict(ref=b,pool=h,all=average(b,ds[0]['h'],ds[1]['h']),end=E,full=f,corr=add(b,correction,1.))
    bad=[k for k,v in raw.items() if norm(v)<=1.e-17]
    u={k:unit(x) if k not in bad else s for k,x in raw.items()}
    require(bad==j['fallback'],'wrong fallback')
    geom=0.
    step=math.sqrt(dot(w,w)+2*dot(w,t)+c2)
    for k,y in u.items():
        require(math.dist(y,j['unit'][k])<1e-9,'choice mismatch '+k)
        xx=add(mid,y,-r)
        require(min(xx)>=-1.e-14,'invalid displacement')
        movement=math.sqrt(dot(xx,xx)+2*dot(xx,t)+c2)
        dz=add(xx,w,-1)
        geom=max(geom,abs(movement-step)/step,abs(dot(a,dz))/(norm(a)*step),
                 abs(dot(t,dz))/(norm(t)*step),abs(norm(dz)-2*norm(perp)*math.sin(alpha/2))/step)
    require(geom<1e-10,'failed geometry')
    errors=[v for d in ds[2:] for v in d['errors'].values()]
    row=dict(arm=arm,seed=seed,backend=j['backend'],r=r,alpha=alpha,margin=margin,geom=geom,
             shift=2*norm(perp)*math.sin(alpha/2)/step,write_length=max(v[0] for v in errors),
             write_slope=max(v[1] for v in errors),write_relative=max(v[2] for v in errors),
             replay=j['max_replay'],preview_images=6800-j['overlap'][0][1],
             holdout_overlap=mean(j['probe_in_preview'])/400,probe_pairs=j['probe_overlap'][2][3],
             total=j['total'],lock=j['locked_seconds'],fallback=' '.join(bad))

    # Off-diagonal products via dot products of sums minus the four self-products.
    def off(x,y):
        return (16*dot(average(*x),average(*y))-math.fsum(dot(v,z) for v,z in zip(x,y,strict=True)))/12
    kd=list(map(K,delta))
    kq=list(map(K,q))
    def J(i):
        return r*math.fsum((dot(q[i],kd[i+1]),dot(q[i+1],kd[i])))/(2*norm(b))
    J12,J34=J(0),J(2)
    require(close(J12,j['predicted_J']),'forecast is not a function of the preview')
    Y=r*dot(s,average(*q))
    row.update(J12=J12,J34=J34,J=r*off(q,kd)/norm(b),Z=r*r*off(kd,kd),R_q=r*r*off(kq,kq),
               X=r*r*off(q,q),Y=Y,D=r*r*off(kq,kq)-2*TAU*Y-TAU**2,
               agree=int(J12*J34>0),constant=int(J34>0),pair_norm=norm(f),
               future_norm=norm(average(*q[2:])),cos_full_end=dot(u['full'],u['end']),
               cos_full_pool=dot(u['full'],u['pool']),cos_full_all=dot(u['full'],u['all']),
               J_self=r*mean(dot(y,z) for y,z in zip(q,kd,strict=True))/norm(b),
               Z_self=r*r*mean(dot(z,z) for z in kd))
    row['sec_ref']=j['reserve_seconds']
    for name in ('full','end','static'):
        row['sec_'+name]=math.fsum(d[name+'_seconds'] for d in ds[:2])
    row.update(cost_pool=row['sec_full']/row['sec_static'],
               cost_all=row['sec_full']/(row['sec_static']+row['sec_ref']),
               cost_end=row['sec_full']/row['sec_end'])
    for k in LABELS:
        row['ce_'+k]=mean(x for d in ds[2:] for x in d['parts'][k])
        row['acc_'+k]=mean(d['accuracy'][k] for d in ds[2:])
    held=average(*q[2:])
    row['J_12to34']=r*dot(held,correction)/norm(b)
    rot=math.hypot(1.,norm(correction)/norm(b))
    row.update(rotate=rot,rotate_gain=row['J_12to34']/rot,rotate_cost=(rot-1)*r*dot(held,s)/rot,
               prior_best=r*norm(f),held_best=r*norm(held))
    for cand,base in [('full',k) for k in ('base','ref','pool','all','end')]+[('corr','ref'),('corr','all')]:
        nm=cand+'_'+base
        effect=[mean(x-y for x,y in zip(d['parts'][base],d['parts'][cand],strict=True)) for d in ds[2:]]
        row['diff_'+nm]=mean(effect)
        row['both_'+nm]=int(min(effect)>0)
        if base=='base':
            continue
        diff=add(u[cand],u[base],-1)
        pre=r*dot(f,diff)
        held_values=[r*dot(y,diff) for y in q[2:]]
        real=mean(held_values)
        row.update({'preview_'+nm:pre,'transfer_'+nm:real-pre,'linear_'+nm:real,
                    'mae_'+nm:mean(abs(x-y) for x,y in zip(effect,held_values,strict=True)),
                    'resid_'+nm:mean(effect)-real})
        if cand=='full' and cand not in bad:
            require(pre>=-1e-13,'preview optimum')
    require(close(row['linear_corr_ref'],row['rotate_gain']-row['rotate_cost']),'spherical correction')
    return row


def load_panel(directory,partial=False):
    panel={}
    summaries=[]
    for p in sorted(directory.glob('conditional-*.json')):
        j,sha=read(p)
        k=(j['arm'],j['seed'])
        require(p.name==f'conditional-{k[0]}-{k[1]}.json' and k not in panel, 'wrong or duplicate file')
        row=summary_job(j)
        panel[k]=j
        summaries.append(dict(**row,sha256=sha,init=j['init'],order=j['order'],state=j['state']))
    require((set(panel)<=set(PANEL) and partial) or set(panel)==set(PANEL),'missing panel')
    require(len({j['backend'] for j in panel.values()})<=1,'mixed backend')
    for seed in range(6801,6809):
        if ('W',seed) in panel and ('R',seed) in panel:
            w,z=panel['W',seed],panel['R',seed]
            require(w['order']==z['order'] and w['init']==z['init'],'unpaired arms')
            require(all(x[k]==y[k] for x,y in zip(w['draws'],z['draws'],strict=True)
                        for k in ['ids','probe_ids','crop_rng','suffix_ids']), 'unpaired futures')
    summaries.sort(key=lambda d:PANEL.index((d['arm'],d['seed'])))
    return panel,summaries


def dump(path,rows):
    if not rows:
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:format(x,'.13g') if isinstance(x,float) else x for k,x in row.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('--partial',action='store_true')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    jobs,summaries=load_panel(args.data,args.partial)
    if args.out:
        dump(args.out,summaries)
    print('rows',len(summaries),'errors',max((r['geom'] for r in summaries),default=0.))
