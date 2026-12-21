"""Independent checks from the distributed batch tables (no simulation caches).
No study module is imported. This intentionally checks the archived estimands,
not the validity of the simulator or the choice of baselines.
"""
import sys,csv,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t as Student

HOME=Path(__file__).resolve().parent
D=HOME/'results'
LEVELS=(11,21,41,81,161)
OLD='IJKLMNO'
NEW='QRST'
def read(stem):
    with (D/(stem+'.csv')).open(encoding='utf8',newline='')as h:return list(csv.DictReader(h))
def require(t,reason):
    if not t:raise ArithmeticError(reason)
def near(a,b,reason,abs_tol=1.e-11):
    require(math.isclose(float(a),float(b),rel_tol=2.e-7,abs_tol=abs_tol),(reason,a,b))
def adjust(p):
    # Use a vectorized sorted running maximum of step-down Bonferroni values.
    idx=np.argsort(p)
    z=np.empty_like(p)
    z[idx]=np.minimum(1.,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return z

def family(stem,n,func):
    rows=read(stem)
    require(len(rows)==n,(stem,len(rows)))
    pairs=set();pv=[];sg=[];signs=[];err=0.
    for a in rows:
        key=tuple(a.get(q,'')for q in ('mode','group','first','second','metric','n','T','start'))
        require(key not in pairs,(stem,key))
        pairs.add(key)
        d=np.asarray(func(a),float)
        require(len(d)in (20,24)and np.isfinite(d).all(),key)
        mu,sem=np.mean(d),np.std(d,ddof=1)/math.sqrt(len(d))
        v=Student.ppf(.975,len(d)-1)*sem
        for k,u in [('delta',mu),('lo',mu-v),('hi',mu+v)]:
            near(a[k],u,(stem,key,k))
        err=max(err,abs(float(a['delta'])-mu))
        w,l=int((d>0).sum()),int((d<0).sum())
        require((w,l)==(int(a['wins']),int(a['losses'])),(stem,key,w,l,a['wins'],a['losses']))
        p=2.*Student.cdf(-abs(mu)/sem,len(d)-1)if sem>0. else float(mu==0.)
        q=min(1.,2.*sum(math.comb(w+l,i)for i in range(min(w,l)+1))/2**(w+l))
        near(a['p'],p,(stem,key,'p'))
        near(a['sign'],q,(stem,key,'sign'))
        pv.append(p);sg.append(q);signs.append((np.sign(mu),np.sign(w-l)))
    z=[]
    for a,h,j,(s,t)in zip(rows,adjust(np.array(pv)),adjust(np.array(sg)),signs):
        near(a['holm'],h,stem);near(a['holm_sign'],j,stem)
        i=int(s)if h<.05 else 0;k=int(t)if j<.05 else 0
        require((i,k)==(int(a['result']),int(a['result_sign'])),(stem,i,k))
        z.append(i if i==k else 0)
        if 'both'in a:require(int(a['both'])==z[-1],(stem,z[-1]))
    print(f'{stem:<29} {n:4d}  +{z.count(1):3d}  -{z.count(-1):3d}  ?{z.count(0):3d}  max delta error {err:.2g}')
    return n

def unique(stem,fields):
    rows=read(stem);d={tuple(a[k]for k in fields.split()):a for a in rows}
    require(len(rows)==len(d),(stem,len(rows),len(d)))
    return d

def matrix(d,groups,method,metric,before=(),n=20):
    return np.array([[float(d[(*before,g,str(r),method)][metric])for r in range(n)]for g in groups])

def check_grid(stem,policy,rows):
    for a in rows:
        lev=np.array([int(a['M'+str(n)])for n in LEVELS])
        count=1024 if stem=='wave_counts'else 512
        tag=a[policy]
        budget=int(tag[1:])if tag.startswith('n')and tag[1:].isdigit()else 21
        require(lev.min()>=0 and lev.sum()==count and lev@np.array(LEVELS)==count*budget,(stem,tag))
def early():
    t=unique('markov_refined_runs','n T r key')
    def tv(a):
        f=lambda name:np.array([float(t[a['n'],a['T'],str(i),name]['tv'])for i in range(24)])
        return f(a['second'])-f(a['first'])
    count=family('markov_refined_comparison',48,tv)
    u=unique('gateform_runs','group r key')
    def score(a):
        f=lambda name:matrix(u,OLD,name,'ll').mean(0)
        return f(a['first'])-f(a['second'])
    count+=family('gateform_primary',39,score)
    v=unique('gatetrans_runs','mode n group r key')
    def cross(a):
        groups=OLD if a['mode']=='original'else NEW
        f=lambda name:matrix(v,groups,name,a['metric'],(a['mode'],a['n'])).mean(0)
        return f(a['first'])-f(a['second'])
    for k,n in [('binary',39),('accuracy',39),('brier',39),('pool',56),('adapt',48)]:
        count+=family('gatetrans_'+k,n,cross)
    w=unique('gateadapt_var_records','start group r case')
    require(len(w)==4160 and len(set(x['seed'] for x in w.values()))==2080,'gradient records')
    def gradient(a):
        groups=OLD if a['group']=='old'else 'QRSTUV'
        def f(name):
            return np.array([np.mean([float(w[a['start'],g,str(i),str(j)][name])for g in groups for j in range(8)])for i in range(20)])
        return f(a['second'])-f(a['first'])
    return count+family('gateadapt_var_primary',20,gradient)

def curves():
    count=0
    for tag,key,main,n in [('curve','policy','primary',15),('curve_price','name','primary',31),('curve_pair','name','tests',6)]:
        d=unique(tag+'_runs','group r '+key)
        if tag=='curve_price':check_grid(tag,key,d.values())
        def delta(a):
            f=lambda name:matrix(d,NEW,name,'mae').mean(0)
            return f(a['second'])-f(a['first'])
        count+=family(tag+'_'+main,n,delta)
    e=unique('curve_teach_runs','n tag group r j')
    require(len(e)==9280,'training-seed experiment')
    check_grid('teacher','tag',e.values())
    def seeds(a):
        def f(name):
            ix=['-1']if name in ('peak','n21','n81')else list(map(str,range(5)))
            return [np.mean([float(e[a['n'],name,g,str(i),j]['mae'])for g in 'WXYZ' for j in ix])for i in range(20)]
        return np.subtract(f(a['second']),f(a['first']))
    count+=family('curve_teach_primary',28,seeds)
    train=unique('curve_teach_models','n tag j')
    require(len(train)==110 and sum(int(a['warn'])for a in train.values())==1,'models and warnings')
    m=read('curve_pair_timing')
    require(len(m)==96 and max(float(a['err'])for a in m)<1.e-7,'timing')
    for a in read('curve_pair_means'):
        z=[float(x['ms']) for x in m if x['name']==a['name']]
        near(a['ms'],np.mean(z),'wall clock')
        near(a['mae'],matrix(d,NEW,a['name'],'mae').mean(),'timing MAE')
    return count

def angular():
    d=unique('wave_runs','group r name')
    require(len(d)==6800,'wave runs')
    g=unique('wave_counts','group r policy')
    require(len(g)==1100,'schedules')
    check_grid('wave_counts','policy',g.values())
    def metric(a):
        keys=('A1','A2','A3','A4')if a['group']=='main'else (a['group'],)
        col=a['metric']
        s=-1 if col in ('density','posterior')else 1
        f=lambda name:matrix(d,keys,name,col).mean(0)
        return s*(f(a['first'])-f(a['second']))
    count=sum(family('wave_'+tag,n,metric)for tag,n in
                 [('primary',44),('secondary',48),('groups',220),('truth_groups',240)])
    for a in read('wave_means'):
        keys=('A1','A2','A3','A4')if a['group']=='main'else (a['group'],)
        for t in ('density','posterior','truth','accuracy','changed'):
            near(a[t],matrix(d,keys,a['name'],t).mean(),('wave means',t))
    r=read('wave_replay_full')
    require(len(r)==640 and max(float(a['error'])for a in r)<1.e-7,'service')
    return count
def knot_checks():
    d=unique('knots_runs','group r name')
    require(len(d)==4100,'B runs')
    g=unique('knots_counts','group r policy init')
    require(len(g)==2800,'B schedules')
    check_grid('wave_counts','policy',g.values())
    # Match the mean after deploying each separately, not an ensemble of scores.
    raw=read('knots_starts')
    require(len(raw)==10500,'per model B runs')
    matches=defaultdict(list)
    for a in raw:matches[a['group'],a['r'],a['name']].append(a)
    require(set(matches)==set(d),'model keys')
    fields=('density','posterior','truth','accuracy','changed')
    for b,values in matches.items():
        require(len(values)==(5 if b[-1].split('_')[0] in ('field','first','real','raw')else 1),b)
        for k in fields:near(d[b][k],math.fsum(float(u[k])for u in values)/len(values),('model average',k,b))
    def metric(a):
        keys=('B1','B2','B3','B4')if a['group']=='main'else (a['group'],)
        col=a['metric']
        s=-1 if col in ('density','posterior')else 1
        f=lambda name:matrix(d,keys,name,col).mean(0)
        return s*(f(a['first'])-f(a['second']))
    n=sum(family('knots_'+tag,num,metric)for tag,num in
             [('primary',66),('secondary',70),('groups',330),('truth_groups',350)])
    for a in read('knots_means'):
        keys=('B1','B2','B3','B4')if a['group']=='main'else (a['group'],)
        for t in fields:near(a[t],matrix(d,keys,a['name'],t).mean(),('B means',t))
    r=read('knots_replay')
    require(len(r)==55 and max(float(a['error'])for a in r)<1.e-7,'B deployment')
    A=read('knots_design_b')
    require(len(A)==90 and max(float(a['check'])for a in A)<1.e-6,'design identity')
    z={(a['group'],a['n'],a['kind']):int(a['rank']) for a in A}
    require(z['B5','11','uniform']==6 and z['B5','11','risk']==7,'alias ranks')
    return n
def varied_training():
    d=unique('retrain_runs','group r name')
    m=unique('retrain_history','r net')
    require(len(d)==900 and len(m)==80,'repeated training')
    a=unique('retrain_alloc','group r name')
    require(len(a)==400,'retraining allocations')
    check_grid('wave_counts','name',a.values())
    base=('B1','B2','B3','B4')
    def metric(a):
        g=a['group']
        keys=base if g=='main'else tuple(k for k in base if k!=g[5:])if g.startswith('drop_')else (g,)
        col=a['metric']
        sign=-1 if col in ('density','posterior')else 1
        f=lambda name:matrix(d,keys,name,col).mean(0)
        return sign*(f(a['first'])-f(a['second']))
    for row in read('knots_time_summary'):
        z=[float(v['ms'])for v in read('knots_timing')if v['policy']+'_'+v['kind']==row['name']]
        require(len(z)==8,row['name'])
        near(row['ms'],np.mean(z),'B CPU time')
    return sum(family('retrain_'+k,n,metric)for k,n in [('primary',12),('truth',12),('sensitivity',216)])
def mixed():
    w=unique('knots_swap','group r name')
    d=unique('mixed_runs','group r name')
    require(len(w)==400 and len(d)==1680,'mixed runs')
    require(len(set(a['seed']for a in read('mixed_designs')))==80,'mixed seeds')
    check_grid('wave_counts','policy',read('mixed_counts'))
    def metric(a):
        g=a['group']
        base=('C1','C2','C3','C4')if a['first']!='hybrid'else ('B1','B2','B3','B4')
        keys=base if g=='main'else ('C1','C3','C4')if g=='drop_C2'else (g,)
        col=a['metric']
        sign=-1 if col in ('density','posterior')else 1
        f=lambda name:matrix(w if base[0]=='B1'else d,keys,name,col).mean(0)
        return sign*(f(a['first'])-f(a['second']))
    n=family('knots_swap_tests',72,metric)
    n+=sum(family('mixed_'+k,j,metric)for k,j in [('primary',34),('secondary',36),('groups',136),('truth_groups',144),('omission',8)])
    r=read('mixed_replay')
    require(len(r)==20 and max(float(a['err'])for a in r)<1.e-7 and all(int(a['solves'])==21504 for a in r),'C deployment')
    for v in read('mixed_means'):
        g=v['group']
        keys=('C1','C2','C3','C4') if g=='main'else ('C1','C3','C4')if g=='drop_C2'else (g,)
        for col in ('density','posterior','truth','accuracy','changed'):
            near(v[col],matrix(d,keys,v['name'],col).mean(),('C means',col))
    return n
def tilt_check():
    d=unique('tilt_runs','group r name')
    require(len(d)==640,'tilt runs')
    original=unique('mixed_runs','group r name')
    for (g,r,n),a in d.items():
        require(float(a['posterior'])<=.5*float(a['density'])+1.e-13,'logistic bound')
        require(float(a['changed'])<=float(a['uncertified'])+1.e-13,'margin bound')
        if n=='field':
            for col in ('density','posterior','truth','accuracy','changed'):
                near(a[col],original[g,r,'field_tilt'][col],('tilt field',g,r,col))
    def keys(g):
        return ('C1','C2','C3','C4')if g=='main'else ('C1','C3','C4')
    def metric(a):
        col=a['metric']
        sign=-1 if col in ('density','posterior')else 1
        f=lambda name:matrix(d,keys(a['group']),name,col).mean(0)
        return sign*(f(a['first'])-f(a['second']))
    for a in read('tilt_means'):
        for col in ('density','posterior','accuracy','truth','changed','uncertified','exceed','worst','tail'):
            v=matrix(d,keys(a['group']),a['name'],col)
            near(a[col],v.max()if col in ('worst','tail')else v.mean(),('tilt means',col))
    replay=unique('tilt_replay','group policy')
    require(len(replay)==20 and all(float(r['err'])<1.e-7 and int(r['solves'])==21504
            for r in replay.values()),'tilt deployment')
    return family('tilt_tests',48,metric)
if __name__=='__main__':
    n=early()+curves()
    if '--earlier-only'not in sys.argv:n+=angular()+knot_checks()+varied_training()+mixed()+tilt_check()
    print('PASS',n,'paired comparisons from archived batch tables')
