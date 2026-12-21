"""Independent checks of the endpoint study from saved per-run measurements.

Default checks use Python's standard library and never modify results.
The optional 'demo' command reruns the public example with fitted networks.
"""
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
from math import (atan2,comb,cos,exp,fsum,isclose,isfinite,lgamma,log,log1p,
                  pi,sin,sqrt)
from statistics import fmean,stdev,quantiles
import ast,csv,re,sys,zipfile,struct

HOME=Path(__file__).resolve().parent
RESULTS=HOME/'results'
DESIGN=[(m,k,c)for k,c in ((12,8.64),(12,1.),(12,.36),(12,.03),(48,1.),(48,.1))
            for m in (3,2,1)]
HELD=[t for t in DESIGN if t[0]==2]+[(3,12,.15),(3,12,3.),(1,24,.2),(1,24,2.),
                                         (2,24,.2),(2,24,2.),(2,72,.3),(2,12,12.)]
CASES=(0,1,2,3,7,16)
COST_DESIGNS=(0,3,7,10,12,15)
SPECS={
    'pf_readout':(32,3040000000,100000,100,(0,1,20,21),270),
    'pf_basis':(32,3042000000,100000,100,(0,1),216),
    'pf_certificate':(32,3046000000,100000,100,(0,1,2),345),
    'pf_neural':(32,3048000000,100000,100,(0,1,2,4,5,20,21),954),
    'slots_bridge':(32,3048000000,100000,100,(),1116),
    'slots_frozen':(16,3009180000,1000,1,(0,),72),
    'slots_frozen_learn':(24,3009200000,10000,100,(0,1,4,5,6,7),288),
    'slots_projection':(16,3009150000,1000,10,(0,1),72),
    'slots_transfer':(24,3012102000,100,10000,(0,1,4,5,20,21,30),518)
}

def table(stem):
    with (RESULTS/('ends_geo_'+stem+'.csv')).open(encoding='utf-8-sig',newline='') as src:
        raw=csv.DictReader(src)
        assert len(raw.fieldnames)==len(set(raw.fieldnames)),stem
        data=list(raw)
        assert data and all(None not in row and None not in row.values()for row in data),stem
        return data

def near(x,y,atol=1.e-11,rtol=1.e-10):
    if not isclose(float(x),float(y),abs_tol=atol,rel_tol=rtol):
        raise ArithmeticError((x,y))

def sources():
    files=sorted(HOME.glob('ends_geo_*.py'))
    for p in files:ast.parse(p.read_text(encoding='utf-8'),filename=p.name)
    docs=sorted(HOME.glob('ends_geo_*.md'))+sorted(RESULTS.glob('ends_geo_*.md'))
    links=0
    for p in docs:
        text=p.read_text(encoding='utf-8')
        for f in re.findall(r'\]\(([^)]+)\)',text):
            if f.startswith(('http:','https:')):continue
            target=p.parent/f.split('#',1)[0]
            if not target.is_file():raise FileNotFoundError((p.name,target))
            links+=1
        for f in re.findall(r'(?m)^python [^\n]*?(ends_geo_\w+\.py)\b',text):
            assert (HOME/f).is_file(),(p.name,f)
    return len(files),len(docs),links

def harmonic():
    """Direct 32-point force averaging vs closed resonant drift and heat moments."""
    peak=0.
    for m in (1,2,3):
        for a in range(19):
            r1=.7+.65*a/18.
            r2=1.33-.45*a/18.
            t1=2.*pi*a/19.
            t2=2.*pi*(a+1)**2/59.
            gamma=.116;thermal=.43
            direct=[]
            for j in range(32):
                q=sqrt(2.)*r1*cos(2.*pi*j/32.+t1)
                p=-sqrt(2.)*r1*sin(2.*pi*j/32.+t1)
                u=sqrt(2.)*r2*cos(2.*pi*m*j/32.+t2)
                v=-sqrt(2.)*r2*sin(2.*pi*m*j/32.+t2)
                x=m*q**(m-1)*u
                y=q**m
                direct.append((q**m*u,-p*x,-v*y,q*x/(2.*r1*r1),u*y/(2.*r2*r2),
                       -2.*gamma*p*p+2.*gamma*thermal,4.*gamma*thermal*p*p,
                       gamma*thermal*q*q/r1**4,-2.*gamma*thermal*p*q/r1**2))
            c=2.**((1.-m)*.5)*r1**m*r2
            z=c*cos(t2-m*t1);b=c*sin(t2-m*t1)
            expected=(z,-m*b,b,m*z/(2.*r1**2),z/(2.*r2**2),
                       2.*gamma*(thermal-r1**2),4.*gamma*thermal*r1**2,gamma*thermal/r1**2,0.)
            peak=max(peak,max(abs(t-fmean(v))for t,v in zip(expected,zip(*direct))))
    assert peak<1.e-12
    return peak

def spread(v):
    return fmean(v),stdev(v)/sqrt(len(v))

def pvalue(v,oneside=False):
    """Integrate a Student t tail by the recurrence for powers of sine."""
    if min(v)==max(v):return 1.
    a,e=spread(v)
    p=tail(abs(a/e),len(v)-1)
    if oneside:return .5*p if a>=0. else 1.-.5*p
    return p

def tail(t,df):
    angle=atan2(sqrt(df),t)
    y=angle if df%2 else 1.-cos(angle)
    for j in range(2 if df%2 else 3,df,2):
        y=((j-1)*y-sin(angle)**(j-1)*cos(angle))/j
    p=2.*max(0.,y)*exp(lgamma(.5*(df+1))-lgamma(.5*df))/sqrt(pi)
    return p

@lru_cache(None)
def critical(n,denominator=2):
    lo,hi=0.,32.
    for _ in range(65):
        mid=(lo+hi)*.5
        if tail(mid,n-1)>.1/denominator:lo=mid
        else:hi=mid
    return hi

def interval(q,v):
    mu,se=spread(v)
    near(mu,q['mean'])
    if 'se'in q:near(se,q['se'])
    if 'lo' in q and 'hi' in q:
        width=critical(len(v))*se
        near(q['lo'],mu-width)
        near(q['hi'],mu+width)

def psign(v):
    a=sum(x>0. for x in v);b=sum(x<0. for x in v)
    return min(1.,2.*sum(comb(a+b,j)for j in range(min(a,b)+1))/2**(a+b))

def groups(stem,design,reps):
    if stem=='slots_transfer':
        byrep=[table(f'{stem}_{j}')for j in range(reps)]
        assert all(len(z)==len(design)for z in byrep)
        return [list(x)for x in zip(*byrep)]
    if stem in ('slots_frozen','slots_projection'):
        rows=table(stem)
        assert len(rows)==reps*len(design)
        return [rows[i*reps:i*reps+reps] for i in range(len(design))]
    return [table(f'{stem}_{i}')for i in range(len(design))]

def seedbook():
    seen={}
    def reserve(kind,seed,offsets):
        for t in offsets:
            n=seed+t
            if n in seen:raise ValueError((n,seen[n],kind))
            assert 3000000000<=n<3050000000
            seen[n]=kind
    for i in range(18):
        for j in range(24):reserve('direct',3010000000+100000*i+100*j,(0,))
        for j in range(16):reserve('old_fit',3020000000+100000*i+100*j,(0,1))
        for j in range(48 if DESIGN[i][2]in(.03,.1)else 32):
            reserve('old_bound',3030000000+100000*i+100*j,(0,1,2))
        for j in range(16):reserve('gate',3044000000+100000*i+100*j,(0,1))
        reserve('decision',3012520000+100*i,(0,1))
        reserve('pf_student',3009100000+100*i,(0,1))
        reserve('slots_student',3009400000+100*i,(0,1))
    for i in COST_DESIGNS:
        reserve('timing',3008920000+10000*i,(0,1,2))
        for u in range(1,10):
            reserve('timing',3008920000+10000*i+100*u,(0,1,2,4,5,20,21,30))
    reserve('demo',3012500000,(0,1))
    for j in range(24):
        seed=3012100000+10000*j
        for i in range(12):reserve('transfer',seed+100*i,(0,1))
        reserve('transfer',seed,(1530,1531))
    for i in CASES:
        for j in range(64):reserve('fresh actions',3013000000+i*10000+j*10,(0,1))
    for stem,(reps,start,di,du,offsets,_)in SPECS.items():
        for i in range(len(HELD if stem=='slots_transfer'else DESIGN)):
            for j in range(reps):reserve(stem,start+di*i+du*j,offsets)
    return Counter(seen.values())

def check_ranges(data,stem):
    ranges=table(stem+'_ranges')
    assert len(ranges)==len(data)==18
    for i,(q,rows)in enumerate(zip(ranges,data)):
        assert int(q['i'])==i
        n=len(rows)
        a,e=spread([float(row['main_lower'])for row in rows])
        b,f=spread([float(row['main_gap'])for row in rows])
        for row in rows:near(float(row['main_lower'])+float(row['main_gap']),row['main_upper'])
        for k,v in zip(('lower','gap','upper','one_sided_18'),(a,b,a+b,b+critical(n,18)*f)):
            near(q[k],v)
        lo=a-critical(n,36)*e
        hi=b+critical(n,36)*f
        near(lo,q['simultaneous_low'])
        near(hi,q.get('simultaneous_high',q.get('simultaneous_gap')))
        near(lo/(lo+hi)if lo>0. and hi>=0. else -1.,q['conservative_fraction'])

def legacy():
    """Read the first sensor study and the original information bound."""
    examples=tests=0
    for stem in ('','bound_'):
        groups=[]
        for i,design in enumerate(DESIGN):
            cols=table(f'{stem}test_{i}')
            groups.append(cols)
            n=(48 if design[2] in (.03,.1) else 32) if stem else 24
            seed=(3030000000 if stem else 3010000000)+100000*i
            assert len(cols)==(n if stem else 6*n)
            check=Counter()
            for q in cols:
                u=int(q['u'])
                assert 0<=u<n and int(q['seed'])==seed+100*u
                assert int(q['i'])==i and int(q['n'])==(128 if stem else 512)
                assert (int(q['m']),int(q['K']),float(q['c']))==design
                check[u,q.get('key','')]+=1
            assert max(check.values())==1
        def vector(q,ref=False):
            data=groups[int(q['i'])]
            if stem:return [float(x[q['key']])for x in data]
            vs={int(x['u']):float(x[q['metric']]) for x in data if x['key']==q['ref'if ref else'key']}
            return [vs[k]for k in range(24)]
        estimates=table(stem+'estimates')
        for q in estimates:interval(q,vector(q))
        examples+=len(estimates)
        byfamily=defaultdict(list)
        for q in table(stem+'comparisons'):
            v=vector(q)
            if not stem:v=[a-b for a,b in zip(v,vector(q,True))]
            interval(q,v)
            assert int(q['plus'])==sum(t>0. for t in v)
            threshold=spread(v)[1]if stem else stdev(v)*sqrt(23./24.)
            near(q['p'],pvalue(v)if threshold>1.e-15 else float(abs(fmean(v))<1.e-15))
            near(q['sign'],psign(v))
            byfamily[q.get('family',q.get('metric'))].append(q)
            tests+=1
        for seq in byfamily.values():
            for raw,adj in (('p','holm'),('sign','holm_sign')):
                h=0.
                for idx,q in enumerate(sorted(seq,key=lambda t:float(t[raw]))):
                    h=max(h,min(1.,float(q[raw])*(len(seq)-idx)))
                    near(h,q[adj])
        assert sorted(map(len,byfamily.values()))==([90,90] if stem else [54,108])
        if stem:check_ranges(groups,'bound')
    return examples,tests

def paired_differences(stem,row,old=None):
    """Rebuild scored comparisons and soft-vs-hard identities before pooling."""
    value=lambda name:float(row[name])
    def difference(name,first,second,multiplier=1.):
        near(value(name),multiplier*(value(first)-value(second)),5.e-14)
    def gap(key):
        return value('gain_'+key)-value(('hard_'if stem=='slots_transfer'else'hardgain_')+key)
    if stem=='pf_neural':
        for key in ('hard','thermal','sensor','causal','local','implicit','crn','sensorcrn','pair','skip','ref'):
            difference('vs_'+key,'gain_smooth','gain_'+key)
            difference('hardvs_'+key,'hardgain_smooth','hardgain_'+key)
            if 'four_'+key in row:difference('four_'+key,'gain_smooth4','gain_'+key)
            for metric in ('gap','bvar','mse','auc','accuracy','brier'):
                name=metric+'_vs_'+key
                if name in row:difference(name,metric+'_smooth',metric+'_'+key,
                             1. if metric in ('auc','accuracy')else -1.)
        near(value('diag_skip'),gap('skip'))
        near(value('diag_ref'),gap('ref'))
        near(value('diag_fit'),gap('smooth')-gap('skip'))
        near(value('diag_pair'),gap('smooth')-gap('pair'))
    if stem=='slots_bridge':
        assert old is not None and old['seed']==row['seed']
        assert max(value(k)for k in ('trainerr','testerr','gainerr'))<1.e-9
        for key in ('orig_hard','orig_smooth','orig_local','orig_pair','skip','ref','local','implicit'):
            source='integral_'+key if key in ('local','implicit')else key.removeprefix('orig_')
            for col in ('gain','hardgain','auc','accuracy','brier'):
                near(value(col+'_'+key),old[col+'_'+source])
    if stem in ('slots_bridge','slots_transfer'):
        for name in row:
            if name.startswith('diag_'):
                compare=gap('skip')if stem=='slots_bridge'else 0.
                near(value(name),gap(name[5:])-compare,1.e-14)
            if '_vs_' not in name:continue
            left,right=name.split('_vs_')
            metric=next((v for v in ('auc','accuracy','brier','hard')if left.startswith(v+'_')),'gain')
            if metric!='gain':left=left[len(metric)+1:]
            if metric=='hard'and stem=='slots_bridge':metric='hardgain'
            difference(name,metric+'_'+left,metric+'_'+right,-1. if metric=='brier'else 1.)
    if stem=='slots_frozen_learn':
        for name in row:
            if '_vs_'not in name:continue
            left,right=name.removeprefix('other_').split('_vs_')
            tag='alt_'if name.startswith('other_')else'mse_'
            difference(name,tag+right,tag+left)
    if stem=='slots_projection':
        for key,first,second in (('plain','plain','weighted'),('mean','meanlogit','weighted'),
                 ('boundary','approx','weighted'),('physical','analytic11','approx')):
            difference(key+'_difference','mse_'+first,'mse_'+second)
    if stem=='slots_frozen':
        for key,first,second in (('trunc1','trunc1','project1'),('trunc2','trunc2','project2'),
                                 ('mean','mean','project1'),('second','project1','project2')):
            difference(key+'_difference',first,second)

def study(stem):
    reps,seed,di,du,_,required=SPECS[stem]
    design=HELD if stem=='slots_transfer'else DESIGN
    data=groups(stem,design,reps)
    if stem=='pf_certificate':check_ranges(data,stem)
    for i,batch in enumerate(data):
        assert len(batch)==reps
        older=table(f'pf_neural_{i}')if stem=='slots_bridge'else [None]*reps
        for j,row in enumerate(batch):
            assert (int(row['m']),int(row['K']),float(row['c']))==design[i]
            assert int(row['seed'])==seed+di*i+du*j
            assert (int(row['i']),int(row['u']))==(i,j)
            if stem in ('pf_neural','slots_bridge','slots_frozen_learn'):
                assert int(row['n'])==2048 and int(row['ntest'])==1024
            elif stem=='slots_transfer':
                assert int(row['n'])==512 and int(row['nt'])==768
            elif stem=='slots_projection':
                assert int(row['n'])==128 and float(row['check'])<1.e-7
            elif stem=='slots_frozen':
                assert int(row['n'])==64 and float(row['information'])>0.
            elif stem=='pf_certificate':
                expected=((257,32,4),(65,32,4),(33,12,2),(33,12,2),(17,12,2),(17,12,2))
                assert int(row['n'])==128 and tuple(int(row[k])for k in
                    ('count','pool','steps'))==expected[i//3]
            paired_differences(stem,row,older[j])
    def values(i,k):
        return [float(x[k])for x in data[i]]
    estimates=table(stem+'_estimates')
    pairs=set()
    for q in estimates:
        i,k=int(q['i']),q['key']
        assert (i,k)not in pairs
        pairs.add((i,k))
        v=values(i,k)
        assert all(map(isfinite,v))
        interval(q,v)
        a,e=spread(v)
        near(a,q['mean'],1.e-15)
        near(e,q['se'],1.e-15)
        if 'wins'in q:assert sum(x>0. for x in v)==int(q['wins'])
        if 'positive'in q:assert sum(x>0. for x in v)==int(q['positive'])
    tests=table(stem+'_tests')
    assert len(tests)==required,(stem,len(tests),required)
    byfamily=defaultdict(list)
    for q in tests:
        i,k=int(q['i']),q['key']
        v=values(i,k if k!='eq5'else 'gap_physical')
        a,e=spread(v)
        near(a,q['mean'],1.e-15)
        near(e,q['se'],1.e-15)
        if k=='eq5':
            w=values(i,'B_resonant')
            pv=max(pvalue([.05*x+s*y for x,y in zip(w,v)],True)for s in (-1.,1.))
        else:pv=pvalue(v)
        near(pv,q['p'])
        if 'psign'in q:near(psign(v),q['psign'])
        byfamily[q.get('family','main')].append(q)
    for family in byfamily.values():
        for raw,adjusted in (('p','holm'),('psign','holmsign')):
            if raw not in family[0]:continue
            h=0.
            for j,q in enumerate(sorted(family,key=lambda x:float(x[raw]))):
                h=max(h,min(1.,(len(family)-j)*float(q[raw])))
                near(h,q[adjusted],1.e-13)
    if 'psign'in tests[0]:
        totals=table(stem+'_totals')
        assert len(totals)*len(design)==len(tests)
        for q in totals:
            sub=[x for x in byfamily[q['family']]if x['key']==q['key']]
            assert len(sub)==len(design)
            for adj,kind in (('holm',''),('holmsign','sign')):
                z=Counter()
                for x in sub:
                    a=values(int(x['i']),x['key'])
                    d=fsum(a) if not kind else sum((t>0.)-(t<0.)for t in a)
                    z['null'if float(x[adj])>=.05 else('positive'if d>0. else'negative')]+=1
                assert all(int(q[kind+k])==z[k]for k in ('positive','negative','null')),q
    return len(estimates),len(tests)

def bernkl(x,p):
    if p<=0.:return 0. if x<=0. else float('inf')
    if p>=1.:return 0. if x>=1. else float('inf')
    left=0. if x<=0. else x*(log(x)-log(p))
    right=0. if x>=1. else (1.-x)*(log1p(-x)-log1p(-p))
    return left+right

def lower_tail(k,n,x):
    """Log P(Bin(n,x) <= k) using ratios below the mode, without a beta PPF."""
    if k>=n or x<=0.:return 0.
    if x>=1.:return float('-inf')
    u=1.;s=1.
    for j in range(k,0,-1):
        u*=j*(1.-x)/((n-j+1)*x)
        s+=u
        if u<=1.e-15*s:break
    return (log(s)+lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)
              +k*log(x)+(n-k)*log1p(-x))

def decisions():
    """Check downstream limits, recomputed from 32 batch estimates."""
    results=table('pf_decision_summary')
    grid=table('pf_decision_grid')
    assert len(results)==18 and len(grid)==720
    for i,(m,K,c)in enumerate(DESIGN):
        v=table(f'pf_decision_{i}')
        scores=table(f'pf_certificate_{i}')
        q=results[i]
        assert len(v)==len(scores)==32 and int(q['i'])==i
        assert q['rule']==('fine'if c==8.64 else'base')
        for j,(row,source)in enumerate(zip(v,scores)):
            assert int(row['seed'])==3046000000+i*100000+100*j
            assert float(row['check'])<1.e-9
            for key in ('gap','upper'):near(row[key],source['main_'+key])
            near(row['brier_regret'],float(source['main_gap'])/2.)
            for key in ('auc','accuracy','brier'):near(row[key],source[key+'_'+q['rule']])
        for col,k in (('gap','gap_upper'),('upper','info_upper')):
            mean,se=spread([float(t[col])for t in v])
            near(q[k],mean+se*critical(32,36))
        B=float(q['gap_upper'])
        near(q['global_auc_sqrt'],sqrt(8.*B/3.))
        assert 0.<=float(q['global_auc_regret'])<=min(1.,sqrt(8.*B/3.)+2.e-7)
        for key in ('auc','accuracy','brier','transport'):
            group=[t for t in grid if int(t['i'])==i and t['metric']==key]
            assert len(group)==(1 if key=='brier'else 13)
            for j,t in enumerate(group):
                near(t['step'],1. if key=='brier'else .8*c*2.**(j-6)/sqrt(K))
                name=key+'_regret'+(''if key=='brier'else f'_{j}')
                val=[float(row[name])for row in v]
                interval(t,val)
                mu,se=spread(val)
                near(t['critical'],critical(32,720))
                near(t['upper'],mu+critical(32,720)*se)
            best=min(group,key=lambda x:float(x['upper']))
            for col in ('step','upper','mean','se'):near(best[col],q[key+'_regret_'+col])
        near(q['best_auc_upper'],min(float(q[k+'_regret_upper'])for k in ('auc','transport')))
    return len(grid),2*len(results)

def prior_actions():
    """Replay the selection logic of the exploratory analysis on previous samples."""
    old=table('pf_action_results')
    exact=table('pf_action_finite')
    high=table('pf_action_ceiling')
    assert len(old)==len(exact)==1008 and len(high)==36
    for q in old:
        assert int(q['multiplicity'])==6048
        near(q['critical'],critical(32,6048))
        for col in ('coverage','benefit'):
            near(q['better_'+col],float(q[col])-float(q['upper_'+col]))
        basic=('coverage','safe','damage','benefit')
        for col in (*basic,'better_coverage','better_benefit'):
            near(q['lo_'+col],float(q[col])-critical(32,6048)*float(q['se_'+col]))
        good=min(float(q['lo_'+k])for k in basic)>0.
        assert int(q['certified'])==good
        assert int(q['q_dominates'])==(good and float(q['lo_better_coverage'])>0.)
        assert int(q['u_dominates'])==(good and float(q['lo_better_benefit'])>0.)
    p=.05/4104
    for i in range(18):
        raw=table(f'pf_action_count_{i}')
        plans=table(f'pf_action_plan_{i}')
        combined=[q for q in exact if int(q['i'])==i]
        assert len(combined)==len(raw)==len(plans)==56
        for q,item,z in zip(combined,plans,raw):
            for label in ('level','budget','mode','threshold','damp'):assert q[label]==item[label]
            assert int(q['total'])==4104
            near(q['delta'],p)
            n,s,k=(int(z[t])for t in ('n','accepted','mistakes'))
            g=float(z['improvement']);a=float(z['harm']);t=float(z['tmax'])
            assert n==4096 and 0<=k<=s<=n
            near(q['accepted_rate'],s/n)
            near(q['gain'],g/n)
            if s:near(q['error'],k/s);near(q['damage'],a/s)
            if k:near(q['severity'],a/k)
            assert float(q['q_lower'])<=s/n
            if s:assert lower_tail(n-s,n,1.-float(q['q_lower']))<=log(p)+1.e-7
            if k<s:assert lower_tail(k,s,float(q['prob_upper']))<=log(p)+1.e-7
            w=t*(2.+t)
            if w*s and float(q['damage_upper'])/w<float(q['prob_upper'])-1.e-12:
                assert s*bernkl(a/(w*s),float(q['damage_upper'])/w)>=-log(p)-1.e-7
            if t:assert n*bernkl((g/n+w)/(4.*t),(float(q['benefit_lower'])+w)/(4.*t))>=-log(p)-1.e-7
            level=float(item['level'])
            good=(float(q['q_lower'])>0. and float(q['benefit_lower'])>0.
                        and max(float(q['prob_upper']),float(q['damage_upper']))<=level)
            assert int(q['valid'])==good
            bound=next(t for t in high if int(t['i'])==i and float(t['level'])==level)
            for col,name,goal in (('q','coverage','q'),('u','benefit','benefit')):
                upper=float(bound[col+'_high'])
                near(q['full_'+name+'_cap'],upper)
                assert int(q[col+'_dominates'])==(good and float(q[goal+'_lower'])>upper)
    for prefix,rows,flag in (('pf_action_',old,'certified'),('pf_action_finite_',exact,'valid')):
        best=table(prefix+'best')
        assert len(best)==144
        for row in best:
            offered=[z for z in rows if all(z[k]==row[k]for k in ('i','level','mode'))]
            assert len(offered)==7
            goal='benefit' if row['mode']=='benefit' else 'coverage'
            a,b=('lo_'+goal,'lo_benefit')if flag=='certified'else ('benefit_lower'if goal=='benefit'else'q_lower','benefit_lower')
            choice=max(offered,key=lambda z:(int(z[flag]),float(z[a]),float(z[b])))
            assert row==choice
    return 6*len(old),4*len(exact)+2*len(high)

def inspect_action():
    prefix='pf_action_student_'
    rows=table(prefix+'estimates')
    caps=table(prefix+'caps')
    best=table(prefix+'best')
    assert len(caps)==336 and len(rows)==2772 and len(best)==252
    delta=.05/22512
    logp=log(delta)
    def upper_cp(k,n,x):
        if k==n:near(x,1.);return
        assert k/n<=x<=1.
        assert lower_tail(k,n,x)<=logp+1.e-7
        assert lower_tail(k,n,x-2.e-12)>=logp-1.e-7
    def upper_kl(x,n,z):
        x=max(0.,min(x,1.))
        if n==0 or x>=1.:near(z,1.);return
        assert z>=x-1.e-14
        assert n*bernkl(x,z)>=-logp-1.e-7
        if z-2.e-12>x:assert n*bernkl(x,z-2.e-12)<=-logp+1.e-7
    for i in CASES:
        source=table(prefix+f'source_{i}')
        assert len(source)==64
        for j,q in enumerate(source):
            assert int(q['seed'])==3013000000+i*10000+j*10
            assert float(q['replay_error'])<1.e-7
        raw=table(prefix+f'count_{i}')
        part=[t for t in rows if int(t['i'])==i]
        assert len(raw)==len(part)==462
        assert all(all(t[k]==q[k]for k in q)for t,q in zip(part,raw))
    for q in rows:
        assert int(q['total'])==22512
        near(q['delta'],delta)
        n,s,k=(int(q[t])for t in ('n','accepted','mistakes'))
        g=float(q['improvement']);a=float(q['harm']);b=float(q['tmax'])
        assert n==16384 and 0<=k<=s<=n
        w=b*(2.+b)
        z=(g/n+w)/(4.*b)
        near(q['benefit'],g/n)
        near(q['q'],s/n)
        near(q['effective'],(s-k)/n)
        if s:
            near(q['prob'],k/s)
            near(q['damage'],a/s)
        if k:near(q['severity'],a/k)
        v={k:float(q[k])for k in ('ql','qh','rl','rh','el','eh','dl','dh','ul','uh')}
        upper_cp(s,n,v['qh'])
        upper_cp(n-s,n,1.-v['ql'])
        upper_cp(k,s,v['rh'])
        upper_cp(s-k,s,1.-v['rl'])
        upper_kl(z,n,(v['uh']+w)/(4.*b))
        upper_kl(1.-z,n,1.-(v['ul']+w)/(4.*b))
        near(v['el'],v['ql']*(1.-v['rh']))
        near(v['eh'],v['qh']*(1.-v['rl']))
        if not s:
            near(v['dl'],0.)
            near(v['dh'],w)
        elif q['mode']=='endpoint':
            near(a,3*k)
            near(g,s-4*k)
            near(v['dl'],w*v['rl'])
            near(v['dh'],w*v['rh'])
        else:
            upper_kl(1.-a/(w*s),s,1.-v['dl']/w)
            assert v['dh']<=w*v['rh']+1.e-12
            if v['dh']<w*v['rh']-1.e-12:upper_kl(a/(w*s),s,v['dh']/w)
    for q in caps:
        n=int(q['n']);scale=float(q['limit'])
        near(scale,1.+float(q['mult'])*float(q['level'])/3.)
        if float(q['high'])<1.:upper_kl(float(q['mean'])/scale,n,float(q['high'])/scale)
    choices={}
    for q in best:
        i=int(q['i']);L=float(q['level']);key=q['key'];goal=q['goal']
        f=lambda row,k:float(row[k])
        group=[t for t in rows if int(t['i'])==i and t['key']==key]
        assert len(group)==66
        valid=[t for t in group if f(t,'ql')>0. and max(f(t,'rh'),f(t,'dh'))<=L and f(t,'ul')>0.]
        possible=[t for t in group if max(f(t,'rl'),f(t,'dl'))<=L and f(t,'uh')>0.]
        assert len(valid)==int(q['passed']) and len(possible)==int(q['possible'])
        for field in ('q','u'):
            high=min(f(t,'high')for t in caps if int(t['i'])==i and f(t,'level')==L and t['name']==field)
            near(q[field+'_cap'],high)
        for field in ('q','e','u'):
            high=max((f(t,field+'h')for t in possible),default=0.)
            near(q[field+'_possible'],high)
            assert int(q[field+'_above_full'])==(f(q,field+'l')>f(q,('q' if field=='e'else field)+'_cap'))
        if not valid:assert q['mode']=='none'
        else:
            selected=max(valid,key=lambda t:(f(t,goal+'l'),f(t,'ul'),f(t,'ql')))
            assert q['mode']==selected['mode']
            for k in ('threshold','damp','ql','rh','dh','el','ul'):near(q[k],selected[k])
        choices[i,L,key,goal]=q
    for (i,L,key,goal),q in choices.items():
        for field in q:
            if field.startswith('above_'):
                other=choices[i,L,field[6:],goal]
                assert int(q[field])==(float(q[goal+'l'])>float(other[goal+'_possible']))
    return len(rows)*8+len(caps)

def timing():
    """Recompute all saved timing quantiles and check paired record counts."""
    methods=('hard','thermal','sensor','causal','local','implicit','smooth',
             'crn','sensorcrn','pair')
    tests=table('pf_neural_cost_check')
    expected={(i,k)for i in COST_DESIGNS for k in methods}
    assert len(tests)==len(expected)
    for q in tests:
        i=int(q['i']);expected.remove((i,q['key']))
        assert int(q['seed'])==3008920000+10000*i and int(q['n'])==128
        assert max(abs(float(q[k]))for k in ('feature','weight','target'))<1.e-8
    raw=table('pf_neural_cost')
    summary=table('pf_neural_cost_summary')
    pairs=[(n,k) for n in (512,2048) for k in methods]
    pairs.extend((0,k)for k in ('skip','analytic_local','analytic_implicit'))
    expected={(i,n,k)for i in COST_DESIGNS for n,k in pairs}
    assert len(raw)==8*len(expected)and len(summary)==len(expected)
    groups=defaultdict(list)
    fields=('data','fit','total','cpusec','deploy','cpuus')
    for q in raw:
        i=int(q['i']);u=int(q['u']);k=q['key'];n=int(q['n'])
        assert int(q['seed'])==3008920000+10000*i+100*(u+1) and int(q['ntest'])==512
        assert (int(q['m']),int(q['K']),float(q['c']))==DESIGN[i]
        assert all(isfinite(float(q[key]))and float(q[key])>=0. for key in fields)
        near(q['total'],float(q['fit'])+float(q['data']))
        groups[i,n,k].append(q)
    for q in summary:
        i=int(q['i']);n=int(q['n']);k=q['key']
        expected.remove((i,n,k))
        assert (int(q['m']),int(q['K']),float(q['c']))==DESIGN[i]
        rows=groups[i,n,k]
        assert int(q['records'])==8 and sorted(int(t['u'])for t in rows)==list(range(1,9))
        for field in fields:
            q1,mid,q3=quantiles([float(t[field])for t in rows],n=4,method='inclusive')
            near(q[field],mid);near(q[field+'_q1'],q1);near(q[field+'_q3'],q3)
    return len(raw),len(summary),len(tests)

def exports():
    """Check format, stored network shapes and fixed replicate IDs without loading pickle."""
    count=0
    def inspect(name):
        file=RESULTS/('ends_geo_'+name+'.npz')
        with zipfile.ZipFile(file)as z:
            assert len(z.namelist())==len(set(z.namelist()))
            info={}
            for f in z.namelist():
                assert f.endswith('.npy')
                a=z.read(f)
                assert a[:6]==b'\x93NUMPY' and a[6] in (1,2,3)
                h=10 if a[6]==1 else 12
                stop=h+int.from_bytes(a[8:h],'little')
                fields=ast.literal_eval(a[h:stop].decode('latin1'))
                assert 'O'not in fields['descr']
                info[f[:-4]]=fields['shape'],a[stop:],fields['descr']
        return info,file.stat().st_size
    def integer(info,k):
        shape,v,dtype=info[k]
        assert not shape and dtype[1]in ('i','u')
        return int.from_bytes(v,'little' if dtype[0]=='<'else'big',signed=dtype[1]=='i')
    def network(info,prefix,seed,sizes,names='123'):
        nonlocal count
        assert integer(info,prefix+'seed')==seed
        n=0
        for i,name in enumerate(names):
            a,b=sizes[i:i+2]
            for layer,shape,size in (('w',(a,b),a*b),('b',(b,),b)):
                actual,v,dtype=info[prefix+layer+name]
                assert dtype in ('<f4','<f8')and actual==shape
                values=struct.unpack('<'+str(size)+('f'if dtype=='<f4'else'd'),v)
                assert all(map(isfinite,values))and any(values)
                n+=size
        count+=1
        return n
    small={'precision':(52,24,24,7),'joint_smooth':(52,24,24,7),
           'matrix_norm_smooth':(54,24,24,13)}
    original=table('pf_student_check');nodes=table('slots_student_check')
    assert len(original)==18 and len(nodes)==54
    for i,(m,K,c)in enumerate(DESIGN):
        seed=3048000000+100000*i
        info,size=inspect(f'pf_student_{i}')
        assert integer(info,'m')==m and integer(info,'K')==K
        assert network(info,'',seed+4,(37,12,12,26),'iho')==950
        q=original[i]
        assert int(q['bytes'])==size and int(q['seed'])==3009100000+100*i
        assert int(q['i'])==i and int(q['n'])==95
        assert max(abs(float(q[k]))for k in ('repack','antisymmetry','dense'))<1.e-7
        info,size=inspect(f'slots_student_{i}')
        assert integer(info,'m')==m and integer(info,'K')==K
        assert integer(info,'seed')==seed and integer(info,'design')==i
        for j,(name,sizes)in enumerate(small.items()):
            q=nodes[3*i+j]
            assert q['name']==name and int(q['seed'])==3009400000+100*i
            assert int(q['i'])==i and int(q['n'])==95 and int(q['package_bytes'])==size
            assert int(q['network'])==network(info,name+'__',seed+4,sizes)
            assert max(abs(float(q[k]))for k in ('repack','antisymmetry','fold'))<1.e-7
    info,size=inspect('slots_transfer_student')
    assert network(info,'',3012101530,small['precision'])==2047
    return 37,count

def demo():
    """Rerun the complete deployment example without loading a simulator into the network."""
    from common import np,ROOT
    from period_core import draws
    from ends_geo_pf_smooth import labels
    from ends_geo_pf_neural import deploy
    import ends_geo_slots_student as small
    import ends_geo_slots_transfer as transfer
    from ends_geo_pf_rank_prior import bounds
    i=3
    m,K,lam=DESIGN[i]
    tau=lam/K
    physical=draws(64,K,m,seed=3012500000)
    y,mass,target=labels(physical,m,tau,3012500001,sweeps=2,local=True,chunk=64)
    assert np.all(mass==1.)and np.max(abs(target))<=1.+1.e-10
    package=small.load(small.file(i),'joint_smooth')
    shared=transfer.net.load(ROOT/'ends_geo_slots_transfer_student.npz')
    f1=deploy(y,ROOT/f'ends_geo_pf_student_{i}.npz')
    f2=small.deploy(y,package)
    f3=transfer.deploy(y,m,tau,shared)
    assert all(v.shape==(64,)and np.isfinite(v).all() for v in (f1,f2,f3))
    print('demo',bounds(.5,.001),[float(np.linalg.norm(v))for v in (target,f1,f2,f3)])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks require enabled assertions.')
    requested=sys.argv[1:]or ['sources','harmonic','seeds','legacy',*SPECS,
                              'decisions','prior_actions','actions','timing','exports']
    for key in requested:
        if key=='demo':demo()
        elif key in SPECS:print(key,study(key))
        else:
            result={'sources':sources,'harmonic':harmonic,'seeds':seedbook,
                    'legacy':legacy,'decisions':decisions,'prior_actions':prior_actions,
                    'actions':inspect_action,'timing':timing,'exports':exports}[key]()
            print(key,result)
