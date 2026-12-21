"""Independent checks on score-table aggregation, without writing any files.

Use --complete to require all replicates. --csv additionally compares published
outputs to source arrays. --sensitivity adds descriptive primary and sign-test
counts after the official report. Results are printed to stdout.
"""
import csv
import argparse
import math
import json
from collections import Counter,defaultdict
from period_external_audit import ROOT,ALL,CASES,base,read,file,np,verify,require
from scipy.special import betainc,betaincinv

MAIN="smooth_info"
PRIMARY={"local","auc_signed","auc_mixed"}
BASE={"path_info","global_info","analytic","paired","paired_ce"}
LABELS=("signed","mixed","joint","saturated")


def metric(out):
    names=tuple(out["names"])
    require(names==ALL,"model order")
    a=out["null"]
    b=out["alt"]
    c=out["cal"]
    require(a.shape==b.shape==(400,26,4) and c.shape==(399,26,4),"shape")
    threshold=np.partition(c,379,axis=0)[379]
    result={}
    if "risk" in out:
        x,y=-out["risk"].T
        result.update(local=(x+y)/2,signed_gain=x,mixed_gain=y)
    for j,key in enumerate(LABELS):
        auc=[]
        for k in range(len(names)):
            sorted_null=np.sort(a[:,k,j])
            # Count wins and ties directly, instead of pooled average ranks.
            lo=np.searchsorted(sorted_null,b[:,k,j],"left")
            hi=np.searchsorted(sorted_null,b[:,k,j],"right")
            auc.append((hi+lo).sum()/320000.)
        result["auc_"+key]=np.array(auc)
        result["fpr_"+key]=np.count_nonzero(a[:,:,j]>threshold[:,j],axis=0)/400.
        result["power_"+key]=np.count_nonzero(b[:,:,j]>threshold[:,j],axis=0)/400.
    return result


def paired(x):
    require(x.shape==(24,),"replicates")
    mean=math.fsum(x)/24
    sd=math.sqrt(math.fsum((v-mean)**2 for v in x)/23)
    inv=betaincinv(11.5,.5,.05)
    critical=math.sqrt(23.*(1./inv-1.))
    radius=critical*sd/math.sqrt(24.)
    if sd>0.:
        p=betainc(11.5,.5,23./(23.+24.*(mean/sd)**2))
    else:
        p=float(mean==0.)
    w=int(np.sum(x>0));l=int(np.sum(x<0))
    sign=min(1.,math.fsum(math.comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l-1))
    return dict(delta=mean,low=mean-radius,high=mean+radius,sd=sd,p=p,wins=w,losses=l,sign=sign)


def combine(raw):
    delta={};averages={}
    for m in (1,2,3):
        v=[raw[m,u] for u in range(24)]
        for metric_name in v[0]:
            a=np.stack([data[metric_name] for data in v])
            for i,name in enumerate(ALL):
                r=paired(a[:,i])
                averages[m,metric_name,name]=dict(mean=r["delta"],low=r["low"],high=r["high"],sd=r["sd"])
                if name==MAIN:
                    continue
                d=paired(a[:,ALL.index(MAIN)]-a[:,i])
                del d["sd"]
                d["primary"]=int(name in BASE and metric_name in PRIMARY)
                delta[m,metric_name,name]=d
    primary=[z for z in delta.values() if z["primary"]]
    require(len(primary)==45,"primary hypotheses")
    # Holm stepdown as a max over all preceding ranks, independently per item.
    p=np.sort([d["p"] for d in primary])
    for d in primary:
        d["holm"]=min(1.,max((45-i)*q for i,q in enumerate(p) if q<=d["p"]))
    return averages,delta


def inspect_rows(rows,raw,errors,tag):
    seen=set()
    for row in rows:
        m,u,k=int(row["m"]),int(row["u"]),row["name"]
        require((m,u,k) not in seen and int(row["seed"])==base(m,u),(m,u,k,tag))
        seen.add((m,u,k))
        for key,ref in raw[m,u].items():
            verify(float(row[key]),ref[ALL.index(k)],tag+"_metrics",errors)
    require(len(seen)==len(raw)*len(ALL),(tag,"row count"))


def inspect_table(rows,expected,errors,tag,delta=False):
    seen=set()
    for row in rows:
        i=(int(row["m"]),row["metric"],row["other" if delta else "name"])
        require(i not in seen and i in expected,(tag,i))
        seen.add(i)
        for key,v in expected[i].items():
            verify(float(row[key]),v,tag+"_"+key,errors)
        if delta:
            require(row["name"]==MAIN and (bool(expected[i]["primary"])==(row["holm"]!="")),(tag,i))
            if expected[i]["primary"]:
                require((float(row["holm"])<.05)==(expected[i]["holm"]<.05),(tag,i,"decision"))
    require(len(seen)==len(expected),(tag,"missing rows"))


def load_csv(name):
    with (ROOT/("period_"+name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sensitivity(rows):
    """Leave the planned t-test family intact. The sign Holm family is exploratory."""
    primary={k:d for k,d in rows.items() if d["primary"]}
    require(len(primary)==45,"family size")
    q=np.sort([d["sign"] for d in primary.values()])
    out=Counter()
    disagree=[]
    for k,d in primary.items():
        adjusted=min(1.,max((45-i)*s for i,s in enumerate(q) if s<=d["sign"]))
        official=d["holm"]<.05
        out["planned_wins"]+=int(official and d["delta"]>0.)
        out["planned_losses"]+=int(official and d["delta"]<0.)
        out["global_wins"]+=int(official and d["delta"]>0. and k[2]=="global_info")
        out["exploratory_sign_wins"]+=int(adjusted<.05 and d["wins"]>d["losses"])
        if (adjusted<.05)!=official:
            disagree.append([*k,d["wins"],d["sign"],adjusted])
    return dict(out,discordant=disagree)


def check(full=False,published=False,extra=False):
    import period_report
    raw={};rows=[]
    details=Counter()
    errors=defaultdict(float)
    for m,u in CASES:
        if not file("stats",m,u).exists():
            continue
        out=read("stats",m,u)
        raw[m,u]=metric(out)
        rows.extend(period_report.summarize(m,u,out))
        details["physical_repeats"]+=1
        details["physical_records"]+=int(out["records"])
        details["risk_repeats"]+=int("risk" in out)
    inspect_rows(rows,raw,errors,"source")
    if details["risk_repeats"]==len(CASES):
        expected_avg,expected_delta=combine(raw)
        avg,delta=period_report.compare(rows)
        inspect_table(avg,expected_avg,errors,"source_avg")
        inspect_table(delta,expected_delta,errors,"source_tests",True)
        details["means"]=len(avg)
        details["comparisons"]=len(delta)
        details["primary"]=45
        if published:
            inspect_rows(load_csv("seeds"),raw,errors,"csv")
            inspect_table(load_csv("means"),expected_avg,errors,"csv_avg")
            inspect_table(load_csv("comparison"),expected_delta,errors,"csv_tests",True)
    elif full or published:
        raise ValueError(dict(details))
    result={"checked":dict(details),"maxima":dict(errors)}
    if extra:
        require(published,"run --sensitivity only with --csv")
        result["sensitivity"]=sensitivity(expected_delta)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--complete",action="store_true")
    p.add_argument("--csv",action="store_true")
    p.add_argument("--sensitivity",action="store_true")
    opts=p.parse_args()
    print(json.dumps(check(opts.complete,opts.csv,opts.sensitivity),indent=2))
