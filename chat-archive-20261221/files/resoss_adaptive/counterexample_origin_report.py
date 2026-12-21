"""Paired delta-method standard errors across independent Monte Carlo blocks."""
from common import np,save,table

def numeric(name):
    return [{k:float(v)for k,v in r.items()} for r in table(name)]

def lookup(block,key):
    return np.array([r[key]for r in block])

def summarize(block,metrics):
    out={}
    for name,x,y in metrics:
        g=lookup(block,x)
        h=lookup(block,y)
        r=g.mean()/h.mean()
        se=(g-r*h).std(ddof=1)/np.sqrt(len(g))/h.mean()
        out[name]=float(r)
        out[name+'_se']=float(se)
    return out

def spectrum():
    src=numeric('counterexample_origin_mixture')
    rows=[]
    for m in [1,2,3]:
        for c in sorted(set(r['c'] for r in src)):
            def pick(k):
                return [r for r in src if r['c']==c and r['m']==m and r['J']==k]
            b=pick(64)
            assert len(b)==16 and len({q['seed']for q in b})==16
            vals=summarize(b,[('I_ratio','hidden','known'),('loss_low','gap_share','hidden'),
                           ('loss_up','gap_upper','hidden'),('B_A','B','A'),
                           ('tail_low','certified_low','hidden'),('tail_up','certified_high','hidden'),
                           ('binary','share_scaled','share_coeff'),('total','upper_scaled','upper_coeff')])
            delta=vals['I_ratio']-.25
            check=delta/(3.*c*vals['B_A']/40.)
            a=lookup(pick(24),'gap_share')
            u=lookup(b,'gap_share')
            rows.append(dict(m=m,c=c,blocks=len(b),n=1024*len(b),slope=check,
                             J24_J64=a.mean()/u.mean(),**vals))
            if m==3 or c==1.e-8:print('spectrum',rows[-1],flush=True)
    save('counterexample_origin_mixture_summary',rows)

def nonlinear():
    src=numeric('counterexample_origin_nonlinear')
    rows=[]
    for m in [3]:
        for c in sorted(set(r['c']for r in src)):
            for K in [12,48,192,768]:
                b=[r for r in src if r['m']==m and r['c']==c and r['K']==K]
                assert len(b)==24 and len({q['seed']for q in b})==24
                vals=summarize(b,[(k,k,'level')for k in ['true','oracle','boundary','microscopic',
                       'proxy','actual','marginal','lower_known','lower_marginal','slope','div']])
                rows.append(dict(m=m,c=c,K=K,n=64*len(b),blocks=len(b),**vals))
                print('nonlinear',m,c,K,' '.join('%s=%.6g(%.4g)'%(k,vals[k],vals[k+'_se'])
                     for k in ['microscopic','boundary','actual','marginal']),flush=True)
    save('counterexample_origin_nonlinear_summary',rows)

if __name__=='__main__':
    import sys
    spectrum()
    if len(sys.argv)==1:nonlinear()
