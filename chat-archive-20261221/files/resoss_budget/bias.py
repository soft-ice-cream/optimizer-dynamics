"""Post-hoc bias floor of the uncorrected low estimator, using independent gradient batches."""
from repeat import *
def meansq(d):
    return (np.sum(d.sum(0)**2)-np.sum(d*d))/(len(d)*(len(d)-1))
def run():
    out=[];all_means={}
    for tr in (0,1):
        plan=getplan(tr)['avg'];alpha=float(plan['alpha'])
        for net in ['old','init','mid','late'] if tr==0 else ['old']:
            select(net)
            data=load('eval_'+net)
            h,l,k=retrieve(data,tr,'avg').mean(1)
            C=float(plan['budget']);cl=float(plan['cl'])
            n=int(plan['nlow']);p=int(plan['npair'])
            base=11400000+100000*tr
            draws=np.array([batch(512,base+100*i,bool(tr),'step','avg',1.) for i in range(16)])
            all_means[net+str(tr)]=draws
            b=meansq(draws)
            leave=np.array([meansq(np.delete(draws,i,axis=0)) for i in range(len(draws))])
            se=np.sqrt((len(draws)-1)*leave.var())
            for f in [1.,.33]:
                q=round(p*f);a=round(n*f);s=round(C*f/cl)
                u=alpha**2*l/a+(h-2*alpha*k+alpha**2*l)/q
                out.append(dict(stress=tr,net=net,multiplier=f,pairs=q,extra=a,only_count=s,
                    bias_squared=b,bias_jackknife_se=se,cheap_variance=l/s,
                    cheap_total=l/s+b,unbiased_total=u,break_even_bias=u-l/s))
            print(out[-1],flush=True)
    np.savez_compressed(OUT/'bias_means.npz',**all_means)
    save('bias',out)
if __name__=='__main__':run()
