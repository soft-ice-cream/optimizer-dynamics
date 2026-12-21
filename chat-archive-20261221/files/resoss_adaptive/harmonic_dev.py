from harmonic_net import *
def run():
    results=[]
    for eps in (.06,.015):
        x,raw,t=make(65536,102000000,eps)
        p=world(65536,102100000,eps,on=True)[1]
        test=[measured(32768,102200000+100000*j,eps,j>=2,bool(j%2)) for j in range(4)]
        out=[handcrafted(q) for q in test]
        def report(key):
            row={'eps':eps,'method':key}
            for env,Y in zip(['base','on','stress0','stress'],out):
                w=Y[key]
                row[env]=w.real.mean()/np.sqrt((abs(w)**2).mean()*.5)
                row['sd_'+env]=w.real.std()/np.sqrt((abs(w)**2).mean()*.5)
            print(eps,key,*[round(float(row[k]),4) for k in ('base','on','stress0','stress')],flush=True)
            results.append(row)
        for key in out[0]:report(key)
        for kind in ('phase','both'):
            for label,a,b in [('smooth',x,t),('raw',x,raw),('positive',p,None)]:
                k=kind+'_'+label
                mod=train(a,b,102900000,kind=kind)
                for w,Y in zip(test,out):Y[k]=predict(w,mod)
                report(k)
        save('harmonic_dev',results)
if __name__=='__main__':run()
