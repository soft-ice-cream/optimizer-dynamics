from phase_readout import *
STYLES=('tiny','small','mid','rich')
def bank(x,y,L=1):
    b=np.concatenate([reference(v,L) for v in np.array_split(x,max(1,len(x)//1024))])
    return {k:normal(angular(x,k),y,b) for k in STYLES}
def value(z,w):
    M,g=z
    u=w.reshape(4,-1)
    return 2*inner(g,u)-np.einsum('ti,tij,tj->t',u,M,u)
def run():
    test=[bank(*real(32768,181000000+100000*j,bool(j),'step')) for j in range(2)]
    rows=[]
    print('test done',flush=True)
    for i in range(5):
        for k in (1,5):
            for method in ('band','stochastic'):
                train=bank(*simulate(10240//k,182000000+i*100,k,method))
                for style in STYLES:
                    for reg in (.001,.03,.3,1.,3.,10.):
                        w=solve(*train[style],reg)
                        a,b=[value(t[style],w) for t in test]
                        rows.append(dict(rep=i,L=k,labels=method,style=style,reg=reg,std=a.mean(),stress=b.mean()))
        save('phase_readout_dev',rows)
        print(i,flush=True)
    for method in ('band','stochastic'):
        for style in STYLES:
            for L in [1,5]:
                s=[x for x in rows if x['labels']==method and x['style']==style and x['L']==L]
                a=np.array([[x['std'],x['stress']] for x in s]).reshape(5,-1,2).mean(0)
                print(method,style,L,'drop (1e-3)',np.round(1000*a.T,3).tolist(),flush=True)
if __name__=='__main__':run()
