from gaussian import *
from angle_net import transform
from scipy.stats import rankdata
MODES=['std','linear','nodev','nosensor','fixed','coarse','principal','generic','indep','shared','continuous']
def auc(t,y):
    n=y.sum()
    return (rankdata(t)[y].sum()-n*(n+1)/2)/(n*(len(t)-n))
def develop():
    log=[]
    for j,tag in enumerate(('std','stress')):
        base=30200000+20000*j
        test=[]
        for i in range(16):
            s=base+100*i
            x,m=levels.sample(512,s,bool(j),'raw',None,.06)
            test.append((x,transform(x,m),levels.setup(512,s,bool(j))['shared']))
        for mode in MODES:
            losses=[];truth=[];probs=[]
            filters(mode)
            t=time.perf_counter()
            for x,m,y in test:
                u,c,p=predict_filter(x,mode)
                losses.append(loss(u,m))
                truth.extend(y);probs.extend(p)
            sec=time.perf_counter()-t
            v=np.concatenate(losses)
            z=np.array(probs);a=np.array(truth)
            log.append(dict(case=tag,mode=mode,mse=v.mean(),auc=auc(z,a),brier=np.mean((z-a)**2),time=sec,
               **{'lag'+str(h):v[:,i].mean() for i,h in enumerate(GRID)}))
            print(tag,mode,round(v.mean(),6),round(float(auc(z,a)),4),round(sec,2),flush=True)
        save('filter_dev',log)
if __name__=='__main__':develop()
