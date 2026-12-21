"""Post-protocol instrument check of two exact output-bias covariance identities."""
from crossdyn_plan import *
from crossdyn import directions
import crossdyn_analytic as ca
from crossdyn_base import leg,grid
from scipy.special import softmax

def one(law,u):
    d=load(path(CACHE,law,u))
    data=select(d['train'],N)
    cond=data['conditioning']
    D,G=ca.conditional_basis(cond[:,:2],np.maximum(cond[:,1],cond[:,2]),order=6)
    x,w=grid(64)
    H,V=data['chart'].T
    p=softmax(w+x*(H[:,None]-.5*x*V[:,None]),axis=1)
    Q=ca.polynomials(x,6)[1]
    b=(D@np.linalg.solve(G,(p@Q)[...,None]))[:,:2,0]
    var=[];sample=[]
    for j in range(0,N,256):
        a=draws(256,int(d['seed'])+j//256)
        v=directions(data['obs'][j:j+256],a,law)[...,0]
        h=TAU/(K*S)
        r=np.sqrt(h)*SIGMA_DET/a[5]
        n=K*S
        q=v.sum(1)*S
        if law=='rayleigh':q=0.*q
        var.append(q*q*r*r/(1.+n*r*r))
        sample.append(-r*(a[4]-r*a[8].sum((1,2)))*q/(1.+n*r*r))
    var=np.concatenate(var)
    sample=np.concatenate(sample)
    td=ca.integrated(data,'dynamic');tr=ca.integrated(data,'reduced')
    predicted=b*sample[:,None]
    err=abs(td-tr-predicted).max()
    if err>2.e-9:raise ArithmeticError('Projection identity')
    # The final biases initialize to zero in the residual network, with
    # sensitivity one under 2*tanh(z/2). Base likelihood depends only on Y.
    mean=softmax(data['base'].astype(float),axis=1)@leg(grid(48)[0])
    grad=lambda t:np.sum((mean-t)**2,axis=1)
    rows=[]
    for pivot,x,y,drop in (
        ('clock',td,tr,var*np.sum(b*b,axis=1)),
        ('parameter',ca.target(data,'joint/weak'),ca.integrated(data,'joint'),
         np.sum((ca.target(data,'joint/weak')-ca.integrated(data,'joint'))**2,axis=1))):
        actual=grad(x)-grad(y)
        rows.append(dict(law=law,u=u,pivot=pivot,before=grad(x).mean(),after=grad(y).mean(),
                         predicted=drop.mean(),observed=actual.mean(),gap=(actual-drop).mean(),
                         pointwise=err))
    return rows
def run():
    rows=[];summary=[]
    for law,u in cases(False):rows.extend(one(law,u))
    for law in LAW:
        for key in ('clock','parameter'):
            selected=[v for v in rows if v['law']==law and v['pivot']==key]
            for metric in ('before','after','predicted','observed','gap'):
                x=[u[metric] for u in selected]
                mid,lo,hi=ci(x)
                summary.append(dict(law=law,pivot=key,metric=metric,mean=mid,low=lo,high=hi))
            print(law,key,[(v['metric'],round(float(v['mean']),7)) for v in summary[-5:]],flush=True)
    save('crossdyn_gradient',rows);save('crossdyn_gradient_summary',summary)
    print('max pointwise error',max(u['pointwise'] for u in rows))
if __name__=='__main__':run()
