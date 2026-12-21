"""Check decay of the unaveraged conditional moment field in co-rotating axes."""
from gate_curve import *
def evaluate_case(m,K):
    d=Spec(m=m,K=K,tau=.72,nu=.5,heat=.9)
    angles=np.linspace(-2.4,2.4,65)
    z=np.tile([.92+.14j,-.35+.71j],(len(angles),1))
    a=np.tile([.12,-.09],(len(angles),1))
    n=K*S
    e=np.zeros((len(z),K,2,S));c=np.broadcast_to(angles[:,None,None]/(n*d.nu*sqrt(d.h)),(len(z),K,S)).copy()
    y=physical(z,a,e,c,d,False)
    E,V,B=base_state(z,a,d,angles)
    V0,T=micro(z,a,d,angles)
    exact=stack(y['end']*phasor(-angles[:,None]*d.freq))
    assert abs(E-exact).max()<1.e-8 and abs(V0-V).max()<1.e-8
    peak=np.max(y['peak']);assert peak<4.
    vec=pack(E,V,B,T)
    lab=stack(y['end'])
    def osc(u):
        x=u.reshape(len(angles),-1)
        return np.linalg.norm(x-x[len(x)//2],axis=1).max()
    j,w=indices(angles[::4],angles)
    def err(v):
        x=v.reshape(len(angles),-1)
        z=np.einsum('ij,ijd->id',w,x[::4][j])
        return np.linalg.norm(x-z,axis=1).max()
    return dict(m=m,K=K,peak=peak,E=osc(E),V=osc(V),B=osc(B),T=osc(T),
                 packed=osc(vec),lab=osc(lab),error_E=err(E),error_packed=err(vec),error_lab=err(lab))
def run():
    log=[]
    for m in (1,2,3):
        for K in (4,8,16,32,64,128,256,512):
            row=evaluate_case(m,K);log.append(row)
        r=log[-1]
        assert max(r[k]for k in ('E','V','B','T','packed','error_E','error_packed'))<.1
        print(m,*[round(log[-2][k]/r[k],4)if r[k]!=0. else 0. for k in ('E','V','B','T','packed','lab','error_E','error_packed','error_lab')])
    save('curve_limit',log)
if __name__=='__main__':run()
