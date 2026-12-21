"""Compare the actual matrix-free operator with independent dense spectra."""
from boundary import *
def main():
    rng=np.random.default_rng(777000)
    errors=[]
    for p in (2,3,5,7):
        for rep in range(3):
            q=rng.normal(size=(13,3,p))
            q*=np.exp(rng.normal(size=(13,1,1))*.3)
            h=q.transpose(0,2,1)@q
            H=h.mean(0)
            l,u=np.linalg.eigh(H)
            D=h-H
            b=(1,4,16)[rep]
            model=Model(l,q@u,b,torch.float64,'cpu')
            I=np.eye(p);K=np.kron(H,H)
            R=np.kron(H,I)+np.kron(I,H)
            d,V=np.linalg.eigh(R)
            root=V@np.diag(d**(-.5))@V.T
            S=np.mean([np.kron(t,t)for t in D],axis=0)/b
            comm=np.kron(I,H)-np.kron(H,I)
            last=0
            for beta in (0.,.5,.9,.98):
                exact=np.linalg.eigvalsh(root@(S+(1-beta)/(1+beta)*K-beta/(1-beta**2)*comm@comm)@root)[-1]
                z,res,it,_=model.solve(beta,tol=2e-10,steps=350)
                eta=(1-beta)/z
                assert 1/z>last
                last=1/z
                G=np.block([[(1+beta)*I-eta*H,-beta*I],[I,np.zeros_like(I)]])
                A=np.kron(G,G)
                for t in D:
                    tmp=np.zeros_like(G);tmp[:p,:p]=-eta*t
                    A+=np.kron(tmp,tmp)/(len(h)*b)
                rho=max(abs(np.linalg.eigvals(A)))
                errors.append((abs(z/exact-1),abs(rho-1),res))
    print(len(errors),'max:',np.max(errors,0))
    assert np.max(errors,0)[:2].max()<1.e-7
if __name__=='__main__':main()
