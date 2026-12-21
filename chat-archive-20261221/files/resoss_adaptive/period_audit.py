"""Dense independent reference for the period-wise unbiased correction and raw path derivative."""
from period_core import *
def dense(data,m,tau=TAU):
    q,p,F,gamma,det,nu,sigma,eta,clk,err=[x[0].copy()for x in data]
    K=eta.shape[0]
    eps=tau/K;h=eps/S
    a=np.exp(-2*gamma*h);b=np.sqrt(F*(-np.expm1(-4*gamma*h)))
    y=[];HH=DD=AA=UU=BB=VV=CC=ZZ=XX=diag=d2=0.
    B=quadrature(m)
    aux=[]
    for k in range(K):
        angle=2*np.pi*np.array([1,m])[:,None]/S+h*det[:,None]+np.sqrt(h)*nu[:,None]*clk[k]
        c,s=np.cos(angle),np.sin(angle)
        # Simulate deterministic trajectory and all 32 unit impulses at once.
        x=np.zeros((2,S+1));v=np.zeros_like(x)
        x[:,0]=q;v[:,0]=p
        coord=[]
        for j in range(S):
            coord.append(x.copy())
            v=v*a[:,None]
            v[:,j+1]+=b
            x,v=c[:,j,None]*x+s[:,j,None]*v,c[:,j,None]*v-s[:,j,None]*x
        G=np.stack(coord,1)
        z=np.column_stack([np.ones(2),eta[k]])
        raw=(G@z[...,None])[...,0]
        y.append((B@raw[...,None])[...,0]+sigma[:,None]*err[k])
        q=(x*z).sum(1);p=(v*z).sum(1)
        end=np.stack([x,v],1)[:,:,1:]
        obs=B@G[:,:,1:]
        M=np.concatenate([end,obs],1)
        cov=M@M.transpose(0,2,1)
        cov[:,2:,2:]+=np.eye(2)*sigma[:,None,None]**2
        w=(M@eta[k,...,None])[...,0]
        w[:,2:]+=sigma[:,None]*err[k]
        scale=np.broadcast_to((-a*h/b)[:,None],(2,S)).copy()
        if not k:scale[:,0]*=.5
        def field(src):
            j,l=src
            return scale*np.stack([m*j**(m-1)*l,j**m])
        d=field(raw);ref=field(G[:,:,0])
        H=(d*eta[k]).sum();D=(d*d).sum()
        A=(ref*eta[k]).sum();U=(ref*ref).sum()
        def project_ref(dim):
            R=M[:,:dim,:];Rt=R.transpose(0,2,1)
            inv=np.linalg.inv(cov[:,:dim,:dim])
            z=(Rt@inv@w[:,:dim,None])[...,0]
            C=np.eye(S)-Rt@inv@R
            return z,C,(ref*z).sum(),U-(ref[:,None,:]@C@ref[...,None]).sum()
        _,_,U1,V1=project_ref(2)
        mu,C,U2,V2=project_ref(4)
        average=G[:,:,0]+(G[:,:,1:]@mu[...,None])[...,0]
        joint=G[:,:,1:]@C
        vr=np.sum(joint*G[:,:,1:],axis=2)
        cov_xi=np.diagonal(joint,axis1=1,axis2=2)
        assert vr.min()>-1e-10
        # 4-node Gauss-Hermite directly averages each scalar polynomial
        # after analytic one-dimensional conditioning of the innovation.
        z,r=np.polynomial.hermite_e.hermegauss(4)
        x=average[0,:,None]+np.sqrt(np.maximum(0.,vr[0]))[:,None]*z
        slope=np.divide(cov_xi[0],np.sqrt(np.maximum(0.,vr[0])),out=np.zeros(S),where=vr[0]>1.e-15)
        ex=mu[0,:,None]+slope[:,None]*z
        ek=np.sum((scale[0,:,None]*m*average[1,:,None]*x**(m-1)*ex+
                    scale[1,:,None]*x**m*mu[1,:,None])*r)/np.sqrt(2*np.pi)
        HH+=H;DD+=D;AA+=A;UU+=U;BB+=U1;VV+=V1;CC+=U2;ZZ+=V2;XX+=ek
        diag+=H*H-D-ek*ek
        d2+=H*H-D-ek*ek-A*A+U+U2*U2-V2
    R=HH**2-DD-AA**2+UU
    st=np.array([[HH,HH*HH-DD],[HH-AA+BB,R+BB**2-VV],[HH-AA+CC,R+CC**2-ZZ],
           [XX,XX**2+diag],[XX,XX**2+d2],[CC,CC**2-ZZ]])
    y=np.stack(y)
    return y[...,0]+1j*y[...,1],st,np.array([DD,AA,UU,BB,VV,CC,ZZ])
def check():
    errors=[];zero=[]
    for m in (1,2,3):
        for K in (3,12,41):
            seed=1411000000+100*m+K
            d=draws(8,K,m,seed)
            y,st,u=physical(d,m)
            av,h,D=averaged(d,m)
            step=2.e-5
            pos=physical(d,m,theta=step)[0]
            neg=physical(d,m,theta=-step)[0]
            du=(pos-neg)/(2*step)
            sig=d[6][:,None]
            sens=np.sum((du.real*d[-1][...,0]+du.imag*d[-1][...,1])/sig,axis=(1,2))
            e=dict(m=m,K=K,sensor=abs(sens-st[:,6,0]).max(),y=0.,label=0.,aux=0.)
            for j in range(len(y)):
                a,b,c=dense(tuple(q[j:j+1] for q in d),m)
                e['y']=max(e['y'],abs(a-y[j]).max())
                e['label']=max(e['label'],abs(b-st[j,[0,2,3,4,5,7]]).max())
                e['aux']=max(e['aux'],abs(c-u[j,[0,2,3,4,5,6,7]]).max())
            errors.append(e)
            assert max(e['y'],e['label'],e['aux'])<1.e-7 and e['sensor']<1.e-5
            assert (u[:,10]>-1.e-7).all() and (u[:,7]>=u[:,5]-1.e-7).all()
            zero.append(np.max(abs(y-physical(d,m,theta=0.)[0])))
    print('worst',{k:max(e[k]for e in errors)for k in ('y','sensor','label','aux')},max(zero))
    assert max(zero)==0.
    record('period_check',dict(dense=errors,zero=zero))
def symmetry():
    rows=[]
    for m in (1,2,3):
        d=draws(64,12,m,1411010000+100*m)
        a,s,u=physical(d,m)
        z,p,_=averaged(d,m)
        for j in range(2):
            other=tuple(x.copy() for x in d)
            for t in (0,1):other[t][:,j]*=-1
            other[7][:,:,j,:]*=-1;other[9][:,:,j,:]*=-1
            b,r,v=physical(other,m)
            w,q,_=averaged(other,m)
            flip=-1 if j==1 else (-1)**m
            err=dict(observed=abs(a[:,:,j]+b[:,:,j]).max(),other=abs(a[:,:,1-j]-b[:,:,1-j]).max(),
                     score=abs(s[:,:,0]-flip*r[:,:,0]).max(),curve=np.nanmax(abs(s[:,:,1]-r[:,:,1])),
                     average=abs(z[:,:,j]+w[:,:,j]).max(),label=abs(p[:,0]-flip*q[:,0]).max(),
                     quadratic=abs(p[:,1]-q[:,1]).max())
            assert max(err.values())<1.e-9
            rows.append(dict(m=m,channel=j,**err))
    save('period_flip',rows)
if __name__=='__main__':check();symmetry()
