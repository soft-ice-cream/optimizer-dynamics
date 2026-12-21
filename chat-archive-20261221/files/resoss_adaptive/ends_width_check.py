"""Check the local tangent of the finite radial map beyond the default width."""
from ends_transport import *
def main():
    rows=[]
    for m in (1,2,3):
        for w in (.5,1.,2.):
            for k,(K,la)in enumerate(((12,.03),(12,8.64),(48,1.))):
                s=2708500000+m*10000+int(100*w)+k
                d=draws(256,K,m,s)
                a=prep(d,m,la/K,width=w)
                h=4.e-7
                xp,jp=initial(a,h)
                xn,jn=initial(a,-h)
                v=abs(a['v']+(xp-xn)/(2.*h)).max()
                L=abs(a['div']+(jp-jn)/(2.*h)).max()
                rows.append(dict(m=m,K=K,la=la,width=w,v=v,divergence=L))
                assert max(v,L)<2.e-7,(m,w,K,la,v,L)
    print(max(r['v']for r in rows),max(r['divergence']for r in rows))
    save('ends_width',rows)
if __name__=='__main__':main()
