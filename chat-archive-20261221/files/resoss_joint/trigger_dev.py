"""Development only. Not used by the independent certificate or test."""
from predict import *
from simulate import draw
from analysis_joint import quant

def scan():
    rows=[]
    for j,stress in enumerate([False,True]):
        data,_=draw(882101+j,4800,stress)
        parts=[]
        for k in range(0,len(data['pos']),128):
            sl=slice(k,k+128)
            b,u=raw(data['a'][sl],data['pre'][sl],data['pos'][sl],['joint273'])
            parts.append((b,u[:,0]))
        b,x=map(np.vstack,zip(*parts))
        e=data['y']-b
        for h in [.40,.55,.65,.75,.85,1.,1.1,1.2,1.3,1.5]:
            d=limited(b,x*(np.maximum.accumulate(abs(x),axis=1)>h))
            a=np.mean(d*d,1)
            r=np.mean(d*e,1)
            ix=a>0
            row=dict(stress=stress,h=h,active=ix.mean(),floor=(r[ix]<=0).mean())
            for g in [.1,.4,.65]:
                loss=g*(g*a-2*r)
                row['wrong_'+str(g)]=(loss[ix]>0).mean()
                row['gain_'+str(g)]=-100*loss.mean()/np.mean(e*e)
            rows.append(row)
            print(stress,h,*[round(float(z),4) for z in list(row.values())[2:]])
    write('trigger_dev',rows)
if __name__=='__main__':scan()
