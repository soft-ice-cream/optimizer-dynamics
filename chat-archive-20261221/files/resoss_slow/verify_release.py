"""Offline checks for the archived scores, frozen files, data splits and CPU inference.
Run without Python's -O flag. No fitting, downloading or scoring of new examples.
"""
import csv, json, re
import numpy as np
from scipy.stats import t
from study import ROOT,OUT,freeze,all_jobs,models,SEEDS,filehash

def table(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def check_links():
    docs=list(ROOT.glob('*.md'))+list(ROOT.glob('*/*.md'))
    n=0
    for doc in docs:
        for href in re.findall(r'\]\(([^()\s]+)\)',doc.read_text('utf8')):
            if href.startswith(('https://','http://','#')):continue
            path=(doc.parent/href.split('#')[0]).resolve()
            assert path.is_relative_to(ROOT) and path.exists(),(doc,href)
            n+=1
    print('Markdown documents and local links:',len(docs),n)

def check_integrity():
    inventory=ROOT/'SHA256SUMS.txt'
    if inventory.exists():
        lines=inventory.read_text('utf8').splitlines()
        for line in lines:
            expected,name=line.split('  ',1)
            p=(ROOT/name).resolve()
            assert p.is_relative_to(ROOT) and filehash(p)==expected,name
        print('Release file hashes:',len(lines))
    for name in ['physics','audio','extra','rotor']:freeze(name,True)
    known={}
    locks=sorted(OUT.glob('lock_*.json'))
    assert len(locks)==8
    for f in locks:
        d=json.loads(f.read_text())
        for k,v in d.get('hashes',d.get('sha256',{})).items():
            assert known.setdefault(k,v)==v,(f,k)
    for key,expected in known.items():
        assert filehash(ROOT/key)==expected,key
    print('Frozen lists, unique files:',len(locks),len(known))

def check_data():
    ids={};notes={}
    prior=set((ROOT/'data'/'previous_ids.txt').read_text('utf8').splitlines())
    old=set((ROOT/'data'/'previous_notes.txt').read_text('utf8').splitlines())
    counts={'fit2':(17485,3872,314),'dev2':(779,779,69),'valid3':(60,60,1),
            'sol2':(2127,2127,14),'revisited2':(2759,2759,25),
            'electronic2':(2323,2323,17),'synthetic2':(897,897,10)}
    for tag,count in counts.items():
        with np.load(ROOT/'data'/(tag+'.npz')) as d:
            ids[tag]=set(d['ids']);notes[tag]=set(d['note'])
            assert d['z'].shape==(count[0],20,2) and np.isfinite(d['z']).all(),tag
            assert (len(d['ids']),len(notes[tag]),len(ids[tag]))==count,tag
    assert ids['revisited2']==prior
    assert not (ids['fit2']&ids['dev2'])
    assert not (prior & (ids['fit2']|ids['dev2']|ids['electronic2']|ids['synthetic2']|ids['valid3']))
    for tag in ['revisited2','electronic2','synthetic2','valid3']:
        assert not (ids[tag] & (ids['fit2']|ids['dev2']))
        assert not (notes[tag] & (old|notes['fit2']|notes['dev2']))
    for j in range(2,5):
        with np.load(ROOT/'data'/f'rotor{j}.npz') as d:
            rec,counts=np.unique(d['note'],return_counts=True)
            assert len(rec)==1200 and (counts<=4).all()
            assert len(set(d['ids']))==24 and np.isfinite(d['z']).all()
            assert np.array_equal(d['strength']>=.05,d['eligible'])
            with np.load(OUT/'scores'/f'rotor{j}_main.npz') as score:
                for k in ('ids','note','sensor','eligible'):assert np.array_equal(d[k],score[k]),(j,k)
    # Exact equality of a simulation record across splits would also duplicate the starting observations.
    seen=set()
    for name,n in [('phys_train',8192),('phys_dev',2048),('phys_test',16384),('phys_stress',8192),
                   ('replica/dev',4096),('replica/test',32768),('replica/stress',16384)]+[
                       ('replica/train'+str(i),8192) for i in range(12)]:
        with np.load(ROOT/'work'/(name+'.npz')) as d:
            z=d['z']
            assert z.shape==(n,20,2) and np.isfinite(z).all(),name
            starts={row.tobytes() for row in z[:,:2,:]}
            assert len(starts)==n and seen.isdisjoint(starts),name
            seen.update(starts)
    print('Split checks passed. Unique simulated starts:',len(seen))

def macro_weights(ids,notes):
    _,i,c=np.unique(notes,return_inverse=True,return_counts=True)
    _,k=np.unique(ids,return_inverse=True)
    # Each recording carries weight 1 within its group, each group carries equal mass.
    w=1./c[i]
    count=np.bincount(k,weights=w)
    return w/count[k]/len(count)

def check_metrics():
    metrics={(r['dataset'],r['method']):r for r in table('metrics')}
    checked=set()
    for block in ['physics','audio','extra','rotor']:
        for tag,case in all_jobs(block):
            label=tag if case in ('main','extra') else tag+'_'+case
            with np.load(OUT/'scores'/f'{tag}_{case}.npz') as d:
                assert list(d['seeds'])==SEEDS
                assert set(models(tag,case))<=set(d['models']),(tag,case)
                w=macro_weights(d['ids'],d['note'])
                assert abs(w.sum()-1)<1e-10
                for m in d['models']:
                    loss=d['loss_'+m]
                    assert np.isfinite(loss).all() and (loss>=0).all()
                    row=metrics[label,m]
                    assert loss.shape==(int(row['seeds']),int(row['rows']),len(d['h'])),(tag,m)
                    mean=loss.mean(axis=0,dtype=float)
                    per=w@mean
                    assert abs(per.mean()-float(row['mse']))<1.e-9,(tag,m)
                    for h,v in zip(d['h'],per):
                        assert abs(v-float(row['h'+str(h)]))<1.e-9,(tag,m,h)
                    checked.add((label,m))
    assert checked==set(metrics)
    print('Recalculated aggregate MSE rows, including every lag:',len(checked))

def check_training():
    count=0
    for group in ('main','large','extended'):
        for row in table('training_'+group+'_summary'):
            key='control_{group}_{tag}_{arch}_{n}.npz'.format(group=group,**row)
            with np.load(OUT/key) as data:
                z=data['loss_'+row['method']].astype(float)
                plain=data['loss_plain'].astype(float)
                assert z.shape==(int(row['reps']),16384 if row['tag']=='test' else 8192)
                assert np.isfinite(z).all() and (z>=0).all()
                assert abs(z.mean()-float(row['mse']))<1.e-10
                assert abs((plain-z).mean()-float(row['gain']))<1.e-10
                assert ((plain-z).mean(1)>0).sum()==int(row['wins'])
                count+=1
    for row in table('replica_summary'):
        with np.load(OUT/('replica_'+row['tag']+'.npz')) as data:
            z=data[row['model']].astype(float)
            orbit=data['orbit_1024'].astype(float)
            assert z.shape==(12,32768 if row['tag']=='test' else 16384)
            assert np.isfinite(z).all() and (z>=0).all()
            delta=z-orbit
            rows,cols=delta.shape
            a=delta.mean(1).var(ddof=1)/rows
            b=delta.mean(0).var(ddof=1)/cols
            df=(a+b)**2/(a*a/(rows-1)+b*b/(cols-1)) if a+b else rows-1
            half=t.isf(.025,df)*np.sqrt(a+b)
            vals=[z.mean(),orbit.mean(),delta.mean(),delta.mean()-half,delta.mean()+half]
            assert np.allclose(vals,[float(row[k]) for k in ('mse','orbit_mse','gain','lo','hi')],rtol=0,atol=1.e-10)
            assert (delta.mean(1)>0).sum()==int(row['wins'])
            count+=1
    print('Recalculated training comparisons and independent replication rows:',count)

def check_inference():
    import torch
    from audio_data import read
    from features import input_arrays,unit
    from inference import predict
    from physics.learn import predict as predict_control,eval_data,label,restore
    from physics.generate import read_phys
    torch.set_num_threads(1)
    n=32
    def sample(data):
        h,x=input_arrays(data)
        y=unit(data['z'][:n,[12,13,15,19],1].astype(complex))
        return h[:n],x[:n],y
    for tag in ['sol2','rotor2']:
        h,x,y=sample(read(tag))
        with np.load(OUT/'scores'/(tag+'_main.npz')) as f:
            for method in ('proj','blend','raw'):
                p=predict(h,x,model=method,seed=273,device='cpu')
                assert p.shape==(n,4)
                np.testing.assert_allclose(abs(p-y)**2,f['loss_'+method][0,:n],atol=5e-5,rtol=1e-5)
    h,x,y=sample(read_phys('test'))
    # These records were scored with CUDA/cuDNN, in batches of 2,048. Test
    # the API and reference implementation on the same device first.
    with np.load(OUT/'control_main_test_affine_256.npz') as f,torch.inference_mode():
        *inputs,target=eval_data('affine','test','cpu')
        for method in ('plain','orbit','cv'):
            p=predict_control(h,x,method=method)
            net=restore(label('affine',256,0,method),'cpu')
            cpu=torch.cat([(net(*[v[i:i+2048] for v in inputs])-target[i:i+2048]).square().sum(-1)
                           for i in range(0,len(target),2048)]).numpy().mean(1)
            np.testing.assert_allclose((abs(p-y)**2).mean(1),cpu[:n],atol=2e-6,rtol=1.e-6)
            delta=cpu.astype(float)-f['loss_'+method][0]
            print('CPU minus CUDA',method,'max abs',abs(delta).max(),'mean',delta.mean())
            assert abs(delta).max()<1.e-3 and abs(delta.mean())<5.e-6
    print('CPU replay passed for 9 archived model/data combinations')

if __name__=='__main__':
    if not __debug__:raise ValueError('Run without Python -O')
    check_integrity()
    check_links()
    check_data()
    check_metrics()
    check_training()
    check_inference()
    print('PASS')
