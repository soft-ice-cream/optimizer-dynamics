"""Optional paired articulation check using only note names and track-level annotations."""
import zipfile, collections
from audio_data import *
ZIP=CACHE/'vibrato.zip'
def midi(name):
    notes='C C# D D# E F F# G G# A A# B'.split()
    return 12*(int(name[-1])+1)+notes.index(name[:-1])
def wav(raw):
    with wave.open(io.BytesIO(raw),'rb') as w:
        sr=w.getframerate()
        ch=w.getnchannels()
        b=w.getsampwidth()
        z=w.readframes(round(sr*.064)*(N+BASE_START))
        if b==2:data=np.frombuffer(z,dtype='<i2')/32768.
        elif b==3:
            a=np.frombuffer(z,np.uint8).reshape(-1,3).astype(np.int32)
            data=((a[:,0]<<8)+(a[:,1]<<16)+(a[:,2]<<24))/2147483648.
        else:raise ValueError(b)
        return data.reshape(-1,ch).mean(1),sr
def data():
    assert digest(ZIP)=='9df3bb9a3253ad68fc3cdd5283ad7b8a'
    rows=[]
    counts=collections.Counter()
    with zipfile.ZipFile(ZIP) as z:
        files=[a for a in z.namelist() if a.startswith('Vibrato Dataset/')]
        for ann in sorted(a for a in files if a.endswith('.csv') and ('/Carlos_' in a or '/MTG-' in a)):
            src=ann.rsplit('/',1)[0]
            group=src.split('/')[-1]
            def key(name):
                b=Path(name.strip()).stem
                return b.split('__')[0] if '/Carlos_' in ann else b
            recordings=[a for a in files if a.startswith(src+'/') and a.lower().endswith('.wav')]
            lookup={key(a):a for a in recordings}
            assert len(recordings)==len(lookup)
            used=set()
            for line in csv.DictReader(z.read(ann).decode('latin1').splitlines()):
                quality=line['Presence_of_Vibrato'].strip()
                if 'vibrato' not in quality:continue
                note=key(line['File_Name'])
                assert note not in used
                used.add(note)
                name=lookup[note]
                pitch=midi(line['Note'].strip())
                if not 40<=pitch<=84:continue
                values,sr=wav(z.read(name))
                raw,rms2=extract(values,sr,pitch)
                u=frame(raw,rms2,2,BASE_START)
                if u is None:continue
                hz=440*2**((pitch-69)/12)
                u*=np.exp(2j*np.pi*BASE_START*hz*np.array([1,2])*round(sr*.064)/sr)
                rows.append((group,group+'-'+note,BASE_START,pitch,u,quality!='no vibrato',quality,sr))
                counts[group]+=1
            counts[group+'_unannotated']=len(set(lookup)-used)
            counts[group+'_recorded']=len(recordings)
    result=dict(zip(['ids','note','start','pitch','z','vibrato','type','sr'],map(np.asarray,zip(*rows))))
    result['z']=result['z'].astype('complex64')
    np.savez_compressed(WORK/'vibrato2.npz',**result)
    groups=set(result['ids'])
    p={(g,p) for g,p in zip(result['ids'],result['pitch'])}
    for g in sorted(groups):
        counts[g+'_pairs']=sum(1 for a,b in p if a==g and len(set(result['vibrato'][(result['ids']==a)&(result['pitch']==b)]))==2)
    manifest=dict(sha256=digest(ZIP,'sha256'),counts=counts,total=len(rows))
    print(manifest)
    (DATA/'vibrato_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
if __name__=='__main__':data()
