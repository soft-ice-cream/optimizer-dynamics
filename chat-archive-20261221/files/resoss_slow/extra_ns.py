"""Do not reclassify old IDs as fresh instruments. Additional previously unseen sound sources."""
import re,json,tarfile,csv,sys
from audio_data import *
def main():
    old=previous_ids()
    seen_file=DATA/'previous_notes.txt'
    if not seen_file.exists():
        notes=set(r['note'] for r in csv.DictReader((OLD/'by_note.csv').open(encoding='utf8')))
        seen_file.write_text('\n'.join(sorted(notes))+'\n',encoding='utf8')
    seen=set(seen_file.read_text().splitlines())
    assert len(seen)==411
    train_ids=set(read('fit2')['ids'])|set(read('dev2')['ids'])
    dest={}
    excluded=0;count=0
    with tarfile.open(paths('valid')[0],mode='r|gz',bufsize=262144) as tf:
        for file in tf:
            if not file.isfile() or not file.name.endswith('.wav'):continue
            count+=1
            m=re.fullmatch(r'nsynth-valid/audio/([a-z]+_(acoustic|electronic|synthetic)_[0-9]+)-([0-9]+)-[0-9]+\.wav',file.name)
            assert m and file.size<3000000
            inst=m[1];cls=m[2];pitch=int(m[3]);note=Path(file.name).stem
            if not 40<=pitch<=84:continue
            if note in seen:
                excluded+=1;continue
            assert inst not in train_ids
            if cls=='acoustic':
                if inst not in old:continue
                cls='revisited'
            else:assert inst not in old
            raw=tf.extractfile(file).read()
            add(dest,cls,inst,note,pitch,raw,False,PHASES)
    assert count==12678
    result={'already_used_notes':excluded,'dataset':'valid','parts':{}}
    for (grp,k),rows in dest.items():
        inst,notes,start,pitch,arr=map(np.asarray,zip(*rows))
        assert not set(notes)&seen and len(set(notes))==len(notes)
        np.savez_compressed(DATA/f'{grp}{k}.npz',ids=inst,note=notes,start=start,pitch=pitch,z=arr.astype(np.complex64))
        result['parts'][f'{grp}{k}']=dict(notes=len(notes),ids=len(set(inst)))
    (DATA/'extra_manifest.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main()
