from pathlib import Path
import json,glob,csv,statistics,shutil,hashlib
root=Path('/workspace')
out=root/'phase6/results/cloud12_baseline'
out.mkdir(parents=True,exist_ok=True)
methods=['Cold-AdamW','Warm225-AdamW','RAdam']
steps=[32,225,675,2250,6750]
files=[]
for p in glob.glob(str(root/'phase6/records/fit/v3_750[12]_*_0.00[13].json')):
 d=json.load(open(p))
 if d.get('method') in methods: files.append(Path(p))
files=sorted(files)
assert len(files)==12, len(files)
rows=[]; feats=[]; groups={}
for p in files:
 d=json.load(open(p)); seed=d['seed']; method=d['method']; lr=float(d['eta_max'])
 vals={int(x['step']):x for x in d['val']}
 for s in steps:
  x=vals[s]; rows.append([seed,method,lr,s,x['ce'],x['acc']]); groups.setdefault((method,lr,s),[]).append(x)
 rr=[]; cc=[]; nn=[]
 for r in d['trajectory']:
  rr += [float(v) for v in (r.get('r_raw') or {}).values()]
  cc += [float(v) for v in (r.get('chi') or {}).values()]
  q=r.get('probe') or {}
  if q.get('nu_tilde') is not None: nn.append(float(q['nu_tilde']))
 feats.append([seed,method,lr,min(rr),max(rr),min(cc),max(cc),min(nn),max(nn)])
with open(out/'summary.csv','w',newline='') as f:
 w=csv.writer(f); w.writerow(['seed','method','lr','step','val_ce','val_acc']); w.writerows(rows)
with open(out/'mean_summary.csv','w',newline='') as f:
 w=csv.writer(f); w.writerow(['method','lr','step','mean_ce','mean_acc'])
 for k,z in sorted(groups.items(),key=lambda q:(q[0][0],q[0][1],q[0][2])):
  w.writerow([k[0],k[1],k[2],statistics.mean(x['ce'] for x in z),statistics.mean(x['acc'] for x in z)])
with open(out/'feature_ranges.csv','w',newline='') as f:
 w=csv.writer(f); w.writerow(['seed','method','lr','r_raw_min','r_raw_max','chi_min','chi_max','nu_tilde_min','nu_tilde_max']); w.writerows(feats)
for p in files: shutil.copy2(p,out/p.name)
for n in ['phase6_12traj_results.tar.gz','phase6_12traj_manifest.txt']:
 if (root/n).exists(): shutil.copy2(root/n,out/n)
sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file()}
(out/'SHA256SUMS.txt').write_text(''.join(f'{v}  {k}\n' for k,v in sha.items()))
final=[(k,z) for k,z in groups.items() if k[2]==6750]
best=min(final,key=lambda q:statistics.mean(x['ce'] for x in q[1]))[0]
(out/'README.md').write_text('# Cloud 12 baseline archive\n\nThis directory contains exactly 12 completed baseline trajectories. It covers seeds 7501 and 7502, learning rates 0.001 and 0.003, and Cold-AdamW, Warm225-AdamW, and RAdam. No ClosedLoop-SC-proto records are included.\n\nsummary.csv contains the five validation milestones per trajectory. mean_summary.csv aggregates the two seeds. feature_ranges.csv records trajectory min/max ranges for r_raw, chi, and probe nu_tilde. SHA256SUMS.txt is generated from the uploaded files.\n\nThe best mean terminal baseline is '+str(best)+' at step 6750.\n')
print('CLOUD12_READY',len(files),out)
