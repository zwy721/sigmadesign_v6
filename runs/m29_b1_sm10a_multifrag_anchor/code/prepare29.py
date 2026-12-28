from post import *
locked()
assert not os.environ['CUDA_VISIBLE_DEVICES']
ledger=LIB/'replay_inputs/library_r1/pairs.jsonl.gz'
fixed(ledger,read('INPUT_LOCK.json')[str(ledger)])
with gzip.open(ledger) as f:
    check(read(TMP/'sources.json')=={str(x['pair_id']):x for x in map(json.loads,f)},'CD ledger mismatch')
a=read(M28/'task1a/PROTOCOL.json')
fixed(M28/'.work/A_assets.json',a['sha'])
pins=read(M28/'.work/A_assets.json')
for k in a['ids']:
    for s in range(20):
        src=M27/'.work'/('G1' if s else 'G2')/'inputs'/k/str(s)
        dest=TMP/'G2/inputs'/k/str(s)
        dest.mkdir(parents=True,exist_ok=True)
        spec=pins[f'{k}/{s}']
        fixed(src/'lig.bin',spec[2])
        check(read(src/'meta.json')['input_sha']==spec[3:],'source')
        if s==0:
            for suffix,h in zip(['_ligands.sdf','_protein.pdb'],spec[3:],strict=True):fixed(PB/k/(k+suffix),h)
        for name in ['meta.json','lig.bin','ref.sdf']:
            shutil.copyfile(src/name,dest/name)
            fixed(dest/name,sha(src/name))
        fixed(dest/'ref.sdf',read(dest/'meta.json')['reference'])
    q=TMP/'pdbqt'/k
    q.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(M27/'.work/pdbqt'/k/'receptor.pdbqt',q/'receptor.pdbqt')
    fixed(q/'receptor.pdbqt',pins[k])
b=M28/'task1b'
fixed(b/'BOXES.json',read(b/'SCORING_PROTOCOL.json')['boxes'])
boxes=read(b/'BOXES.json')
for k,info in boxes.items():
    out=TMP/'receptors'/k
    out.mkdir(parents=True,exist_ok=True)
    for name,h in [('protein.pdb',info['protein']),('receptor.pdbqt',info['pdbqt'])]:
        shutil.copyfile(M28/'.work/receptors'/k/name,out/name)
        fixed(out/name,h)
for name in ['BOXES.json','ASSETS.json','SCORING_PROTOCOL.json','DEV90_STANDARD.json','DEV_K7_10_PANEL.json']:
    (R/'task1b').mkdir(exist_ok=True)
    shutil.copyfile(b/name,R/'task1b'/name)
    fixed(R/'task1b'/name,sha(b/name))
print('PREPARED',len(a['ids']),len(boxes),flush=True)

from panels import load_panels
old={(x['panel'],int(x['slot'])):x for x in csv.DictReader((M28/'task1b/SLOTS.csv').open()) if x['arm']=='0'}
idx={(r['panel'],r['slot']):r for group in load_panels() for r in group}
check(len(old)==len(idx)==180 and set(old)==set(idx),'slot mismatch')
for key,r in idx.items():
    check((r['seed'],r['pocket'],len(r['bag']))==(int(old[key]['seed']),old[key]['pocket'],int(old[key]['k'])),'identity')
    for arm in (['0','soft'] if r['panel']=='D2' else ['0']):
        (TMP/'gen'/r['panel']/str(r['slot'])/arm).mkdir(parents=True,exist_ok=True)
subprocess.run([sys.executable,'-Bu','code/receptors29.py'],check=True)
