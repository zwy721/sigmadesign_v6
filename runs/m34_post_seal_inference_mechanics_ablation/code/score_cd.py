"""Only committed and hashed CD decisions. No changes to generation."""
from geometry34 import *
import importlib.metadata as meta,subprocess,math
from concurrent.futures import ProcessPoolExecutor
from posebusters import PoseBusters
from rdkit.Chem import QED
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit.Contrib.SA_Score import sascorer
import pandas as pd
pb=PoseBusters(config='dock')
tests=[]
for m in pb.config['modules']:
    if m['function']=='energy_ratio':m['parameters']['num_threads']=1
    tests.extend(m['rename_outputs'][t].lower().replace(' ','_') for t in m['chosen_binary_test_output'])
pb._initialize_modules()
def pbtest(path,protein):
    frame=pb.bust(path,None,protein,full_report=True)
    check(len(frame)==1 and list(frame.columns[:22])==tests,'schema')
    return {t:None if pd.isna(frame.iloc[0][t]) else int(bool(frame.iloc[0][t])) for t in tests}

def measure(i,h,f):
    d=EV/'cd'/f"{i:03}_{f['sha256']}"
    d.mkdir(parents=True,exist_ok=True)
    dst=d/'result.json'
    if dst.exists():return read(dst)
    rec=EXT/f'scoring/P{i:03}'
    b=boxes[str(i)]
    check(h==b['pocket'],'box')
    mol=Chem.Mol((TMP/f['path']).read_bytes())
    raw=d/'raw.sdf'
    with Chem.SDWriter(str(raw)) as w:w.write(mol)
    t=pbtest(raw,rec/'protein.pdb')
    again=None
    if None in t.values():
        from posebusters.modules.energy_ratio import get_energies
        get_energies.cache_clear()
        again=pbtest(raw,rec/'protein.pdb')
    initial=mol.GetConformer().GetPositions()
    for atom in mol.GetAtoms():atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(mol)
    Chem.AssignStereochemistryFrom3D(mol,replaceExistingTags=True)
    Chem.AssignStereochemistry(mol,force=True,cleanIt=True)
    mol.SetProp('_Name','mol')
    check(np.array_equal(initial,mol.GetConformer().GetPositions()),'unrelaxed')
    ac=Chem.Mol(mol)
    Chem.RemoveStereochemistry(ac)
    ik=Chem.MolToInchiKey(ac)[:14]
    sc=hashlib.sha256(MurckoScaffoldSmiles(mol=ac,includeChirality=False).encode()).hexdigest()
    check(len(ik)==14,'inchi')
    sa=float(sascorer.calculateScore(mol))
    e=dict(reason='NA24',score=None,min=None,dock=None)
    if i!=24:
        if not (d/'energy.json').exists():
            with Chem.SDWriter(str(d/'mol.sdf')) as w:w.write(mol)
            shutil.copyfile(rec/'receptor.pdbqt',d/'receptor.pdbqt')
            fixed(d/'receptor.pdbqt',b['receptor_sha'])
            write(d/'plan.json',dict(b,heavy=mol.GetNumHeavyAtoms()))
            with (d/'vina.log').open('a') as log:
                subprocess.run([BIN/'python','-B',R/'code/vina34.py',d],cwd=d,env=dict(os.environ,PYTHONPATH=''),stdout=log,stderr=log,check=True)
        e=read(d/'energy.json')
    row=dict(world=f['sha256'],tests=t,repeat=again,missing='|'.join(k for k,v in t.items() if v is None),
        PB22=int(all(x==1 for x in t.values())),QED=float(QED.qed(mol)),SA=sa,SA_norm=(10-sa)/9,heavy=mol.GetNumHeavyAtoms(),
        molecule_novel=int(ik not in known),scaffold_novel=int(sc not in scaffolds),**e)
    write(dst,row)
    return row
def job(i):
    lock=read(BL/'queue/cd'/f'{i}.json')
    r=lock['job']
    path=CD/'slots'/r['panel']/str(r['slot'])/'summary.json'
    fixed(path,lock['output'])
    x=read(path)
    check(x['job']==r,'job')
    row=x['row']
    geom=inspect_world(r,x)
    score=None
    if row['output']['success']:
        f=row['files']['full']
        check(f['sha256']==x['world'],'world')
        d=EV/'cd'/f"{r['id']:03}_{x['world']}.lock"
        with d.open('a') as l:
            fcntl.flock(l,fcntl.LOCK_EX)
            score=measure(r['id'],r['pocket'],f)
    write(EV/'cdslots'/f'{i}.json',dict(geometry=geom,score=score,seal=lock['output']))
def main():
    global boxes,known,scaffolds
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and meta.version('posebusters')=='0.6.5','CPU')
    check(tests==read(manifest(M,'PB22_AUDIT.json'))['tests'],'checks')
    boxes=read(OLD/'boxes.json')
    check(digest(boxes)==read(manifest(M,'CONFIG.json'))['boxes_sha'],'boxes')
    q=read(manifest(Q,'VINA_INPUTS.json'))['boxes']
    for i in range(100):
        rec=EXT/f'scoring/P{i:03}'
        fixed(rec/'protein.pdb',q[str(i)]['protein']['prepared_pdb_sha'])
        if i!=24:fixed(rec/'receptor.pdbqt',boxes[str(i)]['receptor_sha'])
        else:check(boxes[str(i)]['receptor_sha'] is None,'NA24')
    for k,v in read(manifest(M,'SCORING.json'))['tool_sha'].items():fixed(BIN/k,v)
    known=set()
    scaffolds=set()
    for n in ['train.csv.gz','geom_train_tokens.csv.gz']:
        with gzip.open(manifest(A,n),'rt') as f:
            for r in csv.DictReader(f):
                known.add(r['inchi14'])
                scaffolds.add(r['scaffold'])
    check((len(known),len(scaffolds))==(142890,49507),'train union')
    (EV/'cd').mkdir(exist_ok=True)
    todo=set(range(2000));active=set()
    with ProcessPoolExecutor(32) as pool:
        while todo or active:
            for i in sorted(todo):
                if len(active)>=150:break
                if (BL/'queue/cd'/f'{i}.json').exists():
                    todo.remove(i)
                    active.add(pool.submit(job,i))
            for f in list(active):
                if f.done():
                    f.result()
                    active.remove(f)
            time.sleep(3)
    write(EV/'cd_done.json',dict(rows=2000,time=time.time()))
if __name__=='__main__':main()
