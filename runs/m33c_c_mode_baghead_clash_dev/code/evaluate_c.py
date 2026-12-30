from inputs_c import *
import time
S=Path(os.environ['S'])
import subprocess,importlib.metadata as meta,multiprocessing as mp,tempfile
from concurrent.futures import ProcessPoolExecutor,as_completed
check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
fixed(H/'code/score.py','7c2ba890723e15ea1c4a7e3e8645bb823ce6f6fcbb49d712fdef3fbedd89b9fd')
import score
from rdkit import Chem
import numpy as np,pandas as pd
from posebusters import PoseBusters
PB=PoseBusters(config='dock')
tests=[]
for mod in PB.config['modules']:
    if mod['function']=='energy_ratio':mod['parameters']['num_threads']=1
    for k in mod['chosen_binary_test_output']:tests.append(mod['rename_outputs'][k].lower().replace(' ','_'))
PB._initialize_modules()
VINA=score.VINA
def pinned_score():
    check(len(tests)==22 and meta.version('posebusters')=='0.6.5' and tests==read(B/'SCORING_PROTOCOL.json')['tests'],'PB')
    fixed(REF/'code/worker71.py','5a226d089b69b34bffe6b5826ca68f194295cd706e7ae2bd46b4e825ed1a54db')
    fixed(S/'code/dock6.py','a71fb01202279c5875f13ab57eff573d0fae50df6f4d9a6990b8a80ae743d2e4')
    fixed(Path(os.environ['E'])/'code/vina_worker4.py','840080a70fb40bfe4b8493f4a19ec54b7f9973c2d6c2762ea378861b01351ec8')
    fixed(A/'CONFIG.json','ac8ec79e1352b8d8605f449407a5812337c549aacfd1f1c3462d4a61ea271d0d')
    for n,h in read(A/'CONFIG.json')['scoring']['detected'].items():fixed(VINA/n,h)
def one(folder):
    target=folder/'result.json'
    if not target.exists():
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='',OMP_NUM_THREADS='1',
                 OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        with (folder/'run.log').open('a') as log:
            p=subprocess.run([str(VINA/'python'),'-B',str(R/'code/vworker.py'),str(folder)],
                              env=env,cwd=folder,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            raise RuntimeError(f'Vina worker {folder.name} exited {p.returncode}: '+(folder/'run.log').read_text()[-1000:])
        sc=read(folder/'score.json')
        dock=folder/'dock/mol/result.json'
        d=read(dock) if dock.exists() else dict(status='NA',reason='ligand not prepared')
        result=dict(score_status=sc['status'],score_reason=sc.get('reason'),dock_status=d['status'],dock_reason=d.get('reason'),
                    Score=sc.get('before',[None])[0],Min=sc.get('after',[None])[0],Dock=d.get('best'),
                    hashes={n:sha(folder/n) for n in ['mol.sdf','receptor.pdbqt','score_plan.json','score.json',
                                                        'dock/mol/result.json'] if (folder/n).exists()})
        write(target,result)
    result=read(target)
    for name,checksum in result['hashes'].items():fixed(folder/name,checksum)
    return result

def evaluate(job):
    import fcntl
    h,ref,path=job
    with (path.parent/(path.name+'.lock')).open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        return measure(job)

def measure(job):
    h,ref,path=job
    box=boxes[h]
    rec=M29/'.work/receptors'/h
    fixed(rec/'receptor.pdbqt',box['pdbqt']);fixed(rec/'protein.pdb',box['protein'])
    fixed(TMP/ref['path'],ref['sha256'])
    if path.exists():
        q=read(path/'pb.json')
        check(q['source']==ref['sha256'] and q['receptor']==box['protein'],'resumed scores')
        fixed(path/'raw.sdf',q['sdf'])
        one(path)
        return
    folder=Path(tempfile.mkdtemp(dir=path.parent,prefix='.job_'))
    raw=Chem.Mol((TMP/ref['path']).read_bytes())
    check(raw.GetNumConformers()==1 and raw.GetNumHeavyAtoms()==raw.GetNumAtoms(),'atoms')
    with Chem.SDWriter(str(folder/'raw.sdf')) as w:w.write(raw)
    df=PB.bust(folder/'raw.sdf',None,rec/'protein.pdb',full_report=True)
    check(len(df)==1 and list(df.columns[:22])==tests,'22 tests')
    values={k:None if pd.isna(df.iloc[0][k]) else int(bool(df.iloc[0][k])) for k in tests}
    m=score.molecule(ref)
    check(np.array_equal(m.GetConformer().GetPositions(),raw.GetConformer().GetPositions()),'unrelaxed')
    with Chem.SDWriter(str(folder/'mol.sdf')) as w:w.write(m)
    shutil.copyfile(rec/'receptor.pdbqt',folder/'receptor.pdbqt')
    write(folder/'score_plan.json',dict(center=box['center'],size=box['size'],items=[dict(tag='mol',heavy=m.GetNumHeavyAtoms())]))
    chem=score.chemical(m)
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
    ach=Chem.Mol(m)
    Chem.RemoveStereochemistry(ach)
    ik=Chem.MolToInchiKey(ach)[:14]
    sc=MurckoScaffoldSmiles(mol=ach,includeChirality=False)
    check(len(ik)==14,'generated InChIKey')
    sc_sha=hashlib.sha256(sc.encode()).hexdigest()
    write(folder/'pb.json',dict(tests=values,SA=chem['SA'],inchi14=ik,scaffold_sha=sc_sha,
        acyclic=int(not sc),heavy=m.GetNumHeavyAtoms(),novel=int(ik not in molecules),
        scaffold_novel=int(sc_sha not in scaffolds),QED=chem['QED'],SA_norm=(10.-chem['SA'])/9.,passed=int(all(values.values())),receptor=box['protein'],
        source=ref['sha256'],sdf=sha(folder/'raw.sdf'),ligand=sha(folder/'mol.sdf')))
    folder.rename(path)
    one(path)

def run():
    global boxes,molecules,scaffolds
    data=panels()
    pinned_score()
    check(read('GATE0.json')['passed'],'gate')
    for p in [B/'BOXES.json',B/'SCORING_PROTOCOL.json']:fixed(p,PINS[p])
    boxes={h:v for h,v in read(B/'BOXES.json').items() if h in {r['pocket'] for r in data}}
    check(len(boxes)==30,'box filter')
    fixed(CACHE71/'sets.json',TRAIN_SHA)
    rows=read(CACHE71/'sets.json')['train']
    molecules={r['inchi14'] for r in rows}
    scaffolds={r['scaffold'] for r in rows}
    check((len(rows),len(molecules),len(scaffolds))==(52925,5116,3987),'training metadata')
    write(TMP/'novelty.json',dict(training_sha256=TRAIN_SHA,rows=len(rows),molecules=len(molecules),
          scaffolds=len(scaffolds),policy='M25 train only, achiral InChIKey14 and SHA256(nonstereo Murcko including empty)'))
    (TMP/'energy').mkdir(exist_ok=True)
    remaining=[(r,a) for r in data for a in range(5)]
    jobs={}
    count=0
    last=time.monotonic()
    n_workers=32
    with ProcessPoolExecutor(n_workers,mp_context=mp.get_context('fork')) as pool:
        while remaining or any(j is not None for j in jobs.values()):
            wait=[]
            for r,a in remaining:
                p=folder(r,a)/'summary.json'
                if not p.exists():
                    wait.append((r,a))
                    continue
                doc=read(p)
                check((doc['arm'],doc['slot'],doc['panel'])==(a,r['slot'],'C'),'join')
                f=doc['row']['files'].get('full')
                if not f:
                    check(not doc['row']['output']['success'] and not doc['world_sha256'],'missing output')
                    continue
                h=r['pocket']
                check(f['sha256']==doc['world_sha256'] and (TMP/f['path']).resolve().is_relative_to(TMP/'slots'),'world file')
                fixed(TMP/f['path'],f['sha256'])
                k=digest([h,f['sha256']])
                if k not in jobs:jobs[k]=pool.submit(evaluate,(h,f,TMP/'energy'/k))
            remaining=wait
            for k,j in jobs.items():
                if j is not None and j.done():
                    j.result()
                    count+=1
                    jobs[k]=None
                    last=time.monotonic()
                    if count%10==0 or count==1:status('PB_VINA',done=count,unique=len(jobs),waiting=len(wait))
            if remaining:check(time.monotonic()-last<1800,'waiting for generation')
            time.sleep(2)
    check(count==len(jobs),'incomplete scoring')
    write(TMP/'scored.json',dict(complete=True,n=count,keys=digest(sorted(jobs)),workers=n_workers))
    status('SCORE_PASS',unique=count)
if __name__=='__main__':run()
