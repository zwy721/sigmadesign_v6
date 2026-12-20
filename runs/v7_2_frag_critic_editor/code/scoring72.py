from guard72 import *
import io,zlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import defaultdict
import numpy as np
from rdkit import Chem
from rdkit.Chem import QED,inchi
from rdkit.Contrib.SA_Score import sascorer
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
WORK=S/'tmp/work'
DEV=Path(os.environ['DEV_ARCHIVE'])
VINA=Path(sys.executable).parent.parent.parent/'vina_work/bin'
def decisions():
    lock=read('DECISION_LOCK.json')
    require(lock['tasks']==sha(R/'TASKS.jsonl') and lock['thresholds']==sha(R/'CALIBRATED_THRESHOLDS.json'),'decision seal')
    return [json.loads(line) for line in (R/'TASKS.jsonl').read_text().splitlines()]
def mol(row):
    f=row['files']['full'];path=(WORK if f.get('source') else BIG)/f['path']
    require(sha(path)==f['sha256'],'RDKit file hash')
    m=Chem.Mol(path.read_bytes())
    require(m is not None and len(Chem.GetMolFrags(m))==1 and np.isfinite(m.GetConformer().GetPositions()).all(),'invalid full molecule')
    for a in m.GetAtoms():a.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
    Chem.AssignStereochemistry(m,force=True,cleanIt=True)
    return m
def chemical(m,train):
    x=Chem.Mol(m);Chem.RemoveStereochemistry(x)
    ik=inchi.MolToInchiKey(x)[:14]
    sc=MurckoScaffoldSmiles(mol=x,includeChirality=False)
    return dict(smiles=Chem.MolToSmiles(m),QED=float(QED.qed(m)),SA=float(sascorer.calculateScore(m)),inchi14=ik,scaffold=sc,
                novel_mol=int(ik not in train[0]) if ik else None,novel_scaffold=int(hashlib.sha256(sc.encode()).hexdigest() not in train[1]))
def one(folder):
    dest=folder/'result.json'
    if not dest.exists():
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (folder/'run.log').open('a') as f:
            p=subprocess.run([str(VINA/'python'),'-B',str(R/'code/worker72.py'),str(folder)],env=env,cwd=folder,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            last=(folder/'run.log').read_text()[-1200:]
            if 'nonfinite' in last or 'NaN/Inf' in last:raise FloatingPointError(last)
            raise RuntimeError(last)
        record=read(folder/'score.json')
        dock=folder/'dock/mol/result.json'
        d=read(dock) if dock.is_file() else dict(status='NA',reason='ligand not prepared')
        value=dict(score_status=record['status'],score_reason=record.get('reason'),dock_status=d['status'],dock_reason=d.get('reason'),
                   Score=record.get('before',[None])[0],Min=record.get('after',[None])[0],Dock=d.get('best'),
                   hashes={name:sha(folder/name) for name in ['mol.sdf','receptor.pdbqt','score_plan.json','score.json','dock/mol/result.json'] if (folder/name).is_file()})
        write(dest,value)
    q=read(dest)
    for n,checksum in q['hashes'].items():require(sha(folder/n)==checksum,'cached score hash')
    return q
def boxes(rs):
    import torch,reader
    dbs=[reader.connect(V/'runs/crossdocked2020/data/train','official'),reader.connect(D/'runs/v6_1_decoration','additional_pockets')]
    allowed={x['pocket'] for x in rs['test_dev']}
    out={}
    for i in range(30):
        base=DEV/'scoring'/f'protein_{i:02}'
        plan=read(base/'score_plan.json');h=plan['protein']['input_sha']
        require(h in allowed and h not in out,'receptor roster mismatch')
        for db in dbs:
            row=db.execute('select payload from pockets where sha=?',(h,)).fetchone()
            if row:break
        pk=torch.load(io.BytesIO(zlib.decompress(row[0])),map_location='cpu',weights_only=True)
        g=pk['graph'];fr=pk['frame']
        x=(g['pos'].double()@fr['axes'].double().T+fr['origin'].double()).float().numpy()
        p=x[((pk['element']>1)&g['mask']&(g['node_entity']==4)).numpy()]
        require(np.maximum(np.float32(24),np.ptp(p,axis=0)+12.).tolist()==plan['size'] and ((p.max(0)+p.min(0))*.5).tolist()==plan['center'],'world box mismatch')
        rec=base/'receptor.pdbqt'
        other=WORK/'score1'/base.name/'receptor.pdbqt'
        if not other.is_file():other=WORK/'score2'/base.name/'receptor.pdbqt'
        if other.is_file():require(sha(rec)==sha(other),'receptor hash')
        require(sha(base/'protein.pdb')==plan['protein']['prepared_pdb_sha'],'protein PDB digest')
        out[h]=dict(index=i,center=plan['center'],size=plan['size'],sha=sha(rec))
    return out
def score():
    if (R/'DONE_2.json').is_file():return
    require(not os.environ['CUDA_VISIBLE_DEVICES'] and (R/'DONE_2_gpu.json').is_file(),'CPU scoring dependency')
    state('2','已锁定决策，核查世界坐标评分盒、Vina 和 Meeko')
    check_inputs()
    for d,n in [(S,'code/dock6.py'),(E,'code/vina_worker4.py')]:
        require(sha(d/n)==manifest(d)[n],'scoring code')
    for n,h in read(A/'CONFIG.json')['scoring']['detected'].items():require(sha(VINA/n)==h,'Vina installation drift')
    rows=decisions();rs=split();targets=boxes(rs)
    train=[{r[k] for r in rs['train']} for k in ['inchi14','scaffold']]
    items={};ref={};folders={};meta={}
    for x in rows:
        for arm in ['base','edit']:
            if arm=='edit' and not x['accepted']:continue
            row=x[arm];h=x['pocket'];tag=f"{x['slot']}_{arm}"
            if 'full' not in row['files']:
                require(not row['output']['success'],'missing scored molecule')
                items[tag]=dict(score_status='NA',score_reason='no valid full molecule',dock_status='NA',Score=None,Min=None,Dock=None)
                continue
            m=mol(row);m.SetProp('_Name','mol')
            token=digest(h,Chem.MolToMolBlock(m))
            ref[tag]=token
            if token in folders:continue
            folders[token]=folder=BIG/'scoring'/token
            folder.mkdir(parents=True,exist_ok=True)
            bx=targets[h];base=DEV/'scoring'/f"protein_{bx['index']:02}"
            rec=folder/'receptor.pdbqt'
            if not rec.is_file():shutil.copyfile(base/'receptor.pdbqt',rec)
            require(sha(rec)==bx['sha'],'cached PDBQT')
            path=folder/'mol.sdf'
            if not path.exists():
                with Chem.SDWriter(str(path)) as w:w.write(m)
            plan=dict(center=bx['center'],size=bx['size'],items=[dict(tag='mol',heavy=m.GetNumHeavyAtoms())])
            if (folder/'score_plan.json').exists():require(read(folder/'score_plan.json')==plan,'score inputs changed')
            else:write(folder/'score_plan.json',plan)
            meta[token]=chemical(m,train)
    state('2',f'已确认 30 个同盒受体，开始对 {len(folders)} 个不同输入执行 Score、Min 和 Dock')
    values={}
    with ThreadPoolExecutor(max_workers=16) as pool:
        fs={pool.submit(one,folder):k for k,folder in folders.items()}
        for f in as_completed(fs):
            values[fs[f]]=f.result()
            if len(values)%10==0:state('2',f'已完成 {len(values)}/{len(folders)} 项 Vina 评分')
    for tag,key in ref.items():items[tag]=dict(**meta[key],**values[key],token=key)
    write('SCORING.json',dict(vina='1.2.5',meeko='0.7.1',cpu=1,seed=642014,min_steps=200,dock_exhaustiveness=8,spacing=.375,
        scope='all available full molecules, including valid failures. Score, Min and Dock from identical unoptimized ligand. Byte-identical receptor/ligand inputs shared.',
        inputs=len(folders),decision_sha=sha(R/'TASKS.jsonl'),boxes=targets,items=items))
    require(decisions()==rows,'post-scoring change')
    mark('2','同盒同种子 Vina 三项评分已完成')
if __name__=='__main__':run(score)
