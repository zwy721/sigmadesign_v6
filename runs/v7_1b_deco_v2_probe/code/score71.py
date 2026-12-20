from guard71 import *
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
from rdkit.Chem import Descriptors,Crippen
ENERGY=['Score','Min','Dock']
def decisions():
    d=read('DECISION_LOCK.json')
    require(sha(R/'TASKS.jsonl')==d['tasks'] and sha(R/'best_deco_v2.pt')==d['checkpoint'],'decision lock')
    return [json.loads(x) for x in (R/'TASKS.jsonl').read_text().splitlines()]
def mol(ref,root=BIG):
    p=root/ref['path']
    require(p.resolve().is_relative_to(root.resolve()) and sha(p)==ref['sha256'],'mol hash')
    m=Chem.Mol(p.read_bytes())
    require(m.GetNumConformers()==1 and m.GetConformer().Is3D() and np.isfinite(m.GetConformer().GetPositions()).all(),'invalid structure')
    for atom in m.GetAtoms():atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
    Chem.AssignStereochemistry(m,force=True,cleanIt=True)
    m.SetProp('_Name','mol')
    return m
def token(h,m):return digest(h,Chem.MolToMolBlock(m))
def chemical(m):
    return dict(smiles=Chem.MolToSmiles(m),QED=QED.qed(m),SA=float(sascorer.calculateScore(m)),MW=Descriptors.MolWt(m),LogP=Crippen.MolLogP(m))
def verified_history(targets):
    for root,paths in [(S,['TASKS.jsonl','SCORING.json','SCORE_DETAILS.jsonl.gz']),(Z,['SCORING.json'])]:
        for n in paths:require(sha(root/n)==manifest(root)[n],'historical scoring lock')
    old=read(Z/'SCORING.json')
    require(old['boxes']==targets and old['vina']=='1.2.5' and old['seed']==642014 and old['min_steps']==200 and old['dock_exhaustiveness']==8,'historical settings')
    hist={v['token']:dict({k:v[k] for k in ENERGY},source='v7-2/'+tag) for tag,v in old['items'].items() if 'token' in v and all(v[k] is not None for k in ENERGY)}
    settings=read(S/'SCORING.json')['settings']
    require(settings['version']=='1.2.5' and settings['seed']==642014 and settings['steps']==200 and settings['dock_exhaustiveness']==8,'v6-6a settings')
    jobs=[json.loads(s) for s in (S/'TASKS.jsonl').read_text().splitlines()]
    tasks={(x['arm'],x['slot']):x for x in jobs}
    with gzip.open(S/'SCORE_DETAILS.jsonl.gz','rt') as f:
        for s in f:
            x=json.loads(s)
            if x['arm'] in ('native','Base') or x['status']!='OK':continue
            j=tasks[x['arm'],x['slot']]
            require(j['pocket']==x['pocket'] and x['pocket'] in targets,'receptor key')
            m=mol(j['files'][x['kind']],WORK)
            key=token(x['pocket'],m)
            v={k:x.get(k) for k in ENERGY}
            if key not in hist or (v['Dock'] is not None and hist[key]['Dock'] is None):
                hist[key]=dict(v,source=f"v6-6a/{x['arm']}/{x['slot']}/{x['kind']}")
    return hist
def one(folder):
    dest=folder/'result.json'
    if not dest.exists():
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (folder/'run.log').open('a') as f:
            p=subprocess.run([str(VINA/'python'),'-B',str(R/'code/worker71.py'),str(folder)],env=env,cwd=folder,stdout=f,stderr=subprocess.STDOUT)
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
    if (R/'DONE_2.json').exists():return
    require(not os.environ['CUDA_VISIBLE_DEVICES'] and (R/'DONE_2_gpu.json').is_file(),'CPU scoring dependency')
    state('2','检查 Vina 版本、盒参数与历史评分哈希')
    check_inputs()
    for d,n in [(S,'code/dock6.py'),(E,'code/vina_worker4.py')]:
        require(sha(d/n)==manifest(d)[n],'scoring code')
    for n,h in read(A/'CONFIG.json')['scoring']['detected'].items():require(sha(VINA/n)==h,'Vina installation drift')
    rows=decisions()
    with gzip.open(A/'test_dev.csv.gz','rt') as f:targets=boxes(dict(test_dev=list(csv.DictReader(f))))
    hist=verified_history(targets)
    scores={};tasks={};folders={};counts=Counter()
    for x in rows:
        for kind in ('bare','full'):
            if not x[kind]:continue
            h=x['pocket'];m=mol(x[kind]);key=token(h,m)
            tasks[x[kind]['sha256']+'_'+h]=key
            if key in scores:continue
            meta=chemical(m)
            if key in hist and hist[key]['Dock'] is not None:
                counts['reuse_all']+=1
                scores[key]=dict(**meta,**hist[key])
                continue
            folder=BIG/'scoring'/key;folders[key]=folder
            folder.mkdir(parents=True,exist_ok=True)
            bx=targets[h];base=DEV/'scoring'/f"protein_{bx['index']:02}"
            rec=folder/'receptor.pdbqt'
            if not rec.is_file():shutil.copyfile(base/'receptor.pdbqt',rec)
            require(sha(rec)==bx['sha'],'receptor hash')
            path=folder/'mol.sdf'
            if not path.exists():
                with Chem.SDWriter(str(path)) as w:w.write(m)
            plan=dict(center=bx['center'],size=bx['size'],items=[dict(tag='mol',heavy=m.GetNumHeavyAtoms())])
            source='new'
            if key in hist:
                plan['reuse']={k:hist[key][k] for k in ['Score','Min']}
                counts['reuse_score_min']+=1
                source=hist[key]['source']+' + new Dock'
            else:counts['new_all']+=1
            if (folder/'score_plan.json').exists():require(read(folder/'score_plan.json')==plan,'score inputs changed')
            else:write(folder/'score_plan.json',plan)
            scores[key]=dict(**meta,source=source)
    state('2',f'同盒输入去重为 {len(scores)} 个，需补评 {len(folders)} 个',reuse=counts)
    with ThreadPoolExecutor(max_workers=12) as pool:
        fs={pool.submit(one,folder):k for k,folder in folders.items()}
        for i,f in enumerate(as_completed(fs),1):
            scores[fs[f]].update(f.result())
            if i%10==0:state('2',f'已完成 {i}/{len(folders)} 个新增 Vina 评分')
    require(all(np.isfinite(v[k]) for v in scores.values() for k in ENERGY if v[k] is not None),'nonfinite Vina')
    write('SCORING.json',dict(vina='1.2.5',meeko='0.7.1',cpu=1,seed=642014,min_steps=200,dock_exhaustiveness=8,spacing=.375,inputs=len(scores),reuse=counts,decision_sha=sha(R/'TASKS.jsonl'),boxes=targets,ref=tasks,items=scores))
    require(decisions()==rows,'post-scoring change')
    mark('2','Vina 全量同盒评分完成')
if __name__=='__main__':run(score)
