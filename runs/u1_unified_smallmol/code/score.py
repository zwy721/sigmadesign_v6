"""CPU scoring, frozen development boxes and per-structure Vina journals."""
from safety import (A,Z,REF,R,TMP,CACHE,CACHE71,TRAIN_DB,V6,check,read,write,sha,fixed,
                    roster,db,status)
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,json,hashlib,sys,subprocess,shutil,io,zlib,math
from collections import Counter
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED,Descriptors,Crippen
from rdkit.Contrib.SA_Score import sascorer

S,E=(Path(os.environ[k]) for k in ('S','E'))
VINA=Path(sys.executable).parent.parent.parent/'vina_work/bin'
DEV=CACHE/E.name
ENERGY=['Score','Min','Dock']

def rows(name):
    return list(map(json.loads,(R/name).read_text().splitlines()))

def molecule(ref,root=TMP):
    path=root/ref['path']
    check(path.resolve().is_relative_to(root.resolve()),'molecule path')
    fixed(path,ref['sha256'])
    m=Chem.Mol(path.read_bytes())
    check(m.GetNumConformers()==1 and m.GetConformer().Is3D() and
          np.isfinite(m.GetConformer().GetPositions()).all(),'invalid structure')
    for atom in m.GetAtoms():atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
    Chem.AssignStereochemistry(m,force=True,cleanIt=True)
    m.SetProp('_Name','mol')
    return m

def chemical(m):
    return dict(smiles=Chem.MolToSmiles(m),QED=QED.qed(m),SA=float(sascorer.calculateScore(m)),
                MW=Descriptors.MolWt(m),LogP=Crippen.MolLogP(m))

def key(h,m):
    return hashlib.sha256(json.dumps([h,Chem.MolToMolBlock(m)],separators=(',',':'),
                                ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def pinned():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU scoring only')
    for p,checksum in read('GENERATION_LOCK.json').items():fixed(R/p,checksum)
    fixed(REF/'code/worker71.py','5a226d089b69b34bffe6b5826ca68f194295cd706e7ae2bd46b4e825ed1a54db')
    fixed(S/'code/dock6.py','a71fb01202279c5875f13ab57eff573d0fae50df6f4d9a6990b8a80ae743d2e4')
    fixed(E/'code/vina_worker4.py','840080a70fb40bfe4b8493f4a19ec54b7f9973c2d6c2762ea378861b01351ec8')
    fixed(A/'CONFIG.json','ac8ec79e1352b8d8605f449407a5812337c549aacfd1f1c3462d4a61ea271d0d')
    for n,h in read(A/'CONFIG.json')['scoring']['detected'].items():fixed(VINA/n,h)
    fixed(REF/'TASKS.jsonl','9fa9beee3a43adc7f30ff435ea98b6d45b21f6e485f30980c33b2ece64b163fa')
    fixed(REF/'SCORING.json','0e277ea957c838549640d15b95aba6fd9419812a5a8045b6b02fd93b7bc7f531')
    fixed(Z/'SCORING.json','8478a0ab54d17af95919a93e73677b5e7370a4a8f9dc3336312dfe61504efe26')
    fixed(S/'SCORING.json','1fe50b13dc0a6c087d9d199b327c0374208e0b18cc5d8aa72e5e6da1f1ef0709')

def pockets():
    allowed={r['pocket'] for r in roster()['test_dev']}
    conns=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
    boxes={}
    proteins={}
    for i in range(30):
        root=DEV/'scoring'/f'protein_{i:02}'
        plan=read(root/'score_plan.json')
        h=plan['protein']['input_sha']
        check(h in allowed and h not in boxes,'receptor outside active split')
        for c in conns:
            row=c.execute('select payload from pockets where sha=?',(h,)).fetchone()
            if row:break
        check(row,'protein key')
        pk=torch.load(io.BytesIO(zlib.decompress(row[0])),map_location='cpu',weights_only=True)
        proteins[h]=pk
        g=pk['graph']
        fr=pk['frame']
        x=(g['pos'].double()@fr['axes'].double().T+fr['origin'].double()).float().numpy()
        p=x[((pk['element']>1)&g['mask']&(g['node_entity']==4)).numpy()]
        check(np.maximum(np.float32(24),np.ptp(p,axis=0)+12.).tolist()==plan['size']
              and ((p.max(0)+p.min(0))*.5).tolist()==plan['center'],'world box mismatch')
        fixed(root/'protein.pdb',plan['protein']['prepared_pdb_sha'])
        boxes[h]=dict(index=i,center=plan['center'],size=plan['size'],sha=sha(root/'receptor.pdbqt'))
    check(set(boxes)==allowed and len(boxes)==30,'receptor count')
    return boxes,proteins

def one(folder):
    target=folder/'result.json'
    if not target.exists():
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='',OMP_NUM_THREADS='1',
                 OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        with (folder/'run.log').open('a') as log:
            p=subprocess.run([str(VINA/'python'),'-B',str(REF/'code/worker71.py'),str(folder)],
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

def historical(boxes):
    ref=read(REF/'SCORING.json')
    check(ref['boxes']==boxes and ref['vina']=='1.2.5' and ref['seed']==642014 and ref['min_steps']==200
          and ref['dock_exhaustiveness']==8 and ref['decision_sha']==sha(REF/'TASKS.jsonl'),'historical boxes or Vina configuration')
    # v7-1b explicitly replayed all three development comparators on this one roster.
    mapping={('main','ArmA_D0'):'v6-6a_A3_D0',('combined','ArmA_D0'):'v7-2_Active',
             ('combined','DecoV2_D2'):'v7-1b_Combined'}
    result=[]
    for x in rows(REF/'TASKS.jsonl'):
        pair=x['panel'],x['arm']
        if pair not in mapping:continue
        check(x['pocket'] in boxes,'historical key')
        result.append(dict(arm=mapping[pair],slot=x['slot'],pocket=x['pocket'],seed=x['seed'],
                           success=x['success'],strict=x['strict'],added=x['added'],edited=x['edited'],file=x['full']))
    check(len(result)==270 and sum(r['success'] for r in result if r['arm']=='v6-6a_A3_D0')==76
          and sum(r['success'] for r in result if r['arm']=='v7-2_Active')==79,'historical denominator')
    return result,ref['items']

def main():
    pinned()
    status('SCORING',part='plan')
    boxes,pk=pockets()
    old,archive=historical(boxes)
    work=[]
    for a in rows('DOCKING_ROWS.jsonl'):work.append((a['pocket'],a['file'],TMP))
    for b in rows('TASKS.jsonl'):
        if b['output']['success']:work.append((b['pocket'],b['files']['full'],TMP))
    for base in old:
        if base['success']:work.append((base['pocket'],base['file'],CACHE71))
    scores={}
    look={}
    folders={}
    for h,ref,root in work:
        check(h in boxes,'outside active split')
        tag=ref['sha256']+'_'+h
        if tag in look:continue
        m=molecule(ref,root)
        token=key(h,m)
        look[tag]=token
        if token in scores:continue
        info=scores[token]=dict(chemical(m),source='U1',pocket=h)
        if token in archive and all(archive[token].get(f) is not None for f in ENERGY):
            info.update({f:archive[token][f] for f in ENERGY},source='v7-1b: identical mol block and receptor')
            continue
        check(root==TMP,'missing baseline energy')
        folder=TMP/'scoring'/token
        folder.mkdir(parents=True,exist_ok=True)
        folders[token]=folder
        bx=boxes[h]
        receptor=folder/'receptor.pdbqt'
        if not receptor.exists():
            shutil.copyfile(DEV/'scoring'/f"protein_{bx['index']:02}"/'receptor.pdbqt',receptor)
        fixed(receptor,bx['sha'])
        if not (folder/'mol.sdf').exists():
            with Chem.SDWriter(str(folder/'mol.sdf')) as writer:writer.write(m)
        plan=dict(center=bx['center'],size=bx['size'],items=[dict(tag='mol',heavy=m.GetNumHeavyAtoms())])
        path=folder/'score_plan.json'
        if path.exists():check(read(path)==plan,'score plan drift')
        else:write(path,plan)
    workers=min(12,len(os.sched_getaffinity(0)))
    status('SCORING',part='Vina',n=0,total=len(folders),workers=workers,cached=len(scores)-len(folders))
    pending=folders
    for attempt in range(6):
        errors={}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fs={pool.submit(one,p):token for token,p in pending.items()}
            for i,f in enumerate(as_completed(fs),1):
                token=fs[f]
                try:scores[token].update(f.result())
                except Exception as exc:errors[token]=str(exc)
                if i%10==0 or i==len(fs):
                    status('SCORING',part='Vina',n=len(folders)-len(fs)+i,total=len(folders),attempt=attempt,errors=len(errors))
        if not errors:break
        write(TMP/f'vina_errors_{attempt}.json',errors)
        if attempt==5:raise RuntimeError(next(iter(errors.values())))
        pending={t:folders[t] for t in errors}
        workers=max(1,workers//2)
    check(all(math.isfinite(v[k]) for v in scores.values() for k in ENERGY if v[k] is not None),'nonfinite Vina')
    pinned()
    write('SCORING.json',dict(vina='1.2.5',meeko='0.7.1',cpu=1,seed=642014,min_steps=200,dock_exhaustiveness=8,
          spacing=.375,inputs=len(scores),new=len(folders),decision_sha=sha(R/'GENERATION_LOCK.json'),
          boxes=boxes,ref=look,items=scores))
    status('SCORED',unique=len(scores),new=len(folders))

if __name__=='__main__':main()
