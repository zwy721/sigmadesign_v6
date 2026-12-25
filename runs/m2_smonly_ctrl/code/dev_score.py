"""Rescore all matched test_dev poses from sealed molecular files. No official inputs."""
from safety import *
from score import pockets,molecule,chemical,VINA
from rdkit import Chem,DataStructs
from rdkit.Chem import inchi,rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
import itertools,subprocess,numpy as np
from collections import defaultdict
D=TMP/'dev'
BASE=TMP/'seal/dev_scores'
def main():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    lock=read('DEV_GENERATION_LOCK.json')
    fixed(D/'plan.json',lock['plan'])
    fixed(D/'rows.json',lock['rows'])
    fixed(R/'DECISION_LOCK.json',read(D/'plan.json')['lock'])
    for n,h in read(A/'CONFIG.json')['scoring']['detected'].items():fixed(VINA/n,h)
    check(read(TMP/'seal/released.json')['released'],'release')
    bx,_=pockets()
    check(read(REF/'SCORING.json')['boxes']==bx,'frozen boxes')
    root=CACHE/Path(os.environ['E']).name/'scoring'
    boxes={str(x['index']):dict(receptor_sha=x['sha'],size=x['size'],center=x['center']) for x in bx.values()}
    jobs={}
    rr=[]
    train=roster()['train']
    known={x['inchi14'] for x in train}
    scaf={x['scaffold'] for x in train}
    for x in read(D/'rows.json'):
        h=x['pocket']
        i=bx[h]['index']
        r={k:x[k] for k in ['slot','seed','pocket','arm']}
        if 'file' in x:
            f=x['file']
            geo=x['geometry']
            r.update(task='1A',hit=x['hit'],RMSD=x['RMSD'])
        else:
            o=x['output']
            r.update(task=x['panel']+'_'+x['mode']+'_D2',success=int(o['success']),strict=int(o['strict']),
                     edited=int(x['edited']),added=o['added'],failure=o['failure'])
            if not o['success']:
                rr.append(r)
                continue
            f=x['files']['full']
            geo=x['geometry']['full']
        r.update(soft=int(geo['pairs75']>0),E85=geo['E85'],E90=geo['E90'])
        m=molecule(f)
        key=digest([bx[h]['sha'],Chem.MolToMolBlock(m),m.GetConformer().GetPositions().tolist()])
        r.update(key=key,heavy=m.GetNumHeavyAtoms(),world=f['sha256'])
        if key not in jobs:
            d=BASE/f'P{i:03}'
            d.mkdir(exist_ok=True,parents=True)
            rec=d/'receptor.pdbqt'
            if not rec.exists():shutil.copyfile(root/f'protein_{i:02}'/'receptor.pdbqt',rec)
            fixed(rec,bx[h]['sha'])
            t=f'D{len(jobs):05}'
            p=d/(t+'.sdf')
            m.SetProp('_Name',t)
            if not p.exists():
                with Chem.SDWriter(str(p.with_suffix('.part'))) as writer:writer.write(m)
                p.with_suffix('.part').replace(p)
            jobs[key]=dict(source='new',heavy=r['heavy'],id=i,tag=t,sha=sha(p),dock=False)
        if r['task']!='1A':
            jobs[key]['dock']=True
            r.update(chemical(m))
            Chem.RemoveStereochemistry(m)
            r.update(novel=int(inchi.MolToInchiKey(m)[:14] not in known),
                     scaffold=int(hashlib.sha256(MurckoScaffoldSmiles(mol=m,includeChirality=False).encode()).hexdigest() not in scaf))
        rr.append(r)
    plan=dict(jobs=jobs,boxes=boxes,seal=sha(R/'DEV_GENERATION_LOCK.json'),worker_sha=sha(A/'code/vina_worker4.py'))
    p=BASE/'plan.json'
    if p.exists():check(plan==read(p),'score plan drift')
    write(p,plan)
    env=dict(os.environ,DEV_SCORE='1',PLAN_SHA=sha(p),PYTHONPATH='',BIG=str(TMP/'seal'),OFF=str(TMP/'seal/no_reference'))
    subprocess.run([VINA/'python','-Bu',R/'code/seal/vina_cpu.py'],cwd=BASE,env=env,check=True)
    groups=defaultdict(list)
    for r in rr:
        if 'key' in r:
            j=jobs[r['key']]
            d=BASE/("P%03d"%j['id'])
            f=read(d/(j['tag']+'.local.json'))
            check(f['sdf_sha']==j['sha'],'world input')
            if f['status']=='OK':r.update(Score=f['before'][0],Min=f['after'][0])
            else:r['reason']=f['reason']
            if r['task']!='1A':
                dk=read(d/(j['tag']+'.dock.json'))
                if dk['status']=='OK':r.update(Dock=dk['dock'],LE=dk['dock']/r['heavy'])
        groups[r['arm']+'/'+r['task']].append(r)
    keys=['hit','RMSD','success','strict','soft','E85','E90','Score','Min','Dock','QED','SA','heavy','LE','novel','scaffold']
    result={}
    roster0={(x['slot'],x['pocket'],x['seed']) for x in read(D/'plan.json')['jobs']}
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    for name,g in groups.items():
        check(len(g)==90 and {(r['slot'],r['pocket'],r['seed']) for r in g}==roster0,'slot pairing')
        s=result[name]={'n':90}
        for k in keys:
            values=[r[k] for r in g if r.get(k) is not None]
            if values:s.update({k:float(np.mean(values)),'n_'+k:len(values)})
        if 'RMSD' in s:s['median']=float(np.median([r['RMSD'] for r in g]))
        else:
            fps=defaultdict(list)
            for r in g:
                if r['success']:fps[r['pocket']].append(gen.GetFingerprint(Chem.MolFromSmiles(r['smiles'])))
            s['pass3']=len(fps)/30
            s['diversity']=float(np.mean([np.mean([1-DataStructs.TanimotoSimilarity(x,y) for x,y in itertools.combinations(v,2)]) for v in fps.values() if len(v)>1]))
    write('TEST_DEV_SLOTS.jsonl',''.join(json.dumps(r,allow_nan=False)+'\n' for r in rr))
    write('TEST_DEV_SUMMARY.json',dict(groups=result,slots=sha(R/'TEST_DEV_SLOTS.jsonl'),score=read(BASE/'done.json'),
        seeds=[14317,28109,46703],pockets=30,lock=lock,models={k:v[1:] for k,v in read(D/'plan.json')['models'].items()}))
if __name__=='__main__':main()
