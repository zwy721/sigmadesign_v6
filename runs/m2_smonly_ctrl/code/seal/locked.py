"""Readers for generated outputs. No execution or import of historical evaluators."""
from safety import *
from protocol import ARMS,SEEDS,proteins,box_check
import csv,math
from collections import Counter,defaultdict
HIST={'Base':'v6-5','A3/ArmA_D0':'v6-6b','Active/ArmA_D0':'v7-2b','Active/DecoV2_D2':'v7-final'}
ENERGY=['score','min','dock']
METRICS=['success','strict','pass3','pass10','strict10','clash75','E85','E90','min_protein_A',
         *ENERGY,'QED','SA','molecule_novel','scaffold_novel','within_macro']
BASE=TMP/'scoring'
VINA=Path(os.environ['PY']).parent.parent.parent/'vina_work/bin'
def csvout(p,rows):
    p=R/p
    tmp=p.with_name(p.name+'.part')
    keys=dict.fromkeys(k for r in rows for k in r)
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)
def sealed():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and not PANEL and not (R/'STOP.json').exists(),'CPU gate')
    receipt=read(TMP/'released.json')
    check(receipt['released'],'unreleased')
    fixed(R/'GENERATION_LOCK.json',receipt['lock'])
    lock=read('GENERATION_LOCK.json')
    for panel,details in lock['workers'].items():
        check(sum(details['counts'].values())==1000 and details['loads']==[MODEL.name],'worker coverage')
        check(panel=='B' or 'R1' in details['hooks'],'C cannot read B')
    fixed(R/'AUDIT.json',read('VERIFY.json')['protocol_audit'])
    BASEFILES.update({SOURCE/k for k in ('SLOTS.csv','SUMMARY.json','AUDIT.json','SCORING.json')})
    check(len(lock['slots'])==4000 and lock['checkpoint']==MODEL_SHA,'generation lock')
    fixed(R/'VERIFY.json',lock['gate'])
    fixed(R/'SEAL_CONFIG.json',lock['config'])
    for k,v in lock['code'].items():fixed(R/'code/seal'/k,v)
    check(read('VERIFY.json')['passed'],'gate')
    # These contain only generated baseline rows and aggregate statistics.
    BASEFILES.update({F/k for k in ('SCORES.csv','SCORING.json','SUMMARY.json')})
    ROOTS[A]='06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144'
    return lock
def historical():
    path=checked(F,'SCORES.csv')
    fixed(path,read(checked(F,'SCORING.json'))['file'])
    data=defaultdict(list)
    with path.open() as f:
        for x in csv.DictReader(f):
            v=x['arm']
            if v not in HIST:continue
            a=HIST[v]
            s=int(x['slot'])
            check(s==len(data[a]) and int(x['id'])==s//10 and int(x['seed'])==SEEDS[s%10],'historical row')
            r=dict(arm=a,id=s//10,slot=s,seed=int(x['seed']),edited=int(x['edited']),failure=x['failure'],
                   smiles_2d=x['smiles_2d'],exact_sha=x['exact_sha'],key=x['key'],original_arm=v)
            for k in ['success','strict','added','pairs75','extra_pairs',*METRICS[5:-1]]:
                r[k]=float(x[k]) if x[k] else None
                check(r[k] is None or math.isfinite(r[k]),'nonfinite baseline')
            r['heavy']=int(float(x['heavy'])) if x['heavy'] else None
            data[a].append(r)
    check(list(sorted(len(data[k]) for k in HIST.values()))==[1000]*4,'missing historical method')
    return data
def rows(lock):
    for rec in lock['slots']:
        arm,s=rec['arm'],rec['slot']
        panel,_,mode,_=arm.split('_')
        folder=TMP/panel/f'{s:04}'
        p=folder/(mode+'.json')
        fixed(p,rec['decision_sha'])
        doc=read(p)
        check(doc['slot']==s and doc['seed']==SEEDS[s%10] and doc['panel']==panel and doc['mode']==mode,'paired identity')
        if panel=='C':fixed(folder/'proposal.json',rec['proposal_sha'])
        for d,x in doc['results'].items():
            if x['output']['success']:
                f=x['files']['full']
                check(rec[d]['world_sha256']==f['sha256'],'world seal')
                fixed(TMP/f['path'],f['sha256'])
        yield rec,doc
def molecule(f):
    import numpy as np
    from rdkit import Chem
    p=TMP/f['path']
    check(p.resolve().is_relative_to(TMP) and p.suffix=='.rdmol','molecule path')
    fixed(p,f['sha256'])
    m=Chem.Mol(p.read_bytes())
    check(m.GetNumConformers()==1 and m.GetConformer().Is3D() and m.GetNumHeavyAtoms()==m.GetNumAtoms()
          and np.isfinite(m.GetConformer().GetPositions()).all(),'invalid 3D output')
    for a in m.GetAtoms():a.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
    Chem.AssignStereochemistry(m,force=True,cleanIt=True)
    m.SetProp('_Name','mol')
    return m
def identity(i,h,m):
    from rdkit import Chem
    # Reproduce v6-6b's unrounded key as an additional historical reuse condition.
    a=[(tuple(x),t.GetAtomicNum(),t.GetFormalCharge(),t.GetIsotope())
       for x,t in zip(m.GetConformer().GetPositions().tolist(),m.GetAtoms())]
    check(len(set(a))==len(a),'coincident atoms')
    idx={x:j for j,x in enumerate(sorted(a))}
    bonds=sorted((sorted([idx[a[b.GetBeginAtomIdx()]],idx[a[b.GetEndAtomIdx()]]]),str(b.GetBondType())) for b in m.GetBonds())
    exact=digest([i,Chem.MolToSmiles(m,isomericSmiles=True,canonical=True),sorted(a),bonds])
    block=Chem.MolToMolBlock(m)
    box=read(TMP/'boxes.json')[str(i)]
    check(box['pocket']==h,'pocket mapping')
    return digest([box['receptor_sha'],[block,m.GetConformer().GetPositions().tolist()]]),exact
def receptors():
    pk=proteins()
    boxes=box_check(pk)
    check(boxes==read(TMP/'boxes.json') and digest(boxes)==read('SEAL_CONFIG.json')['boxes_sha'],'box drift')
    return boxes,pk
