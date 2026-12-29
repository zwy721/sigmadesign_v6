from locked import *
import numpy as np
from rdkit import Chem
def casepack(lock):
    # No energy data are inputs to this function.
    cfg=read('CONFIG.json')
    by_slot=defaultdict(dict)
    for rec in lock['slots']:
        if rec['D2']['success']:by_slot[rec['slot']][rec['arm']]=rec
    a,b=[set(cfg['panels'][n]) for n in ('missing23','strict')]
    groups=[set(range(100))-a-b,a-b,b-a]
    result=[]
    for name,ids in zip(('ordinary','missing23','strict'),groups):
        candidates=[s for s in range(1000) if s//10 in ids and len(by_slot[s])==4]
        check(candidates,'no common slot for '+name)
        s=candidates[0]
        i=s//10
        h=cfg['pockets'][i]['pocket']
        p=R/'cases'/f'{name}_P{i:03}_S{s:04}.sdf'
        xyz=[]
        temp=p.with_suffix('.part.sdf')
        with Chem.SDWriter(str(temp)) as w:
            for arm in ARMS:
                panel,_,mode,_=arm.split('_')
                f=TMP/panel/f'{s:04}'/(mode+'.json')
                fixed(f,by_slot[s][arm]['decision_sha'])
                v=read(f)['results']['D2']
                for kind in ('bare','full'):
                    mol=molecule(v['files'][kind])
                    mol.SetProp('_Name',arm+'_'+kind)
                    for k,val in dict(arm=arm,kind=kind,pocket=h,id=i,slot=s,seed=SEEDS[s%10],
                         frame='world_A',source_sha256=v['files'][kind]['sha256']).items():mol.SetProp(k,str(val))
                    xyz.append(mol.GetConformer().GetPositions())
                    w.write(mol)
        temp.replace(p)
        reread=list(Chem.SDMolSupplier(str(p),sanitize=True,removeHs=False))
        check(len(reread)==len(xyz)==8 and all(m is not None for m in reread),'case round trip')
        err=max(float(np.abs(m.GetConformer().GetPositions()-x).max()) for m,x in zip(reread,xyz))
        check(err<1.e-4,'SDF precision')
        result.append(dict(file=str(p.relative_to(R)),sha256=sha(p),id=i,pocket=h,slot=s,seed=SEEDS[s%10],
                      group=name,eligible=len(candidates),max_abs_A=err))
    check(len(set(x['id'] for x in result))==3,'case ID coverage')
    pin('CASE_INDEX.json',dict(selection=cfg['cases'],order=ARMS,per_arm=['bare','full'],cases=result))
    status('CASES_LOCKED',slots=[x['slot'] for x in result])
if __name__=='__main__':
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    fixed(R/'GENERATION_LOCK_CD100.json',read(TMP/'cd_released.json')['lock'])
    (R/'cases').mkdir(exist_ok=True)
    casepack(read('GENERATION_LOCK_CD100.json'))
