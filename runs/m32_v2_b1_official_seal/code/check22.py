"""Run dock on unrelaxed world coordinates. Access only the 100 prepared proteins after release."""
from locked import *
import multiprocessing as mp,importlib.metadata as meta
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np
from rdkit import Chem
from posebusters import PoseBusters
FULL=V6/'runs/m26_full_pb_and_dockq_audit'
ROOTS[FULL]='a93d119deca76bd11d5d77a3e0308449d14e51774d504d4e0a8879d11be9248d'
def protein(i):return EXT/f'scoring/P{i:03d}/protein.pdb'
def job(item):
    t,i,f=item
    file=TMP/'dock22'/(t+'.json')
    if not file.exists():
        p=TMP/f['path']
        fixed(p,f['sha256'])
        mol=Chem.Mol(p.read_bytes())
        check(mol.GetNumConformers()==1 and mol.GetNumAtoms()==mol.GetNumHeavyAtoms(),'raw prediction')
        sdf=TMP/'dock22'/f'temp_{os.getpid()}.sdf'
        with Chem.SDWriter(str(sdf)) as w:w.write(mol)
        df=pb.bust(sdf,None,protein(i),full_report=True)
        check(len(df)==1 and list(df.columns[:22])==tests,'dock schema')
        r=df.iloc[0]
        values={k:(None if pd.isna(r[k]) else bool(r[k])) for k in tests}
        check(all(pd.isna(r[k]) or isinstance(r[k],(bool,np.bool_)) for k in tests),'PB binary output')
        write(file,dict(key=t,values=values,energy_ratio=float(r.energy_ratio) if np.isfinite(r.energy_ratio) else None))
    x=read(file)
    check(x['key']==t and list(x['values'])==tests,'PB receipt')
    return x
def details(values):
    check(len(values)==22,'test count')
    return dict(PB22=int(all(v is True for v in values.values())),missing_n=sum(x is None for x in values.values()),
                failed='|'.join(k for k,v in values.items() if v is False),missing='|'.join(k for k,v in values.items() if v is None))
def main():
    global tests,pb
    lock=sealed()
    check(meta.version('posebusters')=='0.6.5','PB package')
    pb=PoseBusters(config='dock')
    tests=[]
    for m in pb.config['modules']:
        if m['function']=='energy_ratio':m['parameters']['num_threads']=1
        tests.extend(m['rename_outputs'][k].lower().replace(' ','_') for k in m['chosen_binary_test_output'])
    pb._initialize_modules()
    check(len(tests)==22 and tests==read(checked(FULL,'PREFLIGHT_PB.json'))['checks'],'m26 schema')
    boxes=read(checked(Q,'VINA_INPUTS.json'))['boxes']
    for i in range(100):
        RECEPTORS.add(protein(i))
        fixed(protein(i),boxes[str(i)]['protein']['prepared_pdb_sha'])
    (TMP/'dock22').mkdir(exist_ok=True)
    jobs={};slots=[]
    for r,d in rows(lock):
        x=d['results']['D2']
        if not x['output']['success']:continue
        f=x['files']['full']
        k=f"{r['id']:03}_"+f['sha256']
        jobs[k]=(k,r['id'],f)
        slots.append(dict(arm=r['arm'],id=r['id'],slot=r['slot'],seed=r['seed'],key=k))
    with ProcessPoolExecutor(16,mp_context=mp.get_context('fork')) as pool:
        data={x['key']:x for x in pool.map(job,jobs.values())}
    for r in slots:
        x=data[r['key']]
        r.update(details(x['values']),energy_ratio=x['energy_ratio'],**x['values'])
    csvout('PB22_CD100.csv',slots)
    write('PB22_AUDIT.json',dict(n=len(slots),jobs=len(jobs),mode='dock',tests=tests,missing=sum(r['missing_n']>0 for r in slots),
        sha=sha(R/'PB22_CD100.csv'),pb='0.6.5',raw_world=True,relaxation=False,seal=sha(R/'GENERATION_LOCK.json')))
if __name__=='__main__':guard(main,'dock22')
