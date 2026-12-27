"""Independent CPU journal. Scores cannot influence generation, selection or fallback."""
from boxes import *
from probes import folder,result
from concurrent.futures import ProcessPoolExecutor
import time,importlib.metadata as meta
fixed(H/'code/score.py','7c2ba890723e15ea1c4a7e3e8645bb823ce6f6fcbb49d712fdef3fbedd89b9fd')
import score
from rdkit import Chem,rdBase
import numpy as np
from posebusters import PoseBusters
PB=PoseBusters(config='dock')
checks=[]
for mod in PB.config['modules']:
    if mod['function']=='energy_ratio':mod['parameters']['num_threads']=1
    for k in mod['chosen_binary_test_output']:
        checks.append(mod['rename_outputs'][k].lower().replace(' ','_'))
PB._initialize_modules()
check(len(checks)==22 and meta.version('posebusters')=='0.6.5','PB')
boxes=read(B/'BOXES.json')
src=(H/'code/score.py').read_text()
exec(src[src.index('def one('):src.index('def historical(')].replace("REF/'code/worker71.py'","R/'code/vworker.py'"))
def prepare(job):
    h,ref,folder=job
    q=boxes[h]
    rec=BASE/h
    fixed(rec/'receptor.pdbqt',q['pdbqt']);fixed(rec/'protein.pdb',q['protein'])
    fixed(TMP/ref['path'],ref['sha256'])
    folder.mkdir(parents=True,exist_ok=True)
    dst=folder/'pb.json'
    if not dst.exists():
        raw=Chem.Mol((TMP/ref['path']).read_bytes())
        check(raw.GetNumConformers()==1 and raw.GetNumHeavyAtoms()==raw.GetNumAtoms(),'atoms')
        with Chem.SDWriter(str(folder/'raw.sdf')) as w:w.write(raw)
        df=PB.bust(folder/'raw.sdf',None,rec/'protein.pdb',full_report=True)
        check(len(df)==1 and list(df.columns[:22])==checks,'22 tests')
        tests={k:int(bool(df.iloc[0][k])) for k in checks}
        m=score.molecule(ref)
        check(np.array_equal(m.GetConformer().GetPositions(),raw.GetConformer().GetPositions()),'unrelaxed')
        with Chem.SDWriter(str(folder/'mol.sdf')) as w:w.write(m)
        shutil.copyfile(rec/'receptor.pdbqt',folder/'receptor.pdbqt')
        write(folder/'score_plan.json',dict(center=q['center'],size=q['size'],items=[dict(tag='mol',heavy=m.GetNumHeavyAtoms())]))
        chem=score.chemical(m)
        write(dst,dict(tests=tests,passed=int(all(tests.values())),QED=chem['QED'],SA=chem['SA'],SA_norm=(10-chem['SA'])/9,
            receptor=q['protein'],source=ref['sha256'],sdf=sha(folder/'raw.sdf'),ligand=sha(folder/'mol.sdf')))
    fixed(folder/'receptor.pdbqt',q['pdbqt']);fixed(folder/'mol.sdf',read(dst)['ligand'])
    return True
def energy_path(h,ref):return TMP/'energy'/digest([h,ref['sha256']])
def main():
    pinned()
    check(read(B/'PREFLIGHT.json')['passed'],'preflight')
    pin(B/'SCORING_PROTOCOL.json',dict(seed=642014,Vina='1.2.5',Meeko='0.7.1',exhaustiveness=8,min_steps=200,spacing=.375,
        boxes=sha(B/'BOXES.json'),PB='0.6.5 dock',tests=checks,workers=28))
    pending=[(r,i) for p in load_panels() for r in p for i in range(6)]
    done=set();jobs={};docked={};n=0
    with ProcessPoolExecutor(5) as pool,ThreadPoolExecutor(28) as dock:
        while pending or jobs or docked:
            keep=[]
            for r,i in pending:
                src=result(r,i)
                if not src.exists():keep.append((r,i));continue
                row=read(src)['row']
                ref=row['files'].get('full')
                if not ref:
                    check(not row['output']['valid_final'] and not row['output']['success'],'missing mol')
                    continue
                h=r['pocket'];f=energy_path(h,ref)
                if f in done:continue
                done.add(f)
                jobs[pool.submit(prepare,(h,ref,f))]=f
            pending=keep
            for j in list(jobs):
                if j.done():
                    j.result();f=jobs.pop(j)
                    docked[dock.submit(one,f)]=f
            for j in list(docked):
                if j.done():
                    j.result();docked.pop(j);n+=1
                    if n%10==0 or n==1:print('CPU',n,len(done),'pending slots',len(pending),flush=True)
            if pending or jobs or docked:time.sleep(4)
    write(B/'SCORED.json',dict(unique=n,complete=True))
if __name__=='__main__':main()
