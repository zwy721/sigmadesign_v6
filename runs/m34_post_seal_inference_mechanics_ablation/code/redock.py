"""Read ref.sdf only after verifying this complex's full two-track selection seal."""
from safety import *
import numpy as np,pandas as pd,math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version
from posebusters import PoseBusters
from posebusters.modules.rmsd import check_rmsd
from posebusters.tools.loading import safe_load_mol,safe_supply_mols
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
pb=PoseBusters(config='redock')
cols=[]
for mod in pb.config['modules']:
    if mod['function']=='energy_ratio':mod['parameters']['num_threads']=1
    cols.extend(mod['rename_outputs'][n].lower().replace(' ','_') for n in mod.get('chosen_binary_test_output',[]))
pb._initialize_modules()
tests=cols[:-1]
check(len(tests)==27 and version('posebusters')=='0.6.5' and not os.environ['CUDA_VISIBLE_DEVICES'],'redock')
def rankfile(k,a,s):return BL/'rank'/a/k/str(s)/'blind.json'
@lru_cache(3)
def inputs(k):
    key=sha(SEAL/(k+'.json'))
    seal=read(SEAL/(k+'.json'))
    pool=[read(rankfile(k,a,s)) for a in ('base','repel') for s in range(40)]
    check(digest(pool)==seal['candidates_sha256'] and k==seal['id'],'locked pool')
    chosen={(m,x['source'],x['seed']) for m,q in seal['choices'].items() for x in q['picks'].values()}
    fixed(protein(k),panel[k]['source_sha'][1])
    d=ref(k).parent
    fixed(d/'meta.json',panel[k]['seed0_meta'])
    fixed(ref(k),read(d/'meta.json')['reference'])
    template=safe_load_mol(ref(k),**pb.config['loading']['mol_true'])
    return key,chosen,template
def screening(f,template):
    # The standard redock check_radicals module sanitizes mol_pred in place.
    # Run that same module before symmetry matching, including aromaticity.
    mol,=safe_supply_mols(f,**pb.config['loading']['mol_pred'])
    check(mol is not None and mol.GetNumConformers()==1,'one predicted pose')
    pb.module_func[pb.fname.index('check_radicals')](mol_pred=mol)
    return float(check_rmsd(mol,template)['results']['rmsd'])

def run(item):
    k,a,s=item
    start=time.monotonic()
    key,picks,template=inputs(k)
    dst=EV/'pb'/k/a/f'{s}.json'
    prev=read(dst) if dst.exists() else None
    if prev:
        check(prev['seal']==key,'seal drift')
        if prev.get('screen_version')==2:return
    r=read(rankfile(k,a,s))
    m=Chem.Mol((loc(k,s)/'lig.bin').read_bytes())
    xyz=m.GetConformer().GetPositions()
    truth=template.GetConformer().GetPositions()
    initial=float(np.sqrt(np.mean(np.sum((truth-xyz)**2,axis=1))))
    check(initial>.1,'input pose near native')
    result=dict(seal=key,initial=initial,screen_version=2)
    for mode in ('raw','min'):
        before=time.monotonic()
        f=pred(k,s,a)/'pred.sdf' if mode=='raw' else rankfile(k,a,s).parent/'min.sdf'
        fixed(f,r[mode]['sha'])
        top=(mode,a,s) in picks
        cached=mode=='raw' and a=='base' and s<20
        outcome=None
        rms=screening(f,template)
        if cached:
            q=prior[k,s]
            check(q['pred']==r[mode]['sha'],'base seal')
            check(abs(q['rmsd']-rms)<1e-5 and (q['rmsd']<2)==(rms<2),'cache RMSD '+str((item,mode,q['rmsd'],rms)))
            outcome={n:q['checks'][n] for n in tests}
        if prev and prev[mode]['full']:
            check(abs(prev[mode]['rmsd']-rms)<1e-5 and (prev[mode]['rmsd']<2)==(rms<2),'prior full parity '+str((item,mode)))
            result[mode]=prev[mode]
            continue
        check(math.isfinite(rms),'finite RMSD')
        full=top or (not cached and rms<2.)
        if full:
            frame=pb.bust(f,ref(k),protein(k),full_report=True)
            check(len(frame)==1 and list(frame.columns[:28])==cols,'redock schema')
            row=frame.iloc[0]
            check(abs(float(row.rmsd)-rms)<1e-5 and (float(row.rmsd)<2)==(rms<2),'RMSD agreement '+str((item,mode,rms,row.rmsd)))
            values={n:None if pd.isna(row[n]) else bool(row[n]) for n in tests}
            if cached:check(values==outcome,'cached PB27 parity')
            outcome=values
        check(not (top or rms<2) or outcome is not None,'oracle coverage')
        if top:check(None not in outcome.values(),'missing top1 check '+str(item))
        result[mode]=dict(sha=r[mode]['sha'],top=top,rmsd=rms,hit=int(rms<2),checks=outcome,full=full,
            cached=cached,joint=int(rms<2 and all(outcome.values())),seconds=time.monotonic()-before)
    if prev:write(EV/'previous_screen'/k/a/f'{s}.json',prev)
    write(dst,dict(result,seconds=time.monotonic()-start+(prev['seconds'] if prev else 0)))
def main():
    global panel,prior
    panel={r['id']:r for r in read(manifest(M,'PB_PANEL.json'))}
    fixed(P/'redock.json',read(manifest(M,'PB_SCORE_AUDIT.json'))['scores_sha'])
    prior={(r['id'],r['seed']):r for r in read(P/'redock.json') if r['model']=='B1'}
    wait=set(panel);active=set();n=0;failures=[]
    with ProcessPoolExecutor(18) as pool:
        while wait or active:
            for k in sorted(wait):
                if not (SEAL/(k+'.json')).exists():continue
                wait.remove(k)
                for a in ('base','repel'):
                    for s in range(40):active.add(pool.submit(run,(k,a,s)))
            for task in list(active):
                if task.done():
                    try:task.result()
                    except Exception as exc:
                        failures.append(str(exc))
                        write(EV/'failed_redock.json',failures)
                        status('EVAL_ERROR',reason=str(exc))

                    active.remove(task)
                    n+=1
                    if not n%80:status('REDOCK',completed=n,waiting=len(wait))
            if wait or active:time.sleep(3)
    check(n==24560 and not failures,'full pools')
    write(EV/'redock_done.json',dict(tests=tests,n=n*2,time=time.time()))
if __name__=='__main__':main()
