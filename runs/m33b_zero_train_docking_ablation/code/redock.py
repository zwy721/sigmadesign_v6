"""One-way evaluation, per-complex choices frozen before any native SDF access."""
from safety import *
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version
import time,math
import numpy as np,pandas as pd
from rdkit import Chem,RDLogger
from posebusters import PoseBusters
RDLogger.DisableLog('rdApp.*')
check(not os.environ['CUDA_VISIBLE_DEVICES'] and version('posebusters')=='0.6.5','redock')
pb=PoseBusters(config='redock')
tests=[]
for m in pb.config['modules']:
    if m['function']=='energy_ratio':m['parameters']['num_threads']=1
    tests.extend(m['rename_outputs'][k].lower().replace(' ','_') for k in m.get('chosen_binary_test_output',[]))
pb._initialize_modules()
check(len(tests)==28 and tests[-1]=='rmsd_≤_2å','PB27')
def target(k,s,a,mode):
    return TMP/'eval'/k/a/str(s)/mode/'final.json'

@lru_cache(2)
def inputs(k):
    check(k in IDS,'panel')
    seal=TMP/'sealed'/(k+'.json')
    digest0=sha(seal)
    check(read(seal)['id']==k,'blind first')
    d=loc(k,0)
    fixed(d/'ref.sdf',read(d/'meta.json')['reference'])
    fixed(protein(k),read(TMP/'audit.json')['receptors'][k]['protein_sha256'])
    return digest0,d/'ref.sdf',protein(k)

def evaluate(task):
    k,s,a=task
    seal,native,protein_path=inputs(k)
    for mode in (['raw'] if a=='orig' else ['raw','min']):
        path=pred(k,s,a)
        if a=='orig':
            doc=read(path/'pred.json')
            check((doc['id'],doc['sample'],doc['group'])==(k,s,'G1'),'Orig 5A')
        else:doc=read(TMP/'blind'/a/k/str(s)/'blind.json')[mode]
        file=path/'pred.sdf' if mode=='raw' else TMP/'blind'/a/k/str(s)/'min.sdf'
        fixed(file,doc['sha'])
        dst=target(k,s,a,mode)
        if dst.exists():
            check((read(dst)['seal'],read(dst)['sha'])==(seal,doc['sha']),'redock cache')
            continue
        df=pb.bust(file,native,protein_path,full_report=True)
        check(len(df)==1 and list(df.columns[:28])==tests,'redock columns')
        v=df.iloc[0]
        t={key:None if pd.isna(v[key]) else bool(v[key]) for key in tests[:-1]}
        valid=all(x is True for x in t.values())
        rmsd=float(v['rmsd'])
        check(math.isfinite(rmsd) and (rmsd<=2)==bool(v[tests[-1]]),'symmetry RMSD')
        write(dst,dict(id=k,seed=s,source=a,mode=mode,seal=seal,sha=doc['sha'],valid_27=int(valid),
            rmsd=rmsd,hit=int(rmsd<2),joint=int(valid and rmsd<2),checks=t))
def main():
    wait=IDS.copy()
    jobs=set()
    count=0
    last=time.monotonic()
    with ProcessPoolExecutor(32) as pool:
        while wait or jobs:
            for k in wait.copy():
                if not (TMP/'sealed'/(k+'.json')).exists():continue
                wait.remove(k)
                for a in ['base','repel','orig']:
                    for s in range(20 if a=='orig' else 40):jobs.add(pool.submit(evaluate,(k,s,a)))
            for task in list(jobs):
                if task.done():
                    task.result()
                    jobs.remove(task)
                    count+=1
                    last=time.monotonic()
                    if count%100==0:status('REDOCK',jobs=count,waiting=len(wait))
            check(time.monotonic()-last<1500,'no sealed jobs')
            if wait or jobs:time.sleep(2)
    check(count==3000,'coverage')
    write(TMP/'eval'/'done.json',dict(n=5400,complexes=30,checks=tests[:-1],rmsd=tests[-1]))
if __name__=='__main__':main()
