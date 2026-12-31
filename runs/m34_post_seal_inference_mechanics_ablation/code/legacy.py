"""Re-score the frozen PDBQT with no evaluation fields and no native ligands."""
from safety import *
import subprocess
from concurrent.futures import ThreadPoolExecutor
def stage():
    # Verified source SDF IDs bind the historical PDBQT inputs and reported energies.
    plan=read(BL/'plan.json')
    predmap=read(BL/'predictions.json')
    files={}
    for k in plan['receptors']:
        for s in range(20):
            src=P/'generated/B1'/k/str(s)
            q=read(src/'vinardo.json')
            key=f'{k}/{s}'
            check(q['sha']==predmap[key]['sha'],'archive SDF')
            target=BL/'legacy'/k/f'{s}.pdbqt'
            target.parent.mkdir(exist_ok=True,parents=True)
            if not target.exists():shutil.copyfile(src/'pred.pdbqt',target)
            h=sha(src/'pred.pdbqt')
            fixed(target,h)
            files[key]=dict(pdbqt=h,**q)
    write(BL/'legacy.json',files)
def one(job):
    k,s=job
    info=files[f'{k}/{s}']
    src=BL/'legacy'/k/f'{s}.pdbqt'
    fixed(src,info['pdbqt'])
    output=subprocess.check_output([BIN/'vina','--receptor',rec(k),'--ligand',src,'--scoring','vinardo','--cpu','1',
                                    '--seed','1','--score_only','--autobox'],text=True,timeout=180)
    E=float(re.search(r'Estimated Free Energy of Binding\s*:\s*([-+.\d]+)',output)[1])
    return dict(id=k,seed=s,sha=info['sha'],energy=E,match=E==info['energy'])
if __name__=='__main__':
    if sys.argv[1:]==['stage']:stage()
    else:
        isolate()
        files=read(BL/'legacy.json')
        with ThreadPoolExecutor(10) as pool:
            out=list(pool.map(one,[(k,s) for k in read(BL/'ids.json') for s in range(20)]))
        write(BL/'replay_scores.json',out)
        print('re-scored',len(out),'equal',sum(x['match'] for x in out))
